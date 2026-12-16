"""CPU workflow guards and accounting; no model or network is required."""

import contextlib
import csv
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import baseline_cpu as cpu


class CPUWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def csv_file(self, name, rows, fields=("id", "expression", "difficulty", "answer")):
        path = self.root / name
        with path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def labeled_data(self):
        return self.csv_file("train.csv", [
            {"id": "001", "expression": "2 + 3", "difficulty": "easy", "answer": 5},
            {"id": "002", "expression": "4 * 3", "difficulty": "medium", "answer": 12},
        ])

    def unlabeled_data(self, count=2):
        rows = [{"id": str(index), "expression": "2 + 3"} for index in range(count)]
        path = self.csv_file("test.csv", rows, fields=("id", "expression"))
        self.csv_file("sample_submission.csv", [
            {"id": row["id"], "answer": cpu.INVALID} for row in rows
        ], fields=("id", "answer"))
        return path

    @contextlib.contextmanager
    def no_model(self, training=False):
        # Imports inside train/predict must not trigger framework initialization.
        modules = {"torch": types.ModuleType("torch")}
        if training:
            for name, attributes in {
                "datasets": ("Dataset",),
                "peft": ("LoraConfig", "get_peft_model"),
                "transformers": ("TrainerCallback",),
                "trl": ("GRPOConfig", "GRPOTrainer"),
            }.items():
                module = types.ModuleType(name)
                for attribute in attributes:
                    setattr(module, attribute, mock.Mock(name=attribute))
                modules[name] = module
        with mock.patch.dict(sys.modules, modules), mock.patch.object(
            cpu, "load_base", side_effect=AssertionError("Input guard reached model loading")
        ) as loader:
            yield loader
            loader.assert_not_called()

    def predict_args(self, data, output=None, *extra):
        return cpu.build_parser().parse_args([
            "predict", "--data", str(data), "--output", str(output or self.root / "predictions.csv"),
            *extra,
        ])

    def resume_fixture(self):
        data = self.labeled_data()
        output = self.root / "run"
        checkpoint = output / "checkpoint-2"
        checkpoint.mkdir(parents=True)
        (checkpoint / "trainer_state.json").write_text(json.dumps({"global_step": 2}), encoding="utf-8")
        args = cpu.build_parser().parse_args([
            "train", "--data", str(data), "--output", str(output),
            "--resume-from-checkpoint", str(checkpoint),
        ])
        original = {
            "data_sha256": cpu.sha256(data),
            "arguments": {name: getattr(args, name) for name in (
                "steps", "rank", "lr", "seed", "max_completion_tokens"
            )},
        }
        cpu.write_json(output / "run_config.json", original)
        return args, original

    def test_labeled_csv_preserves_ids_and_accepts_utf8_bom(self):
        rows = cpu.read_rows(self.labeled_data(), require_answers=True)
        self.assertEqual([row["id"] for row in rows], ["001", "002"])
        self.assertEqual([int(row["answer"]) for row in rows], [5, 12])

    def test_duplicate_ids_rejected(self):
        path = self.csv_file("duplicate.csv", [
            {"id": "same", "expression": "1 + 1"},
            {"id": "same", "expression": "2 + 2"},
        ], fields=("id", "expression"))
        with self.assertRaisesRegex(ValueError, "duplicate IDs"):
            cpu.read_rows(path)

    def test_training_requires_labels(self):
        with self.assertRaisesRegex(ValueError, "missing columns.*answer"):
            cpu.read_rows(self.unlabeled_data(), require_answers=True)

    def test_invalid_sentinel_cannot_be_a_training_label(self):
        path = self.csv_file("sentinel.csv", [
            {"id": "1", "expression": "1 + 1", "answer": cpu.INVALID},
        ], fields=("id", "expression", "answer"))
        with self.assertRaisesRegex(ValueError, "sentinel"):
            cpu.read_rows(path, require_answers=True)

    def test_empty_dataset_and_expression_rejected(self):
        empty = self.csv_file("empty.csv", [], fields=("id", "expression"))
        blank = self.csv_file("blank.csv", [{"id": "1", "expression": "  "}], fields=("id", "expression"))
        for path in (empty, blank):
            with self.subTest(path=path.name), self.assertRaises(ValueError):
                cpu.read_rows(path)

    def test_final_parser_requires_one_marker_on_last_line(self):
        self.assertEqual(cpu.parse_answer("2 + 3 = 5\nFINAL: +5\n"), 5)
        self.assertEqual(cpu.parse_answer("FINAL: -12"), -12)
        for completion in ("5", "FINAL: 5\nFINAL: 5", "FINAL: 5\nextra", "FINAL: 5.0", ""):
            with self.subTest(completion=completion):
                self.assertEqual(cpu.parse_answer(completion), cpu.INVALID)

    def test_metrics_include_invalid_outputs_in_denominator(self):
        rows = [
            {"answer": "5", "difficulty": "easy"},
            {"answer": "5", "difficulty": "easy"},
            {"answer": "12", "difficulty": "medium"},
            {"answer": "-3", "difficulty": "hard"},
        ]
        predictions = [{"answer": answer} for answer in (5, cpu.INVALID, 11, -3)]
        metrics = cpu.evaluation_metrics(rows, predictions)
        self.assertEqual(metrics["all"], {
            "total": 4, "correct": 2, "accuracy": 0.5, "invalid": 1, "valid_but_wrong": 1,
        })
        self.assertEqual(metrics["easy"]["accuracy"], 0.5)
        self.assertEqual(metrics["easy"]["invalid"], 1)
        self.assertEqual(metrics["medium"]["valid_but_wrong"], 1)
        self.assertEqual(metrics["hard"]["correct"], 1)
        for level in metrics.values():
            self.assertEqual(level["total"], level["correct"] + level["invalid"] + level["valid_but_wrong"])

    def test_cli_token_budgets_accept_only_one_through_128(self):
        for mode, option in (("train", "--max-completion-tokens"), ("predict", "--max-new-tokens")):
            parser = cpu.build_parser()
            for budget in (1, 64, 128):
                with self.subTest(mode=mode, budget=budget):
                    args = parser.parse_args([mode, option, str(budget)])
                    self.assertEqual(getattr(args, option[2:].replace("-", "_")), budget)
            for budget in (0, -1, 129):
                with self.subTest(mode=mode, budget=budget), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        parser.parse_args([mode, option, str(budget)])

    def test_cli_rejects_invalid_limits_before_configuring_cpu(self):
        commands = (
            ["predict", "--limit", "-1"],
            ["train", "--save-every", "-1"],
            ["train", "--lr", "nan"],
            ["train", "--lr", "0"],
        )
        for command in commands:
            with self.subTest(command=command), mock.patch.object(sys, "argv", ["baseline_cpu.py", *command]):
                with mock.patch.object(cpu, "configure_cpu") as configure, contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        cpu.main()
                    configure.assert_not_called()

    def test_non_csv_prediction_outputs_rejected_before_model_loading(self):
        data = self.labeled_data()
        for name in ("predictions.jsonl", "predictions.metrics.json", "predictions"):
            with self.subTest(output=name), self.no_model():
                with self.assertRaisesRegex(ValueError, "end in .csv"):
                    cpu.predict(self.predict_args(data, self.root / name))

    def test_existing_prediction_artifacts_are_not_overwritten(self):
        data = self.labeled_data()
        output = self.root / "predictions.csv"
        for existing in (output, output.with_suffix(".jsonl"), output.with_suffix(".metrics.json")):
            with self.subTest(existing=existing.name):
                existing.write_text("keep this artifact", encoding="utf-8")
                with self.no_model(), self.assertRaisesRegex(ValueError, "already exists"):
                    cpu.predict(self.predict_args(data, output))
                self.assertEqual(existing.read_text(encoding="utf-8"), "keep this artifact")
                existing.unlink()

    def test_limited_unlabeled_prediction_rejected_before_model_loading(self):
        args = self.predict_args(self.unlabeled_data(), None, "--limit", "1")
        with self.no_model(), self.assertRaisesRegex(ValueError, "unlabeled prediction must include every ID"):
            cpu.predict(args)

    def test_unlabeled_submission_requires_all_600_rows(self):
        args = self.predict_args(self.unlabeled_data())
        with self.no_model(), self.assertRaisesRegex(ValueError, "600"):
            cpu.predict(args)

    def test_unlabeled_ids_must_match_template(self):
        data = self.unlabeled_data(count=600)
        self.csv_file("sample_submission.csv", [
            {"id": str(index + 1), "answer": cpu.INVALID} for index in range(600)
        ], fields=("id", "answer"))
        with self.no_model(), self.assertRaisesRegex(ValueError, "IDs do not match"):
            cpu.predict(self.predict_args(data))

    def test_resume_rejects_changed_data_before_model_loading(self):
        args, _ = self.resume_fixture()
        with args.data.open("a", encoding="utf-8") as handle:
            handle.write("003,1 + 1,easy,2\n")
        with self.no_model(training=True), self.assertRaisesRegex(ValueError, "Resume data differs"):
            cpu.train(args)

    def test_resume_rejects_changed_training_configuration(self):
        args, original = self.resume_fixture()
        for name in ("steps", "rank", "lr", "seed", "max_completion_tokens"):
            with self.subTest(argument=name):
                changed = dict(original["arguments"])
                changed[name] += 1
                cpu.write_json(args.output / "run_config.json", {**original, "arguments": changed})
                with self.no_model(training=True), self.assertRaisesRegex(ValueError, "Resume --.*differs"):
                    cpu.train(args)

    def test_resume_rejects_already_completed_checkpoint(self):
        args, _ = self.resume_fixture()
        cpu.write_json(args.resume_from_checkpoint / "trainer_state.json", {"global_step": args.steps})
        with self.no_model(training=True), self.assertRaisesRegex(ValueError, "already reached"):
            cpu.train(args)


if __name__ == "__main__":
    unittest.main()
