"""Offline pipeline test: random tiny Qwen fixture, never a project experiment."""

import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import baseline_cpu as cpu


@unittest.skipUnless(importlib.util.find_spec("trl"), "Install requirements.txt to run CPU integration")
class CPUIntegrationTest(unittest.TestCase):
    def test_grpo_update_save_predict_and_resume(self):
        import torch
        from safetensors.torch import load_file
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

        # No model download and no newly generated labeled arithmetic problems.
        project = Path(cpu.__file__).resolve().parent
        with tempfile.TemporaryDirectory(prefix="cpu_test_", dir=project) as temporary:
            root = Path(temporary)
            base = root / "random_fixture"
            vocab = {"[PAD]": 0, "[UNK]": 1, "[EOS]": 2, "[BOS]": 3, "FINAL": 4, ":": 5, "42": 6}
            backend = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
            backend.pre_tokenizer = Whitespace()
            tokenizer = PreTrainedTokenizerFast(
                tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]",
                eos_token="[EOS]", bos_token="[BOS]", padding_side="left",
                model_input_names=["input_ids", "attention_mask"],
            )
            tokenizer.chat_template = (
                "{% for message in messages %}{{ message['role'] }}: {{ message['content'] }} {% endfor %}"
                "{% if add_generation_prompt %}assistant: {% endif %}"
            )
            config = Qwen2Config(
                vocab_size=len(vocab), hidden_size=32, intermediate_size=64,
                num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                max_position_embeddings=256, pad_token_id=0, eos_token_id=2, bos_token_id=3,
                tie_word_embeddings=True,
            )
            torch.manual_seed(42)
            Qwen2ForCausalLM(config).save_pretrained(base)
            tokenizer.save_pretrained(base)
            with (project / "train.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))[:8]
            data = root / "fixture_train.csv"
            with data.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

            def fixture_base():
                return (
                    Qwen2ForCausalLM.from_pretrained(base, torch_dtype=torch.float32, attn_implementation="sdpa"),
                    PreTrainedTokenizerFast.from_pretrained(base, padding_side="left"),
                )

            def fixture_reward(completions, answer, **kwargs):
                # Force a learning signal to verify optimizer/backward, not arithmetic accuracy.
                return [float(index % 4 == 0) for index in range(len(completions))]

            output = root / "run"
            args = cpu.build_parser().parse_args([
                "train", "--data", str(data), "--output", str(output), "--steps", "2",
                "--threads", "1", "--max-completion-tokens", "4", "--save-every", "1",
            ])
            cpu.configure_cpu(args.threads, args.seed)
            with patch.object(cpu, "load_base", fixture_base), patch.object(cpu, "arithmetic_reward", fixture_reward):
                cpu.train(args)
            stats = json.loads((output / "stats.json").read_text())
            self.assertEqual(stats["global_step"], 2)
            self.assertEqual(len(stats["step_timings"]), 2)
            self.assertIsNone(stats["gpu"])
            weights = load_file(output / "adapter" / "adapter_model.safetensors")
            self.assertTrue(any(torch.count_nonzero(t).item() for name, t in weights.items() if "lora_B" in name))
            self.assertTrue((output / "checkpoint-1" / "trainer_state.json").is_file())

            prediction_path = root / "fixture_predictions.csv"
            predict_args = cpu.build_parser().parse_args([
                "predict", "--data", str(data), "--adapter", str(output / "adapter"),
                "--output", str(prediction_path), "--limit", "2", "--max-new-tokens", "4", "--threads", "1",
            ])
            with patch.object(cpu, "load_base", fixture_base):
                cpu.predict(predict_args)
            metrics = json.loads(prediction_path.with_suffix(".metrics.json").read_text())
            self.assertEqual(metrics["rows"], 2)
            self.assertTrue(metrics["partial_evaluation"])
            self.assertEqual(len(prediction_path.with_suffix(".jsonl").read_text().splitlines()), 2)

            args.resume_from_checkpoint = output / "checkpoint-1"
            cpu.configure_cpu(args.threads, args.seed)
            with patch.object(cpu, "load_base", fixture_base), patch.object(cpu, "arithmetic_reward", fixture_reward):
                cpu.train(args)
            resumed_stats = json.loads((output / "stats.json").read_text())
            self.assertEqual(resumed_stats["global_step"], 2)
            self.assertEqual(resumed_stats["steps_this_invocation"], 1)
            self.assertTrue(list(output.glob("stats_before_resume_*.json")))


if __name__ == "__main__":
    unittest.main()
