"""CPU/float32 port of the supplied Qwen LoRA + GRPO baseline.

The original baseline.py and the shared prompt, parser and reward are unchanged.
Run `python baseline_cpu.py train --help` or see docs/CPU_WORKFLOW.md.
"""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import shutil
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from reward import INVALID, arithmetic_reward, messages, parse_answer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
CAP = 1_000_000
PACKAGES = ("torch", "transformers", "trl", "peft", "accelerate", "datasets")


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def token_budget(value):
    value = positive_int(value)
    if value > 128:
        raise argparse.ArgumentTypeError("must be at most 128")
    return value


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_rows(path, require_answers=False):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        required = {"id", "expression"} | ({"answer"} if require_answers else set())
        if not required <= fields:
            raise ValueError(f"{path}: missing columns {sorted(required - fields)}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path}: no rows")
    if any(not r["id"] or not r["expression"].strip() for r in rows):
        raise ValueError(f"{path}: empty ID or expression")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"{path}: duplicate IDs")
    if "answer" in fields:
        for row in rows:
            if int(row["answer"]) == INVALID:
                raise ValueError(f"{path}: an invalid-answer sentinel is not a label")
    return rows


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def memory_stats():
    """Process RAM, not CUDA memory; Windows peak includes model loading."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        current_process = ctypes.windll.kernel32.GetCurrentProcess
        current_process.restype = wintypes.HANDLE
        query = ctypes.windll.psapi.GetProcessMemoryInfo
        query.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD]
        query.restype = wintypes.BOOL
        if query(current_process(), ctypes.byref(counters), counters.cb):
            return {
                "process_rss_gib": counters.WorkingSetSize / 2**30,
                "process_peak_rss_gib": counters.PeakWorkingSetSize / 2**30,
            }
    try:
        import psutil

        info = psutil.Process().memory_info()
        peak = getattr(info, "peak_wset", None)
        return {
            "process_rss_gib": info.rss / 2**30,
            "process_peak_rss_gib": peak / 2**30 if peak is not None else None,
        }
    except ImportError:
        return {"process_rss_gib": None, "process_peak_rss_gib": None}


def configure_cpu(threads, seed):
    # Set before model/tensor work. More logical cores need not mean faster runs.
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import torch
    from transformers import set_seed

    torch.set_num_threads(threads)
    set_seed(seed)
    print(f"Device: cpu | dtype: float32 | threads: {torch.get_num_threads()}", flush=True)


def load_base():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.float32, attn_implementation="sdpa"
    ).to("cpu")
    return model, tokenizer


def run_config(args, model):
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": [sys.executable, *sys.argv],
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "base_model": MODEL,
        "base_model_revision": getattr(model.config, "_commit_hash", None),
        "device": "cpu",
        "dtype": "float32",
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "packages": versions,
        "data_sha256": sha256(args.data),
        "source_sha256": {p.name: sha256(p) for p in (Path(__file__), Path(__file__).with_name("reward.py"))},
        "prompt_template": messages("{expression}"),
        "invalid_answer": INVALID,
    }


def train(args):
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    rows = read_rows(args.data, require_answers=True)
    if args.resume_from_checkpoint:
        if not (args.resume_from_checkpoint / "trainer_state.json").is_file():
            raise ValueError("resume path must be a Trainer checkpoint containing trainer_state.json")
        if args.resume_from_checkpoint.resolve().parent != args.output.resolve():
            raise ValueError("--output must be the checkpoint's parent run directory")
        state = json.loads((args.resume_from_checkpoint / "trainer_state.json").read_text(encoding="utf-8"))
        if state["global_step"] >= args.steps:
            raise ValueError("This checkpoint has already reached the requested total --steps")
        original = json.loads((args.output / "run_config.json").read_text(encoding="utf-8"))
        if original["data_sha256"] != sha256(args.data):
            raise ValueError("Resume data differs from the original run")
        for name in ("steps", "rank", "lr", "seed", "max_completion_tokens"):
            if original["arguments"][name] != getattr(args, name):
                raise ValueError(f"Resume --{name.replace('_', '-')} differs from the original run")
        archive_suffix = f"before_resume_{time.time_ns()}.json"
        for name in ("history", "stats", "training_args"):
            previous = args.output / f"{name}.json"
            if previous.is_file():
                shutil.copyfile(previous, args.output / f"{name}_{archive_suffix}")
    elif args.output.exists() and any(args.output.iterdir()):
        raise ValueError(f"{args.output} is not empty; choose a fresh --output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    model, tokenizer = load_base()
    loading_seconds = time.perf_counter() - started
    model = get_peft_model(model, LoraConfig(
        task_type="CAUSAL_LM", r=args.rank, lora_alpha=2 * args.rank,
        target_modules=["q_proj", "v_proj"], lora_dropout=0.0, bias="none",
    ))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if not 0 < trainable <= CAP:
        raise ValueError(f"Trainable parameters {trainable:,} exceed the {CAP:,} cap")
    if any(p.requires_grad and "lora_" not in name for name, p in model.named_parameters()):
        raise ValueError("Only LoRA parameters may be trainable")
    print(f"Trainable parameters: {trainable:,}", flush=True)
    dataset = Dataset.from_list([
        {"prompt": messages(row["expression"]), "answer": int(row["answer"])} for row in rows
    ])
    config = GRPOConfig(
        output_dir=str(args.output), use_cpu=True, fp16=False, bf16=False,
        max_steps=args.steps, learning_rate=args.lr, seed=args.seed,
        per_device_train_batch_size=2, gradient_accumulation_steps=4,
        num_generations=4, max_prompt_length=128,
        max_completion_length=args.max_completion_tokens,
        temperature=0.9, top_p=1.0, top_k=None, beta=0.02,
        loss_type="grpo", num_iterations=1, use_vllm=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=0, dataloader_pin_memory=False,
        logging_steps=1, save_strategy="steps" if args.save_every else "no",
        save_steps=args.save_every or 25, save_total_limit=2,
        report_to="none", remove_unused_columns=False,
    )

    class StepTimer(TrainerCallback):
        def __init__(self):
            self.steps = []

        def on_step_begin(self, args, state, control, **kwargs):
            self.started = time.perf_counter()

        def on_step_end(self, args, state, control, **kwargs):
            elapsed = time.perf_counter() - self.started
            self.steps.append({"step": state.global_step, "seconds": elapsed})
            print(f"CPU step {state.global_step}/{args.max_steps}: {elapsed:.2f}s", flush=True)

    timer = StepTimer()
    trainer = GRPOTrainer(
        model=model, args=config, processing_class=tokenizer,
        reward_funcs=arithmetic_reward, train_dataset=dataset, callbacks=[timer],
    )
    metadata = run_config(args, model)
    metadata["lora"] = {"rank": args.rank, "alpha": 2 * args.rank, "targets": ["q_proj", "v_proj"]}
    metadata["trainable_parameters"] = trainable
    config_name = "run_config.json" if not args.resume_from_checkpoint else f"resume_config_{time.time_ns()}.json"
    write_json(args.output / config_name, metadata)
    (args.output / "training_args.json").write_text(config.to_json_string(), encoding="utf-8")
    loop_started = time.perf_counter()
    trainer.train(resume_from_checkpoint=str(args.resume_from_checkpoint) if args.resume_from_checkpoint else None)
    training_seconds = time.perf_counter() - loop_started
    save_started = time.perf_counter()
    trainer.save_model(str(args.output / "adapter"))
    tokenizer.save_pretrained(str(args.output / "adapter"))
    saving_seconds = time.perf_counter() - save_started
    durations = [step["seconds"] for step in timer.steps]
    steady = statistics.mean(durations[1:]) if len(durations) > 1 else None
    stats = {
        "device": "cpu", "dtype": "float32", "gpu": None, "peak_allocated_gib": None,
        "trainable_parameters": trainable, "steps": args.steps,
        "global_step": trainer.state.global_step, "steps_this_invocation": len(durations),
        "seed": args.seed, "threads": args.threads, "training_rows": len(rows),
        "loading_seconds": loading_seconds, "training_seconds": training_seconds,
        "saving_seconds": saving_seconds, "seconds": time.perf_counter() - started,
        "step_timings": timer.steps, "steady_step_seconds": steady,
        "estimated_150_step_training_seconds": durations[0] + 149 * steady if steady is not None else None,
        "estimate_note": "Training-only estimate from this run; excludes preparation, evaluation and further experiments.",
        **memory_stats(),
    }
    write_json(args.output / "history.json", trainer.state.log_history)
    write_json(args.output / "stats.json", stats)
    print(json.dumps(stats, indent=2), flush=True)


def evaluation_metrics(rows, predictions):
    results = {}
    for level in ("all", "easy", "medium", "hard"):
        pairs = [(r, p) for r, p in zip(rows, predictions) if level == "all" or r.get("difficulty") == level]
        if not pairs:
            continue
        correct = sum(int(row["answer"]) == pred["answer"] for row, pred in pairs)
        invalid = sum(pred["answer"] == INVALID for _, pred in pairs)
        results[level] = {
            "total": len(pairs), "correct": correct, "accuracy": correct / len(pairs),
            "invalid": invalid, "valid_but_wrong": len(pairs) - correct - invalid,
        }
    return results


def predict(args):
    import torch

    if args.output.suffix.lower() != ".csv":
        raise ValueError("Prediction --output must end in .csv so trace/metrics paths stay separate")
    rows = read_rows(args.data)
    labeled = "answer" in rows[0]
    if args.limit:
        if not labeled:
            raise ValueError("--limit is for labeled timing/evaluation probes; unlabeled prediction must include every ID")
        rows = rows[:args.limit]
    paths = [args.output, args.output.with_suffix(".jsonl"), args.output.with_suffix(".metrics.json")]
    if any(p.exists() for p in paths):
        raise ValueError("Prediction output already exists; choose a fresh --output path")
    # For the supplied test split, validate and preserve the template's ID order.
    if not labeled:
        if len(rows) != 600:
            raise ValueError("The supplied unlabeled test split must contain exactly 600 rows")
        with (args.data.parent / "sample_submission.csv").open(newline="", encoding="utf-8-sig") as handle:
            template_ids = [r["id"] for r in csv.DictReader(handle)]
        by_id = {r["id"]: r for r in rows}
        if len(template_ids) != len(rows) or set(template_ids) != set(by_id) or len(set(template_ids)) != len(template_ids):
            raise ValueError("Unlabeled input IDs do not match sample_submission.csv")
        rows = [by_id[row_id] for row_id in template_ids]
    started = time.perf_counter()
    model, tokenizer = load_base()
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(args.adapter))
    model.eval()
    model.config.use_cache = True
    loading_seconds = time.perf_counter() - started
    predictions, traces, batch_seconds = [], [], []
    inference_started = time.perf_counter()
    for index in range(0, len(rows), args.batch):
        batch_started = time.perf_counter()
        batch = rows[index:index + args.batch]
        prompts = [tokenizer.apply_chat_template(messages(r["expression"]), tokenize=False, add_generation_prompt=True) for r in batch]
        inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cpu")
        with torch.inference_mode():
            ids = model.generate(
                **inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                pad_token_id=tokenizer.pad_token_id, use_cache=True,
            )
        completion_ids = ids[:, inputs["input_ids"].shape[1]:]
        texts = tokenizer.batch_decode(completion_ids, skip_special_tokens=True)
        eos_ids = model.generation_config.eos_token_id
        eos_ids = set(eos_ids if isinstance(eos_ids, (list, tuple)) else [eos_ids])
        for row, text, tokens in zip(batch, texts, completion_ids.tolist()):
            prediction = parse_answer(text)
            count = next((i + 1 for i, token in enumerate(tokens) if token in eos_ids), len(tokens))
            predictions.append({"id": row["id"], "answer": prediction})
            traces.append({
                "id": row["id"], "completion": text, "prediction": prediction,
                "generated_tokens": count,
                "hit_token_limit": count == args.max_new_tokens and tokens[count - 1] not in eos_ids,
            })
        elapsed = time.perf_counter() - batch_started
        batch_seconds.append(elapsed)
        print(f"Predicted {len(predictions)}/{len(rows)} ({elapsed:.2f}s/batch)", flush=True)
    inference_seconds = time.perf_counter() - inference_started
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "answer"])
        writer.writeheader()
        writer.writerows(predictions)
    args.output.with_suffix(".jsonl").write_text(
        "".join(json.dumps(trace, ensure_ascii=False) + "\n" for trace in traces), encoding="utf-8"
    )
    metrics = {
        "run_config": run_config(args, model), "rows": len(rows), "partial_evaluation": bool(args.limit),
        "loading_seconds": loading_seconds, "inference_seconds": inference_seconds,
        "seconds_per_question": inference_seconds / len(rows), "batch_seconds": batch_seconds,
        "invalid": sum(p["answer"] == INVALID for p in predictions),
        "hit_token_limit": sum(t["hit_token_limit"] for t in traces),
        "accuracy": evaluation_metrics(rows, predictions) if labeled else None,
        "gpu": None, "peak_allocated_gib": None, **memory_stats(),
    }
    write_json(args.output.with_suffix(".metrics.json"), metrics)
    print(json.dumps(metrics["accuracy"], indent=2) if labeled else "Submission IDs matched the template.")
    print(f"Saved {len(predictions)} predictions to {args.output}; inference {inference_seconds:.2f}s", flush=True)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    train_parser = sub.add_parser("train", help="Train a CPU LoRA adapter using GRPO")
    predict_parser = sub.add_parser("predict", help="One greedy completion per expression on CPU")
    for command in (train_parser, predict_parser):
        command.add_argument("--threads", type=positive_int, default=min(8, os.cpu_count() or 1))
        command.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--data", type=Path, default=Path("train.csv"))
    train_parser.add_argument("--output", type=Path, default=Path("runs/cpu/grpo150"))
    train_parser.add_argument("--steps", type=positive_int, default=150)
    train_parser.add_argument("--rank", type=positive_int, choices=range(1, 15), default=8)
    train_parser.add_argument("--lr", type=float, default=2e-5)
    train_parser.add_argument("--max-completion-tokens", type=token_budget, default=64)
    train_parser.add_argument("--save-every", type=int, default=25, help="Checkpoint interval; 0 disables intermediate saves")
    train_parser.add_argument("--resume-from-checkpoint", type=Path)
    predict_parser.add_argument("--data", type=Path, default=Path("validation.csv"))
    predict_parser.add_argument("--output", type=Path, default=Path("runs/cpu/base_validation.csv"))
    predict_parser.add_argument("--adapter", type=Path)
    predict_parser.add_argument("--batch", type=positive_int, default=4)
    predict_parser.add_argument("--limit", type=int, default=0, help="Labeled timing probe only; 0 evaluates every row")
    predict_parser.add_argument("--max-new-tokens", type=token_budget, default=64)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if getattr(args, "save_every", 0) < 0 or getattr(args, "limit", 0) < 0:
        parser.error("--save-every and --limit must be nonnegative")
    if args.mode == "train" and (not math.isfinite(args.lr) or args.lr <= 0):
        parser.error("--lr must be finite and positive")
    configure_cpu(args.threads, args.seed)
    (train if args.mode == "train" else predict)(args)


if __name__ == "__main__":
    main()
