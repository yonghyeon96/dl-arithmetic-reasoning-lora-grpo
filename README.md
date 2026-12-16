# Integer arithmetic with a LoRA adapter on Qwen2.5-0.5B: SFT warm start + GRPO

NYU ECE-GY 7123 Deep Learning, Project 2 (Fall 2026). Team: Yonghyeon Shin.

Qwen/Qwen2.5-0.5B-Instruct stays frozen. One rank-8 LoRA adapter on `q_proj` and `v_proj` in all 24 layers (540,672 trainable parameters, cap 1,000,000) is trained in two stages:

1. **SFT** on script-written worked solutions for the 1,800 train questions. A solution is kept only if its final answer equals the train label. Course staff approved this data.
2. **GRPO** continuation for 100 steps with the unchanged `reward.py` (TRL 0.18.1).

Inference uses one fixed prompt (`p4`: a calculator system message plus one worked example), the supplied parser, and one greedy completion of at most 128 new tokens. No calculator or tool is used at test time.

## Results

| Model | Validation (300) | Easy / medium / hard | Kaggle public (180) | Kaggle private (420) |
| --- | --- | --- | --- | --- |
| Frozen Qwen, supplied prompt | 140 (46.7%) | 95 / 42 / 3 | | |
| Supplied GRPO baseline (150 steps, lr 2e-5) | 141 (47.0%) | 96 / 43 / 2 | | |
| GRPO, prompt p4, lr 1e-4 | 280 (93.3%) | 99 / 97 / 84 | 0.92222 | 0.93809 |
| SFT only (sft\_p4) | 294 (98.0%) | 99 / 99 / 96 | | |
| **SFT + GRPO (sft\_grpo, final)** | **289 (96.3%)** | 99 / 100 / 90 | **0.98888** | **0.96904** |

All runs, controlled comparisons, error analysis, GRPO diagnostics, compute and memory are in [docs/REPORT_NOTES.md](docs/REPORT_NOTES.md).

## Repository layout

| Path | Contents |
| --- | --- |
| `baseline2.py` | Our training and inference script: prompts p0–p4, `sft`, `train` (GRPO) and `predict` commands |
| `reward.py` | Supplied reward and parser (unchanged) |
| `baseline.py`, `baseline_fall26.ipynb` | Supplied starter code |
| `colab_run.ipynb` | Executed Colab notebook (Tesla T4) with every run, its logs, metrics and plots |
| `colab_cell15.py`–`colab_cell17.py` | Source of the later notebook cells (SFT, v2 solutions, beta/loss variants) |
| `submission_grpo.csv` | Final submitted Kaggle file (600 rows, `id,answer`) |
| `runs/colab/sft_grpo/adapter/` | Final adapter (`adapter_config.json`, `adapter_model.safetensors`); `stats.json` and `history.json` of that run are one level up. Also on [Google Drive](https://drive.google.com/drive/folders/1dGslfWaZNt_YGoZlAqgT5POSq2z-0-7A) |
| `baseline_cpu.py`, `docs/CPU_WORKFLOW.md`, `tests/`, `runs/cpu/` | CPU reproduction of the frozen and supplied-GRPO baselines |
| `train.csv`, `validation.csv`, `test.csv`, `sample_submission.csv` | Course data |

## Reproduce the final model

One CUDA GPU (we used a Colab T4, fp16). Packages are pinned in `requirements.txt` (transformers 4.52.4, trl 0.18.1, peft 0.15.2, accelerate 1.7.0, datasets 3.6.0).

```bash
python -m pip install -r requirements.txt && python reward.py
python baseline2.py sft --prompt p4 --output runs/sft_p4
python baseline2.py train --prompt p4 --init-adapter runs/sft_p4/adapter --steps 100 --rank 8 --lr 1e-4 --seed 42 --output runs/sft_grpo
python baseline2.py predict --prompt p4 --data validation.csv --adapter runs/sft_grpo/adapter --output runs/sft_grpo_validation.csv
python baseline2.py predict --prompt p4 --data test.csv --adapter runs/sft_grpo/adapter --output submission.csv
```

Defaults: SFT uses v1 solutions, lr 2e-4, 2 epochs, batch 16, seed 42. GRPO uses 4 generations, temperature 0.9, beta 0.02, loss `grpo`, 128 completion tokens. Prediction is greedy with 128 new tokens.

To predict with the submitted adapter instead of retraining:

```bash
python baseline2.py predict --prompt p4 --data test.csv --adapter runs/colab/sft_grpo/adapter --output submission.csv
```

Training takes about 7 minutes on a T4 (2.1 min SFT, 9.2 GiB peak; 5.0 min GRPO, 1.2 GiB peak).

## Data use

Only `train.csv` labels reach training. `validation.csv` is used for evaluation and model selection; `test.csv` only for the final predictions.

## AI tool use

Code was written with coding agents. Claude Code (Claude Opus 5.5) helped with planning, the Colab notebook, `baseline2.py`, result analysis and the report notes. OpenAI Codex built the CPU workflow (`baseline_cpu.py`, `docs/CPU_WORKFLOW.md`, `tests/`) and ran the CPU reference runs.
