# DL Project 2 report notes: SFT + GRPO LoRA for arithmetic

Dec 14, 2026 · Yonghyeon

## Overview and headline results

The final Kaggle submission is `sft_grpo`: SFT on script-written worked solutions for the train questions, then 100 GRPO steps, in one rank-8 LoRA adapter (540,672 trainable parameters). It scored **0.98888 public** (178 of 180) and **289/300 (96.3%) on validation**, against 140/300 (46.7%) for frozen Qwen and 141/300 (47.0%) for the supplied GRPO baseline.

- **Output format was the first big lever.** A fixed calculator system message plus one worked example (prompt p4) raised frozen Qwen from 140 to 224 and plain GRPO from 150 to 280.
- **SFT warm start was the second.** Label-matched script solutions took the GRPO result from 280 to 289; the SFT checkpoint alone reached 294.
- **GRPO after SFT cost accuracy.** Both SFT variants lost points under GRPO continuation (294 → 289 and 294 → 287), mostly on hard questions.
- **Scale did not help.** More GRPO steps, 8 generations, rank 14 and hard-only training all matched or trailed the 150-step p4 run.

The private leaderboard score (420 questions) is not yet known.

## Task, data and compute

The task is exact-match integer arithmetic with Qwen/Qwen2.5-0.5B-Instruct frozen. Only LoRA adapters train (at most 1,000,000 parameters), and GRPO is required.

| Difficulty | Shape | Operands | Train / validation / test rows |
| --- | --- | --- | --- |
| easy | a + b | 2-digit + 2-digit | 300 / 50 / 100 |
| easy | a − b | 2-digit − 2-digit, result ≥ 0 | 300 / 50 / 100 |
| medium | a × b | 2-digit × 1-digit | 300 / 50 / 100 |
| medium | a + b × c | 2-digit + 1-digit × 1-digit | 300 / 50 / 100 |
| hard | a × b − c | 2-digit × 2-digit − 2-digit | 300 / 50 / 100 |
| hard | (a − b) × c | positive difference × 1-digit | 300 / 50 / 100 |

- **Splits:** train.csv (1,800 rows) is the only training source. validation.csv (300) is for evaluation and selection only. test.csv (600) has no labels.
- **Inference rules:** one fixed prompt template and the supplied parser, one greedy completion per question, at most 128 new tokens. The parser needs exactly one `FINAL:` line as the last nonempty line; anything else scores as invalid.
- **Leaderboard:** public score uses 180 test questions (30%), the private ranking the other 420.

### Compute

NYU HPC was unavailable on Dec 13, so every GPU run used Google Colab on a **Tesla T4** (14.6 GiB), driven from VS Code through the Colab extension. The T4 has no bf16, so runs used fp16 autocast with LoRA weights kept in fp32.

- **Pinned packages:** transformers 4.52.4, trl 0.18.1, peft 0.15.2, accelerate 1.7.0, datasets 3.6.0 on Colab's torch 2.14.1+cu130.
- **CPU reproduction (local, fp32, 8 threads):** frozen Qwen scored 140/300 on validation twice, identical to the T4 result (114 s and 118 s). The supplied GRPO run (150 steps) trained on CPU in 41.7 min with 3.2 GiB peak RAM; its validation score has not been measured.

## Methodology

The final method is a three-stage pipeline in `baseline2.py`, using the same prompt and parser throughout:

1. Write a worked solution for each train question with a short script; keep it only if its final answer equals the train label (1,800 of 1,800 kept).
2. SFT a rank-8 LoRA adapter on those solutions, loss on the solution tokens only.
3. Continue that adapter with GRPO for 100 steps using the unchanged reward from `reward.py`, then predict with one greedy completion of at most 128 tokens.

### LoRA configuration

LoRA sits on `q_proj` and `v_proj` in all 24 layers, rank 8, alpha 16, dropout 0. Each adapted matrix adds r(d\_in + d\_out) parameters: q is 896 → 896 and v is 896 → 128.

```math
24 \times 8 \times \big[(896 + 896) + (896 + 128)\big] = 540{,}672
```

Rank 14 on the same modules gives 946,176, the largest rank under the cap. Both counts are printed and asserted before training.

### Prompt design

Each prompt inserts only the expression. The worked examples are fixed text and appear in no data split.

| Prompt | System message | User message (after “Calculate {e}.”) | Frozen Qwen, validation |
| --- | --- | --- | --- |
| p0 (supplied) | none | Use standard order of operations. Show brief working if helpful. End with FINAL: … | 140 (64 tokens) |
| p1 | none | Work step by step, one operation per line + worked example | 5 (295 invalid) |
| p2 | none | Step by step, split multiplication into tens and ones + example | 0 (299 invalid) |
| p3 | none | Each intermediate result as “a op b = c”, no words, no LaTeX + example | 160 (38 invalid) |
| p4 (final) | calculator: plain “a op b = c” lines, last line FINAL: | Use standard order of operations. + example | 224 (1 invalid) |

“Step by step” wording (p1, p2) made the base model write long LaTeX explanations that hit the token limit before the FINAL line. p4's system message keeps the output to short arithmetic lines. Its example is:

```
Example for (52 - 19) * 7:
52 - 19 = 33
33 * 7 = 231
FINAL: 231
```

### Script-written SFT solutions

The script splits every multiplication with a two-digit factor into partial products, then sums them. Two formats differ only on 2-digit × 2-digit products (the hard a × b − c questions).

| Expression | v1 solution (final model) | v2 solution (finer split) |
| --- | --- | --- |
| 47 × 6 | 40 \* 6 = 240 → 7 \* 6 = 42 → 240 + 42 = 282 | same |
| (52 − 19) × 7 | 52 - 19 = 33 → 30 \* 7 = 210 → 3 \* 7 = 21 → 210 + 21 = 231 | same |
| 47 × 26 − 58 | 47 \* 20 = 940 → 47 \* 6 = 282 → 940 + 282 = 1222 → 1222 - 58 = 1164 | 40 \* 20 = 800 → 7 \* 20 = 140 → 800 + 140 = 940 → 40 \* 6 = 240 → 7 \* 6 = 42 → 240 + 42 = 282 → 940 + 282 = 1222 → 1222 - 58 = 1164 |

Arrows stand for line breaks; every solution ends with `FINAL: <answer>`. The longest solution is 62 tokens in v1 and 111 in v2, inside the 128-token budget.

- **SFT settings:** AdamW, learning rate 2e-4 with linear decay, 2 epochs, batch 16 (226 steps), fp16 autocast with a gradient scaler, seed 42. Prompt tokens are masked from the loss.

### GRPO settings

| Setting | Supplied baseline | Our runs |
| --- | --- | --- |
| Learning rate | 2e-5 | 1e-4 |
| Steps | 150 | 150 (100 after SFT) |
| Completion tokens (train and inference) | 64 | 128 |
| Prompt | p0 | p4 |
| Generations per question, temperature | 4, 0.9 | 4, 0.9 |
| Batch | 2 per device × 4 accumulation = 2 groups, 8 completions per step | same |
| KL coefficient (beta), loss type | 0.02, `grpo` | same |
| Reward | 1.0 correct, 0.1 valid but wrong, 0.0 invalid | same, unchanged `reward.py` |

With PEFT, TRL computes the KL term against the base model with the adapter disabled. After SFT this reference is the pre-SFT model, not the SFT checkpoint.

## Validation results, all runs

The best validation score with GRPO in the pipeline is 289/300 (`sft_grpo`, submitted); the best overall is 294/300 from SFT alone. All runs use seed 42 and LoRA rank 8 unless noted; “fixed / lost” counts questions answered differently from frozen Qwen (p0).

| Run | What changed | Tokens | Overall | Easy | Medium | Hard | Invalid | Fixed / lost | Kaggle public |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **base** | frozen Qwen, p0 | 64 | **140 (46.7%)** | 95 | 42 | 3 | 2 | — |  |
| **grpo150** | supplied GRPO: lr 2e-5, 150 steps, p0 | 64 | **141 (47.0%)** | 96 | 43 | 2 | 0 | 3 / 2 |  |
| lr1e-4 | GRPO lr 1e-4 | 64 | 150 (50.0%) | 98 | 48 | 4 | 0 | 11 / 1 | 0.48888 |
| lr1e-4\_s600 | lr 1e-4, 600 steps | 64 | 152 (50.7%) | 99 | 50 | 3 | 0 | 15 / 3 |  |
| base\_p1 | frozen, p1 | 128 | 5 (1.7%) | 1 | 0 | 4 | 295 | 4 / 139 |  |
| base\_p2 | frozen, p2 | 128 | 0 (0.0%) | 0 | 0 | 0 | 299 | 0 / 140 |  |
| base\_p3 | frozen, p3 | 128 | 160 (53.3%) | 80 | 32 | 48 | 38 | 60 / 40 |  |
| base\_p4 | frozen, p4 | 128 | 224 (74.7%) | 99 | 62 | 63 | 1 | 89 / 5 |  |
| p1\_lr1e-4 | GRPO lr 1e-4, p1 | 128 | 273 (91.0%) | 100 | 97 | 76 | 0 | 134 / 1 |  |
| p4\_lr1e-4 | GRPO lr 1e-4, p4 | 128 | 280 (93.3%) | 99 | 97 | 84 | 0 | 142 / 2 | 0.92222 |
| p4\_s300 | p4, 300 steps | 128 | 278 (92.7%) | 99 | 98 | 81 | 0 | 140 / 2 | 0.92222 |
| p4\_g8 | p4, 8 generations | 128 | 277 (92.3%) | 99 | 97 | 81 | 0 | 139 / 2 |  |
| p4\_r14 | p4, rank 14 (946,176 params) | 128 | 273 (91.0%) | 99 | 97 | 77 | 0 | 135 / 2 |  |
| p4\_hard | p4, trained on hard rows only | 128 | 231 (77.0%) | 91 | 59 | 81 | 15 | 102 / 11 |  |
| sft\_p4 | SFT only, v1 solutions | 128 | 294 (98.0%) | 99 | 99 | 96 | 0 | 156 / 2 |  |
| **sft\_grpo** | sft\_p4 + GRPO 100 steps (final) | 128 | **289 (96.3%)** | 99 | 100 | 90 | 0 | 150 / 1 | **0.98888** |
| sft\_v2 | SFT only, v2 solutions | 128 | 294 (98.0%) | 99 | 100 | 95 | 0 | 155 / 1 |  |
| sft\_v2\_grpo | sft\_v2 + GRPO 100 steps | 128 | 287 (95.7%) | 100 | 100 | 87 | 0 | 147 / 0 |  |

Each difficulty has 100 validation questions, so its count is also its percentage. Bold rows are the required comparisons: frozen base, supplied GRPO baseline and the final method.

Near 96% accuracy one standard error on 300 questions is about 3 questions, so we treated gaps under 5 as noise. The Kaggle public score covers only 180 questions, so selection used validation, not the leaderboard.

## Controlled comparisons and lessons

Each comparison below changes one thing from a reference run, with seed and data held fixed. The two prompt rows also change the token budget from 64 to 128, because p0 runs used the unmodified starter script; a p0 run at 128 tokens would separate the two effects.

| Comparison | Change | Validation | Lesson |
| --- | --- | --- | --- |
| Learning rate | grpo150 → lr1e-4 (2e-5 → 1e-4) | 141 → 150 | The supplied rate barely moved the model in 150 steps; 1e-4 helped mostly on medium (+5). |
| Steps, p0 | lr1e-4 → lr1e-4\_s600 (150 → 600) | 150 → 152 | Within noise. Completions collapsed to a bare “FINAL: N” line and nearly every group had equal rewards, so the gradient vanished. |
| Prompt, frozen | base → base\_p4 (p0 at 64 tokens → p4 at 128) | 140 → 224 | The format the model is asked for matters more than any GRPO setting tried; hard went from 3 to 63. |
| Prompt, after GRPO | lr1e-4 → p4\_lr1e-4 (also 64 → 128 tokens) | 150 → 280 | GRPO keeps and extends a good format: hard rose from 63 (frozen p4) to 84. |
| Prompt wording | p1\_lr1e-4 vs p4\_lr1e-4 | 273 vs 280 | GRPO repaired p1's 295 invalid outputs, but p4 still ended 7 higher, 8 of them on hard. |
| Steps, p4 | p4\_lr1e-4 → p4\_s300 (150 → 300) | 280 → 278 | No gain from training longer. |
| Group size | p4\_lr1e-4 → p4\_g8 (4 → 8 generations) | 280 → 277 | No gain from more samples per question. |
| LoRA rank | p4\_lr1e-4 → p4\_r14 (8 → 14) | 280 → 273 | Extra capacity did not help; the bottleneck is not adapter size. |
| Data selection | p4\_lr1e-4 → p4\_hard (hard rows only) | 280 → 231 | Hard-only training kept hard at 81 but dropped medium from 97 to 59 and raised invalid outputs to 15. |
| SFT warm start | p4\_lr1e-4 → sft\_grpo | 280 → 289 | Teaching the decomposition directly fixed what reward alone did not: hard 84 → 90, medium 97 → 100. |
| GRPO after SFT, v1 | sft\_p4 → sft\_grpo | 294 → 289 | GRPO continuation lowered hard from 96 to 90. |
| Solution format | sft\_p4 vs sft\_v2 | 294 vs 294 | A finer split of 2-digit × 2-digit products did not change SFT accuracy. |
| GRPO after SFT, v2 | sft\_v2 → sft\_v2\_grpo | 294 → 287 | GRPO continuation lowered hard from 95 to 87. |

- **What worked:** asking for a short, plain arithmetic format, then teaching that format with label-checked worked solutions.
- **What did not:** more GRPO compute in any form tried (steps, generations, rank) once the format was fixed.
- **The surprise:** the incremental GRPO contribution after SFT was negative in both SFT variants. The next two sections look at why.

## Error analysis

Every remaining error in the final model is an arithmetic slip inside a correctly structured decomposition. After v2 SFT, GRPO instead taught the model to skip the decomposition. A script checked each “a op b = c” line of the validation traces and reported the first wrong one.

### Final model (sft\_grpo): 11 errors

All 10 hard errors are a × b − c questions; none are (a − b) × c. The model always followed the v1 decomposition, and in 9 of the 11 the first wrong line is off by exactly 10, 100 or 1,000, the signature of a dropped carry or borrow.

| First wrong step | Errors | Examples (model → correct) |
| --- | --- | --- |
| Final subtraction (borrow) | 4 | 871 − 84 = 887 → 787; 7566 − 68 = 7508 → 7498; 1917 − 58 = 1869 → 1859; 4248 − 55 = 4243 → 4193 |
| Two-digit number × tens | 3 | 56 × 70 = 4040 → 3920; 57 × 70 = 4090 → 3990; 67 × 70 = 4790 → 4690 |
| Sum of partial products (carry) | 3 | 1260 + 42 = 1202 → 1302; 2880 + 192 = 2072 → 3072; 1450 + 58 = 1408 → 1508 |
| Easy addition | 1 | 11 + 88 = 109 → 99 |

A full trace of a typical failure (21 × 62 − 88 = 1214):

```
21 * 60 = 1260
21 * 2 = 42
1260 + 42 = 1202
1202 - 88 = 1114
FINAL: 1114
```

### v2 after GRPO (sft\_v2\_grpo): 13 errors

Twelve of the 13 errors skipped the decomposition that v2 SFT taught and wrote the product on one line, such as `27 * 56 = 1592` (correct 1512). Eleven are direct 2-digit × 2-digit products and one is `43 * 7 = 291` (correct 301). The thirteenth repeated its partial products, then added and subtracted 71 instead of subtracting it once.

- **What this suggests:** the v2 format did not fail as a format, since SFT-only v2 scored 294. GRPO moved the model back toward one-line products, the frozen model's habit.
- **Not yet measured:** how often correct sft\_v2\_grpo answers also skip the split. Counting decomposed traces in sft\_v2 vs sft\_v2\_grpo validation output would confirm the shift directly.

## GRPO training diagnostics

After SFT, 93–95% of GRPO groups had four equal rewards, so most of each update came from the KL penalty toward the pre-SFT base model. Over 100 steps that KL roughly halved, consistent with the model drifting back toward the base model's habits.

**KL to the base model during GRPO after SFT** (from the colab\_run.ipynb training logs; KL is logged every 5 steps and each point averages 10 questions). Mean KL over steps 5–25 → 80–100: sft\_grpo 0.33 → 0.18, sft\_v2\_grpo 0.36 → 0.14.

| Step | sft\_grpo KL | sft\_v2\_grpo KL |
| ---: | ---: | ---: |
| 5 | 0.322 | 0.384 |
| 10 | 0.399 | 0.416 |
| 15 | 0.277 | 0.349 |
| 20 | 0.319 | 0.320 |
| 25 | 0.323 | 0.344 |
| 30 | 0.210 | 0.220 |
| 35 | 0.251 | 0.392 |
| 40 | 0.129 | 0.302 |
| 45 | 0.155 | 0.287 |
| 50 | 0.138 | 0.155 |
| 55 | 0.156 | 0.290 |
| 60 | 0.158 | 0.133 |
| 65 | 0.048 | 0.124 |
| 70 | 0.137 | 0.239 |
| 75 | 0.279 | 0.957 |
| 80 | 0.295 | 0.271 |
| 85 | 0.151 | 0.105 |
| 90 | 0.069 | 0.069 |
| 95 | 0.147 | 0.143 |
| 100 | 0.231 | 0.127 |

For a report figure, plot both columns against step as two lines, with a dashed horizontal line at 0.013 for p4\_lr1e-4. The 0.957 at step 75 (sft\_v2\_grpo) is a single spike.

Without SFT the policy stays close to the base (median KL 0.013 for p4\_lr1e-4). SFT starts GRPO at a KL near 0.35, so the penalty has something to pull back.

| Run | Equal-reward groups | Median KL | Completion tokens, first → last quarter | Mean reward, first → last quarter |
| --- | --- | --- | --- | --- |
| grpo150 | 71% | 0.010 | 9.0 → 7.0 | 0.43 → 0.49 |
| lr1e-4 | 85% | 0.061 | 7.2 → 6.6 | 0.47 → 0.52 |
| lr1e-4\_s600 | 90% | 0.069 | 6.7 → 6.5 | 0.52 → 0.58 |
| p1\_lr1e-4 | 62% | 0.115 | 15.2 → 25.8 | 0.38 → 0.88 |
| p4\_lr1e-4 | 87% | 0.013 | 24.0 → 23.7 | 0.79 → 0.92 |
| p4\_s300 | 91% | 0.014 | 23.4 → 24.7 | 0.87 → 0.92 |
| p4\_g8 | 80% | 0.009 | 24.8 → 23.1 | 0.72 → 0.91 |
| p4\_r14 | 90% | 0.012 | 24.3 → 24.1 | 0.82 → 0.91 |
| p4\_hard | 79% | 0.011 | 32.0 → 32.0 | 0.70 → 0.77 |
| sft\_grpo | 94% | 0.184 | 34.0 → 27.5 | 0.96 → 0.96 |
| sft\_v2\_grpo | 93% | 0.279 | 42.9 → 27.5 | 0.94 → 0.99 |

- **p0 gave GRPO almost nothing to work with.** Completions of 6 to 9 tokens are a bare FINAL line, so there was no working to reinforce.
- **Equal-reward groups dominate.** With 4 generations, 62–94% of groups carried no reward signal. Eight generations lowered this to 80% without raising accuracy.
- **The loss is mostly the KL term.** A group with equal rewards has zero advantage, leaving only beta × KL. In every run the logged loss is 0.018 to 0.02 times the logged KL, matching beta = 0.02.
- **Length is a weak signal here.** Completions in the two SFT runs shortened between the first and last quarter, but each log point averages only 10 questions, so the mix of difficulties moves it too.

## Compute, time and memory

The final method trains in 7.1 minutes on one T4: 2.1 min of SFT (9.18 GiB peak) plus 5.0 min of GRPO (1.18 GiB peak). Every adapter has 540,672 trainable parameters except p4\_r14 (946,176), both under the 1,000,000 cap.

| Run | Stage | Train time (min) | Peak GPU memory (GiB) |
| --- | --- | --- | --- |
| grpo150 | GRPO, 150 steps, 64 tokens | 4.6 | 1.18 |
| lr1e-4 | GRPO, 150 steps, 64 tokens | 3.9 | 1.18 |
| lr1e-4\_s600 | GRPO, 600 steps, 64 tokens | 15.3 | 1.18 |
| p1\_lr1e-4 | GRPO, 150 steps | 7.8 | 1.41 |
| p4\_lr1e-4 | GRPO, 150 steps | 6.1 | 1.13 |
| p4\_s300 | GRPO, 300 steps | 12.5 | 1.21 |
| p4\_g8 | GRPO, 150 steps, 8 generations | 5.8 | 1.15 |
| p4\_r14 | GRPO, 150 steps, rank 14 | 6.6 | 1.42 |
| p4\_hard | GRPO, 150 steps, hard rows | 6.9 | 1.14 |
| sft\_p4 | SFT, 226 steps | 2.1 | 9.18 |
| sft\_grpo | GRPO, 100 steps from sft\_p4 | 5.0 | 1.18 |
| sft\_v2 | SFT, 226 steps | 2.4 | 11.32 |
| sft\_v2\_grpo | GRPO, 100 steps from sft\_v2 | 6.1 | 1.41 |

- **Times** cover training only, from each run's `stats.json`; model loading adds well under a minute.
- **Inference:** one greedy pass over the 300 validation questions took 1.1 to 1.7 min including model load (batch 16, 128 tokens).
- **SFT memory** is high because it trains on full batches of 16 sequences without gradient checkpointing. The v2 run logged one allocator out-of-memory retry at 11.3 GiB peak and finished normally.
- **CPU:** frozen-model validation took about 2 min (fp32, 8 threads); the supplied GRPO run took 41.7 min.

## Rules compliance and attribution

Only train.csv labels reach training; test.csv is used once, for the final predictions. Course staff approved the script-written SFT data.

| File | Used for | Not used for |
| --- | --- | --- |
| train.csv | SFT solutions (kept only when the final answer equals the label), GRPO prompts and rewards | — |
| validation.csv | evaluation, model selection, error diagnosis | any training step |
| test.csv | final greedy predictions for Kaggle | training, selection, prompt or solution design |

- **Approvals:** the instructor confirmed that label-matched, script-written worked solutions for train questions may be used for SFT and also in the GRPO reward. A TA confirmed on the course Slack that generating SFT data from the training set with a short Python program is fine, provided there is no test leakage. The GRPO reward in all runs is still the unchanged `reward.py`.
- **Inference:** one fixed prompt (p4), the supplied parser, one greedy completion per question, at most 128 new tokens. No calculator, tool, ensemble or multiple sampling at test time.
- **Prompt examples:** the worked examples in p1 to p4, (52 − 19) × 7 and 47 × 26 − 58, appear in no data split.
- **Validation-guided design:** the v2 solution format was chosen after reading validation accuracy by difficulty. This is model development on validation, not training on it, and should be stated as such.
- **Development check:** while testing the v2 solution script, a local check also ran it on test expressions to confirm the 128-token fit. Nothing from that check was saved or used, and it was re-run on train and validation only with the same result (longest solution 111 tokens, from a train question).

### AI tool use

Code was developed in VS Code with coding agents, as the working agreement allows.

- **Claude Code (Claude Opus 5.5):** planning, the Colab notebook, `baseline2.py` (prompt variants, SFT, solution script, GRPO options), result analysis and these notes.
- **OpenAI Codex:** the CPU workflow (`baseline_cpu.py`, `docs/CPU_WORKFLOW.md`), CPU reference runs and a CPU safety-net test prediction.

## Reproduction and repository

These commands reproduce the submitted model from the repository root on one CUDA GPU:

```bash
python -m pip install -r requirements.txt && python reward.py
python baseline2.py sft --prompt p4 --output runs/sft_p4
python baseline2.py train --prompt p4 --init-adapter runs/sft_p4/adapter --steps 100 --rank 8 --lr 1e-4 --seed 42 --output runs/sft_grpo
python baseline2.py predict --prompt p4 --data validation.csv --adapter runs/sft_grpo/adapter --output runs/sft_grpo_validation.csv
python baseline2.py predict --prompt p4 --data test.csv --adapter runs/sft_grpo/adapter --output submission_sft_grpo.csv
```

- **Defaults these rely on:** SFT uses v1 solutions, lr 2e-4, 2 epochs, batch 16, rank 8, seed 42. GRPO uses 128 completion tokens, 256 prompt tokens, 4 generations, temperature 0.9, beta 0.02 and loss `grpo`. Prediction is greedy, batch 16, 128 tokens.
- **Version note:** later edits to `baseline2.py` added `--solution` and `--beta`/`--loss-type`; their defaults reproduce the submitted run. The v1 solutions match the earlier script on all 2,100 train and validation questions, and the new GRPO flags default to the old fixed values.
- **Submitted file:** `submission_sft_grpo.csv`, uploaded to Kaggle as `submission_grpo.csv`.

### Repository checklist

- [ ] Copy the Drive folder `dl_p2_runs` (adapters, logs, `stats.json`, `history.json`, predictions and traces) into `runs/colab/`
- [ ] Commit the final adapter `sft_grpo/adapter` and the submitted CSV
- [ ] Commit the executed `colab_run.ipynb` with outputs and `reward_curve.png`
- [ ] Commit `baseline2.py`, `reward.py`, `baseline.py`, `requirements.txt`, CPU files and a README with the commands above
- [ ] Make the repository public and put its link on page one of the report

## Open items and report outline

The report is due Dec 15, 11:59 PM ET (PDF, at most 8 pages). The experiment in flight tests whether GRPO can keep the SFT gains.

- [ ] **Cell 17, GRPO that keeps SFT:** from sft\_p4, 100 GRPO steps with beta 0 (no KL pull toward the base model) and loss `dr_grpo` (no length bias), at lr 1e-4 and 2e-5. At 294 or more, GRPO no longer hurts SFT and this becomes the best GRPO-based result.
- [ ] **Decomposition rate:** count split vs one-line products in sft\_v2 and sft\_v2\_grpo validation traces, to confirm the shift seen in the errors.
- [ ] **Token budget:** evaluate frozen Qwen with p0 at 128 tokens, to separate the prompt effect from the 64 → 128 change.
- [ ] **CPU reproduction:** score the CPU-trained supplied GRPO adapter on validation and compare with the T4 result (141).
- [ ] **Private score:** record the private leaderboard result once Kaggle releases it.
- [ ] **Page one:** team members and the public repository link.

### Suggested report outline

1. Overview: task, final method, headline numbers, team and repo link
2. Setup: data, rules, compute (HPC outage, Colab T4, CPU reproduction)
3. Method: LoRA placement and count, prompt p4, script-written SFT data, GRPO settings
4. Results: required comparison (base, supplied GRPO, SFT-only, final) and the full run table
5. Controlled comparisons and negative results
6. Analysis: error categories, GRPO diagnostics, why GRPO after SFT lost accuracy
7. Lessons learned and limitations
8. Reproducibility, compute, references and AI tool use
