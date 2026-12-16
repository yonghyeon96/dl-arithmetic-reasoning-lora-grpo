# 16. 실험 v2: (1) sft_grpo 오답 분석 → (2) 2자리×2자리 곱셈을 더 잘게 쪼갠 풀이(v2)로 SFT → GRPO 100 step
#     → validation → (3) 보고서용 SFT-only 평가. 교체 기준: validation 294/300 이상 (현재 sft_grpo 289)
import re
OPS = {'+': lambda x, y: x + y, '-': lambda x, y: x - y, '*': lambda x, y: x * y}
STEP = re.compile(r'^\s*(-?\d+)\s*([-+*])\s*(-?\d+)\s*=\s*(-?\d+)\s*$')

def error_report(name):  # validation 오답마다 처음 틀린 계산 줄을 표시 (보고서용 오답 분석)
    traces = [json.loads(l) for l in (OUT / f'{name}_validation.jsonl').read_text().splitlines() if l.strip()]
    wrong = [t for t in traces if t['prediction'] != int(LABELS[t['id']]['answer'])]
    print(f'\n{name}: 오답 {len(wrong)}개')
    for t in wrong:
        row, bad = LABELS[t['id']], None
        for line in t['completion'].splitlines():
            m = STEP.match(line)
            if m and OPS[m[2]](int(m[1]), int(m[3])) != int(m[4]): bad = line.strip(); break
        print(f"- [{row['difficulty']}] {row['expression']} = {row['answer']} | 예측 {t['prediction']} | "
              f"첫 오류: {bad or '(계산 줄은 모두 맞음: 단계 누락/구성 오류)'}")
        print('    ' + t['completion'].strip().replace('\n', ' | '))

error_report('sft_grpo')

Path('baseline2.py').write_text(r'''"""baseline.py with a selectable fixed prompt and a 128-token budget.

Only the prompt template and token limits differ from baseline.py. The answer
parser and the GRPO reward are imported unchanged from reward.py. Each prompt
inserts only the expression; the worked examples are fixed text and do not
appear in any data split.
"""
import argparse, csv, json, random, re, time
from pathlib import Path
from reward import parse_answer, INVALID

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
CAP = 1_000_000
EXAMPLE = 'Example for (52 - 19) * 7:\n52 - 19 = 33\n33 * 7 = 231\nFINAL: 231'
CALCULATOR = ('You are a calculator. Show the working as plain-text lines of the form "a op b = c", one operation '
              'per line, with no words and no LaTeX. The last line must be FINAL: followed by the integer answer.')
# (system message or None, user message). Only {e} varies per question.
PROMPTS = {
    # p0: the supplied prompt (reward.messages), kept for reference.
    'p0': (None, 'Calculate {e}. Use standard order of operations. Show brief working if helpful. '
                 'End with a separate line FINAL: followed by the integer answer. For example: FINAL: 42'),
    # p1, p2: "step by step" triggered long LaTeX explanations; 295/300 and 299/300 invalid on validation.
    'p1': (None, 'Calculate {e}. Use standard order of operations. Work step by step, one operation per line. '
                 'End with a separate line FINAL: followed by the integer answer.\n' + EXAMPLE),
    'p2': (None, 'Calculate {e}. Use standard order of operations: parentheses first, then multiplication, '
                 'then addition and subtraction. Work step by step, one operation per line, and split a '
                 'multiplication into tens and ones. End with a separate line FINAL: followed by the integer answer.\n'
                 'Example for 47 * 26 - 58:\n47 * 26 = 47 * 20 + 47 * 6 = 940 + 282 = 1222\n1222 - 58 = 1164\nFINAL: 1164'),
    # p3: plain-text calculation lines, user message only.
    'p3': (None, 'Calculate {e}. Use standard order of operations. Write each intermediate result on its own line '
                 'as "a op b = c", in plain text with no words and no LaTeX. '
                 'End with a separate line FINAL: followed by the integer answer.\n' + EXAMPLE),
    # p4: fixed calculator system message + worked example.
    'p4': (CALCULATOR, 'Calculate {e}. Use standard order of operations.\n' + EXAMPLE),
}


def messages(expression, prompt):
    system, user = PROMPTS[prompt]
    head = [{'role': 'system', 'content': system}] if system else []
    return head + [{'role': 'user', 'content': user.format(e=expression)}]


def split_first(x, y):
    """x * y as (tens of x) * y + (ones of x) * y, e.g. 47 * 6 -> 40 * 6, 7 * 6, 240 + 42."""
    r = x * y; t, u = x - x % 10, x % 10
    if x < 10 or u == 0: return [f'{x} * {y} = {r}'], r
    return [f'{t} * {y} = {t * y}', f'{u} * {y} = {u * y}', f'{t * y} + {u * y} = {r}'], r


def mul_steps(x, y, fine=False):
    """Multiplication as partial products then a sum; splits the factor that has two digits.

    fine=True (solution v2) also splits both partial products of a 2-digit by 2-digit multiplication,
    e.g. 47 * 26 -> 40 * 20, 7 * 20, 800 + 140, 40 * 6, 7 * 6, 240 + 42, 940 + 282.
    """
    r = x * y
    if x < 0 or y < 0 or (x < 10 and y < 10):
        return [f'{x} * {y} = {r}'], r
    if y < 10: return split_first(x, y)
    t, u = y - y % 10, y % 10
    if u == 0: return [f'{x} * {y} = {r}'], r
    if fine and x >= 10:
        (l1, a), (l2, b) = split_first(x, t), split_first(x, u)
    else:
        a, b = x * t, x * u; l1, l2 = [f'{x} * {t} = {a}'], [f'{x} * {u} = {b}']
    return l1 + l2 + [f'{a} + {b} = {r}'], r


def solution(expr, fine=False):
    """Script-written worked solution for a TRAIN expression (SFT only; never used for prediction)."""
    n = [int(v) for v in re.findall(r'\d+', expr)]
    if re.fullmatch(r'\d+ \+ \d+', expr): r = n[0] + n[1]; lines = [f'{n[0]} + {n[1]} = {r}']
    elif re.fullmatch(r'\d+ - \d+', expr): r = n[0] - n[1]; lines = [f'{n[0]} - {n[1]} = {r}']
    elif re.fullmatch(r'\d+ \* \d+', expr): lines, r = mul_steps(n[0], n[1], fine)
    elif re.fullmatch(r'\d+ \+ \d+ \* \d+', expr):
        lines, q = mul_steps(n[1], n[2], fine); r = n[0] + q; lines += [f'{n[0]} + {q} = {r}']
    elif re.fullmatch(r'\d+ \* \d+ - \d+', expr):
        lines, q = mul_steps(n[0], n[1], fine); r = q - n[2]; lines += [f'{q} - {n[2]} = {r}']
    elif re.fullmatch(r'\(\d+ - \d+\) \* \d+', expr):
        d = n[0] - n[1]; lines, r = mul_steps(d, n[2], fine); lines = [f'{n[0]} - {n[1]} = {d}'] + lines
    else:
        return None, None
    return '\n'.join(lines + [f'FINAL: {r}']), r


def load_base():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available(): raise RuntimeError('Select a GPU runtime.')
    bf16 = torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.bfloat16 if bf16 else torch.float16
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side='left')
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dtype, attn_implementation='sdpa').to('cuda')
    return model, tok, bf16


def train(a):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import set_seed
    from trl import GRPOConfig, GRPOTrainer
    from reward import arithmetic_reward
    set_seed(a.seed)
    model, tok, bf16 = load_base()
    if a.init_adapter:  # continue from an SFT adapter
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(a.init_adapter), is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', r=a.rank, lora_alpha=2 * a.rank,
                                                 target_modules=['q_proj', 'v_proj'], lora_dropout=0.0, bias='none'))
    for p in model.parameters():
        if p.requires_grad: p.data = p.data.float()
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Trainable parameters: {n:,}'); assert 0 < n <= CAP
    with open(a.data, newline='') as f: rows = list(csv.DictReader(f))
    ds = Dataset.from_list([{'prompt': messages(r['expression'], a.prompt), 'answer': int(r['answer'])} for r in rows])
    # Same GRPO settings as baseline.py except the prompt, max_prompt_length and max_completion_length.
    cfg = GRPOConfig(output_dir=str(a.output), max_steps=a.steps, per_device_train_batch_size=2,
                     gradient_accumulation_steps=4, num_generations=a.num_generations, max_prompt_length=a.max_prompt,
                     max_completion_length=a.max_tokens, learning_rate=a.lr, temperature=a.temperature, top_p=1.0,
                     top_k=None, beta=0.02, loss_type='grpo', num_iterations=1, fp16=not bf16, bf16=bf16,
                     gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
                     use_vllm=False, logging_steps=5, save_strategy='no', report_to='none',
                     remove_unused_columns=False, seed=a.seed)
    trainer = GRPOTrainer(model=model, args=cfg, processing_class=tok, reward_funcs=arithmetic_reward, train_dataset=ds)
    start = time.monotonic(); torch.cuda.reset_peak_memory_stats()
    trainer.train()
    trainer.save_model(str(a.output / 'adapter')); tok.save_pretrained(str(a.output / 'adapter'))
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / 'history.json').write_text(json.dumps(trainer.state.log_history, indent=2))
    stats = {'trainable_parameters': n, 'seconds': time.monotonic() - start,
             'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30, 'gpu': torch.cuda.get_device_name(),
             'steps': a.steps, 'seed': a.seed, 'lr': a.lr, 'rank': a.rank, 'prompt': a.prompt,
             'prompt_text': PROMPTS[a.prompt], 'max_completion_tokens': a.max_tokens, 'max_prompt_tokens': a.max_prompt,
             'num_generations': a.num_generations, 'temperature': a.temperature,
             'init_adapter': str(a.init_adapter) if a.init_adapter else None}
    (a.output / 'stats.json').write_text(json.dumps(stats, indent=2)); print(stats)


def sft(a):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import set_seed
    set_seed(a.seed); random.seed(a.seed)
    model, tok, bf16 = load_base()
    model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', r=a.rank, lora_alpha=2 * a.rank,
                                             target_modules=['q_proj', 'v_proj'], lora_dropout=0.0, bias='none'))
    for p in model.parameters():
        if p.requires_grad: p.data = p.data.float()
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Trainable parameters: {n:,}'); assert 0 < n <= CAP
    with open(a.data, newline='') as f: rows = list(csv.DictReader(f))
    data = []
    for r in rows:  # keep a script-written solution only if its final answer matches the train label
        sol, val = solution(r['expression'], fine=a.solution == 'v2')
        if sol is None or val != int(r['answer']) or parse_answer(sol) != int(r['answer']): continue
        msgs = messages(r['expression'], a.prompt)
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        full = tok.apply_chat_template(msgs + [{'role': 'assistant', 'content': sol}], tokenize=False)
        assert full.startswith(prompt)
        data.append((tok(full, add_special_tokens=False)['input_ids'], len(tok(prompt, add_special_tokens=False)['input_ids'])))
    if a.limit: data = data[:a.limit]
    print(f'SFT examples: {len(data)} of {len(rows)} train rows (solution final == label)', flush=True)
    device = next(model.parameters()).device
    use_amp = device.type == 'cuda'
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    total = a.epochs * ((len(data) + a.batch - 1) // a.batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1 - s / total)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp and not bf16)
    if use_amp: torch.cuda.reset_peak_memory_stats()
    model.train(); step = 0; history = []; start = time.monotonic()
    for epoch in range(a.epochs):
        random.shuffle(data)
        for i in range(0, len(data), a.batch):
            batch = data[i:i + a.batch]; L = max(len(ids) for ids, _ in batch)
            input_ids = torch.full((len(batch), L), tok.pad_token_id); labels = torch.full((len(batch), L), -100)
            attn = torch.zeros((len(batch), L), dtype=torch.long)
            for k, (ids, pl) in enumerate(batch):  # loss on the solution tokens only
                input_ids[k, :len(ids)] = torch.tensor(ids); attn[k, :len(ids)] = 1
                labels[k, pl:len(ids)] = torch.tensor(ids[pl:])
            with torch.autocast(device.type, dtype=torch.bfloat16 if bf16 else torch.float16, enabled=use_amp):
                loss = model(input_ids=input_ids.to(device), attention_mask=attn.to(device), labels=labels.to(device)).loss
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
            step += 1; history.append({'step': step, 'epoch': epoch, 'loss': loss.item()})
            if step % 20 == 0 or step == total: print(f'SFT step {step}/{total} loss {loss.item():.4f}', flush=True)
    model.save_pretrained(str(a.output / 'adapter')); tok.save_pretrained(str(a.output / 'adapter'))
    (a.output / 'sft_history.json').write_text(json.dumps(history, indent=2))
    stats = {'trainable_parameters': n, 'seconds': time.monotonic() - start,
             'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30 if use_amp else None,
             'gpu': torch.cuda.get_device_name() if use_amp else 'cpu', 'mode': 'sft', 'examples': len(data),
             'epochs': a.epochs, 'batch': a.batch, 'lr': a.lr, 'rank': a.rank, 'seed': a.seed, 'prompt': a.prompt,
             'solution': a.solution,
             'prompt_text': PROMPTS[a.prompt]}
    (a.output / 'stats.json').write_text(json.dumps(stats, indent=2)); print(stats)


def predict(a):
    import torch
    from peft import PeftModel
    model, tok, _ = load_base()
    if a.adapter: model = PeftModel.from_pretrained(model, str(a.adapter))
    model.eval(); model.config.use_cache = True
    with open(a.data, newline='') as f: rows = list(csv.DictReader(f))
    if a.limit: rows = rows[:a.limit]
    preds = []; traces = []
    for i in range(0, len(rows), a.batch):
        batch = rows[i:i + a.batch]
        prompts = [tok.apply_chat_template(messages(r['expression'], a.prompt), tokenize=False, add_generation_prompt=True) for r in batch]
        inputs = tok(prompts, padding=True, add_special_tokens=False, return_tensors='pt').to('cuda')
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=a.max_tokens, do_sample=False, pad_token_id=tok.pad_token_id, use_cache=True)
        texts = tok.batch_decode(ids[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        for r, t in zip(batch, texts):
            pred = parse_answer(t); preds.append({'id': r['id'], 'answer': pred}); traces.append({'id': r['id'], 'completion': t, 'prediction': pred})
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['id', 'answer']); w.writeheader(); w.writerows(preds)
    a.output.with_suffix('.jsonl').write_text(''.join(json.dumps(t) + '\n' for t in traces))
    print(f'prompt={a.prompt} max_new_tokens={a.max_tokens} invalid={sum(p["answer"] == INVALID for p in preds)}')
    if rows and 'answer' in rows[0]:
        for level in ('all', 'easy', 'medium', 'hard'):
            pairs = [(r, p) for r, p in zip(rows, preds) if level == 'all' or r['difficulty'] == level]
            if pairs: print(f'{level}: {sum(int(r["answer"]) == p["answer"] for r, p in pairs) / len(pairs):.2%} (n={len(pairs)})')
    print(f'Saved {len(preds)} predictions to {a.output}')


def tokens_128(value):
    value = int(value)
    if not 1 <= value <= 128: raise argparse.ArgumentTypeError('must be between 1 and 128')
    return value


if __name__ == '__main__':
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest='mode', required=True)
    t = sub.add_parser('train'); e = sub.add_parser('predict'); s = sub.add_parser('sft')
    s.add_argument('--prompt', choices=sorted(PROMPTS), default='p4'); s.add_argument('--data', type=Path, default=Path('train.csv'))
    s.add_argument('--output', type=Path, default=Path('sft')); s.add_argument('--rank', type=int, default=8)
    s.add_argument('--lr', type=float, default=2e-4); s.add_argument('--epochs', type=int, default=2)
    s.add_argument('--batch', type=int, default=16); s.add_argument('--seed', type=int, default=42); s.add_argument('--limit', type=int, default=0)
    s.add_argument('--solution', choices=['v1', 'v2'], default='v1')  # v2: finer split of 2-digit x 2-digit products
    for c in (t, e):
        c.add_argument('--prompt', choices=sorted(PROMPTS), default='p4')
        c.add_argument('--max-tokens', type=tokens_128, default=128)
    t.add_argument('--data', type=Path, default=Path('train.csv')); t.add_argument('--output', type=Path, default=Path('run2'))
    t.add_argument('--steps', type=int, default=150); t.add_argument('--rank', type=int, default=8)
    t.add_argument('--lr', type=float, default=1e-4); t.add_argument('--seed', type=int, default=42)
    t.add_argument('--max-prompt', type=int, default=256)
    t.add_argument('--num-generations', type=int, default=4); t.add_argument('--temperature', type=float, default=0.9)
    t.add_argument('--init-adapter', type=Path)
    e.add_argument('--data', type=Path, default=Path('validation.csv')); e.add_argument('--adapter', type=Path)
    e.add_argument('--output', type=Path, default=Path('predictions2.csv')); e.add_argument('--batch', type=int, default=16)
    e.add_argument('--limit', type=int, default=0)
    a = p.parse_args(); {'train': train, 'predict': predict, 'sft': sft}[a.mode](a)
''')
shutil.copy('baseline2.py', OUT / 'baseline2.py')
RUNS['sft_v2'] = dict(prompt='p4')
if not (OUT / 'sft_v2' / 'adapter' / 'adapter_model.safetensors').exists():
    run(['baseline2.py', 'sft', '--prompt', 'p4', '--solution', 'v2', '--output', OUT / 'sft_v2'], 'sft_v2_train.log')
RUNS['sft_v2_grpo'] = dict(prompt='p4', steps=100, rank=8, lr=1e-4)
if not (OUT / 'sft_v2_grpo' / 'adapter' / 'adapter_model.safetensors').exists():
    run(['baseline2.py', 'train', '--prompt', 'p4', '--init-adapter', OUT / 'sft_v2' / 'adapter', '--steps', 100,
         '--rank', 8, '--lr', 1e-4, '--seed', SEED, '--output', OUT / 'sft_v2_grpo'], 'sft_v2_grpo_train.log')
if not (OUT / 'sft_v2_grpo_validation.csv').exists():
    predict('sft_v2_grpo_validation', 'validation.csv', OUT / 'sft_v2_grpo' / 'adapter')
SCORES = summarize()
error_report('sft_v2_grpo')

# (3) 보고서용: SFT만 한 체크포인트도 평가해 GRPO가 더한 효과를 측정 (각 1분 내외, 제출 후보 아님)
for name in ('sft_p4', 'sft_v2'):
    if not (OUT / f'{name}_validation.csv').exists():
        predict(f'{name}_validation', 'validation.csv', OUT / name / 'adapter')
SCORES = summarize()
