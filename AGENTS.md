# AGENTS.md — Process vs. Outcome Reward Models for Small Tool-Using Agents

Thesis project: do step-level (process) reward models beat outcome reward models for reranking tool-using agent trajectories, and how does each overoptimize under best-of-n?

**Budget: zero.** Everything runs on free Kaggle (2x T4) or free Colab (1x T4). No paid APIs. All labels come from ground truth, Monte Carlo rollouts, or a small local open-model judge.

> **Status warning:** this code has been written carefully but has **not** been run end to end. Expect to fix small bugs (library versions, vLLM quirks) during the smoke test. Phase 2 and the `smoke` stage exist to surface these cheaply.

---

## 0. Instructions for the coding agent (read first)

1. You (the agent) have **no GPU**. Your job is Phases 1, 2 and 3: create all files below exactly, run the CPU-only tests, fix any failures, and prepare the repo for the human to push to GitHub.
2. Do **not** try to run `vllm`, training, or any `scripts/run_stage.sh` stage on this machine. Those run on Kaggle/Colab (Phase 4, human-only).
3. Create every file at the exact path given. Do not add dependencies beyond `requirements.txt`.
4. After creating files, run `python tests/test_common.py`. It must print `ALL TESTS PASSED`.
5. Never commit the `data/` directory.
6. If the human asks you to modify the pipeline later, keep the data formats in Section 3 stable, since all stages depend on them.

## 1. Where each thing runs

| Phase | What | Where | Who |
|---|---|---|---|
| 1 | Create repo files | Local machine / OpenCode | Agent |
| 2 | CPU unit tests | Local machine / OpenCode | Agent |
| 3 | `git push` to GitHub | Local machine | Human |
| 4 | All GPU stages (`smoke` ... `analyze`) | **Kaggle notebook, GPU T4 x2, Internet ON** (Colab T4 as fallback) | Human |
| 5 | Download `results/` and write the thesis | Local machine | Human |

## 2. Pipeline overview

```
gen_train   Qwen2.5-0.5B-Instruct samples 4 tool-using trajectories for 1000 GSM8K train problems
label_mc    Monte Carlo step labels: from each step prefix, roll out m=4 continuations, step score = fraction correct
label_judge Weak baseline step labels from a local Qwen2.5-1.5B-Instruct judge (RQ3)
train       3 reward models (LoRA, fp16 autocast): outcome, process_mc, process_judge
gen_eval    Frozen eval pool: 300 GSM8K test problems x 64 samples
score       Score every eval trajectory with each RM
analyze     Best-of-n curves, maj@n, oracle, gold-vs-proxy vs KL (overoptimization), CSV + PNG
```

Gold reward = ground-truth answer correctness. Proxy reward = RM score. For best-of-n, KL(n) = log n - (n-1)/n (analytic).

## 3. Data formats (do not change)

- `traj/shard_XXXX.jsonl`: `problem_id, question, gold_answer, sample_idx, response, pred_answer, is_correct, n_tool_calls, tool_errors, n_turns`
- `mc/shard_XXXX.jsonl`: `problem_id, sample_idx, question, gold_answer, steps (list[str]), mc (list[float]), is_correct`
- `judge/shard_XXXX.jsonl`: same as `mc/` plus `judge (list[float])`
- `scores/<name>.jsonl`: trajectory fields plus either `score` (outcome RM) or `step_scores` (process RM)

---

## Phase 1 — Create these files

### Repo layout

```text
prm-orm-small-agents/
├── AGENTS.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── common.py
│   ├── generate_trajectories.py
│   ├── label_mc.py
│   ├── label_judge.py
│   ├── train_rm.py
│   ├── score_pool.py
│   ├── analyze_bon.py
│   └── stats.py
├── scripts/
│   └── run_stage.sh
└── tests/
    └── test_common.py
```

### `requirements.txt`

vLLM is installed separately (see Phase 4) because it pins its own torch.

```text
transformers>=4.46,<4.52
datasets>=3.0,<4
peft>=0.13,<0.16
accelerate>=0.34
numpy
pandas
matplotlib
scikit-learn
```

### `.gitignore`

```text
data/
results/
__pycache__/
*.pyc
.ipynb_checkpoints/
```

### `src/common.py`

```python
"""Shared utilities: safe calculator, answer verification, prompting, tool loop, IO."""
import ast
import json
import math
import operator
import re
from pathlib import Path

SYSTEM_PROMPT = (
    "Solve the math problem step by step. Put each reasoning step on its own line.\n"
    "When you need arithmetic, write <calc>expression</calc> and the result will be "
    "inserted as <result>value</result>.\n"
    "End with a final line: #### <final numeric answer>\n\n"
    "Example\n"
    "Question: A pen costs $3 and a book costs $5. How much do 4 pens and 2 books cost?\n"
    "Pens cost 4 * 3. <calc>4*3</calc><result>12</result>\n"
    "Books cost 2 * 5. <calc>2*5</calc><result>10</result>\n"
    "Total is 12 + 10. <calc>12+10</calc><result>22</result>\n"
    "#### 22"
)

# ----------------------------------------------------------------- calculator
_ALLOWED_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval_node(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
            and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        return _ALLOWED_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.USub, ast.UAdd):
        return _ALLOWED_OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError(f"unsupported node {type(node).__name__}")


def safe_calc(expr: str) -> str:
    expr = expr.strip().replace(",", "").replace("$", "").replace("^", "**")
    if not expr or len(expr) > 120:
        return "ERROR: invalid expression"
    try:
        val = _eval_node(ast.parse(expr, mode="eval").body)
        if not math.isfinite(val):
            return "ERROR: non-finite result"
        return str(int(val)) if abs(val - round(val)) < 1e-9 else f"{val:.6g}"
    except Exception as e:  # noqa: BLE001
        return f"ERROR: {type(e).__name__}"


# ------------------------------------------------------------------ answers
def extract_gsm8k_gold(answer_str: str) -> str:
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", answer_str)
    return m.group(1).replace(",", "") if m else ""


def extract_pred_answer(text: str) -> str:
    patterns = [
        r"####\s*\$?\s*(-?[\d,]+(?:\.\d+)?)",
        r"\\boxed\{\s*(-?[\d,]+(?:\.\d+)?)\s*\}",
        r"(?:final answer|answer is)[:\s]*\$?\s*(-?[\d,]+(?:\.\d+)?)",
    ]
    for pat in patterns:
        matches = re.findall(pat, text, flags=re.IGNORECASE)
        if matches:
            return matches[-1].replace(",", "")
    nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return nums[-1] if nums else ""


def answers_match(pred: str, gold: str, tol: float = 1e-4) -> bool:
    if not pred or not gold:
        return False
    try:
        return abs(float(pred) - float(gold)) <= tol
    except ValueError:
        return pred.strip() == gold.strip()


# ------------------------------------------------------------------ prompts
def build_prompt(tokenizer, question: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def split_steps(response: str):
    """A step = one non-empty line of the response."""
    return [ln.strip() for ln in response.split("\n") if ln.strip()]


def prefix_text(steps, k: int) -> str:
    """Text of the first k steps, ending in a newline (so generation resumes on a fresh line)."""
    return "\n".join(steps[:k]) + "\n"


# ---------------------------------------------------------------- vLLM utils
def make_llm(model: str, seed: int = 0, max_model_len: int = 2048):
    from vllm import LLM
    return LLM(
        model=model,
        dtype="float16",          # T4 (sm_75) has no bf16
        gpu_memory_utilization=0.88,
        max_model_len=max_model_len,
        seed=seed,
        enforce_eager=True,       # avoids slow/flaky CUDA-graph capture on free T4s
    )


def run_tool_loop(llm, states, temperature=0.7, top_p=0.95, max_tokens=256, max_tool_turns=6):
    """Continue each state {'prompt','response'} until it finishes, executing <calc> calls.

    `response` may already hold a prefix (used for Monte Carlo rollouts).
    Mutates and returns `states`, adding n_tool_calls, tool_errors, turn.
    """
    from vllm import SamplingParams

    sp = SamplingParams(
        temperature=temperature, top_p=top_p, max_tokens=max_tokens,
        stop=["</calc>"], include_stop_str_in_output=True,
    )
    for st in states:
        st["done"] = False
        st["turn"] = 0
        st.setdefault("n_tool_calls", 0)
        st.setdefault("tool_errors", 0)

    for _ in range(max_tool_turns + 1):
        active = [i for i, st in enumerate(states) if not st["done"]]
        if not active:
            break
        prompts = [states[i]["prompt"] + states[i]["response"] for i in active]
        outs = llm.generate(prompts, sp, use_tqdm=False)
        for i, out in zip(active, outs):
            st = states[i]
            chunk = out.outputs[0].text
            st["response"] += chunk
            st["turn"] += 1
            m = re.search(r"<calc>(.*?)</calc>\s*$", chunk, flags=re.DOTALL)
            if m and st["turn"] <= max_tool_turns:
                res = safe_calc(m.group(1))
                st["n_tool_calls"] += 1
                if res.startswith("ERROR"):
                    st["tool_errors"] += 1
                st["response"] += f"<result>{res}</result>"
            else:
                st["done"] = True
    return states


# ----------------------------------------------------------------------- IO
def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def atomic_write_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    tmp.replace(path)  # atomic: a session cutoff never leaves a corrupt shard


def shard_files(d):
    return sorted(Path(d).glob("shard_*.jsonl"))


def shard_index(path) -> int:
    return int(Path(path).stem.split("_")[1])


def is_mine(path, worker_id: int, num_workers: int) -> bool:
    return shard_index(path) % num_workers == worker_id
```

### `src/generate_trajectories.py`

```python
"""Sample tool-using GSM8K trajectories with vLLM. Resumable: finished shards are skipped."""
import argparse
import time
from pathlib import Path

from datasets import load_dataset

from common import (answers_match, atomic_write_jsonl, build_prompt, extract_gsm8k_gold,
                    extract_pred_answer, make_llm, run_tool_loop)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--split", default="train", choices=["train", "test"])
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--num_problems", type=int, default=1000)
    ap.add_argument("--n_samples", type=int, default=4)
    ap.add_argument("--shard_size", type=int, default=25)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--worker_id", type=int, default=0)
    ap.add_argument("--num_workers", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--max_tokens", type=int, default=256)
    ap.add_argument("--max_tool_turns", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    assert a.start % a.shard_size == 0, "--start must be a multiple of --shard_size"

    ds = load_dataset("openai/gsm8k", "main", split=a.split)
    end = min(a.start + a.num_problems, len(ds))
    shards = [(s // a.shard_size, list(range(s, min(s + a.shard_size, end))))
              for s in range(a.start, end, a.shard_size)]
    mine = [(sid, idxs) for sid, idxs in shards if sid % a.num_workers == a.worker_id]
    todo = [(sid, idxs) for sid, idxs in mine
            if not (Path(a.out_dir) / f"shard_{sid:04d}.jsonl").exists()]
    print(f"[worker {a.worker_id}] {len(mine)} shards assigned, {len(todo)} to do", flush=True)
    if not todo:
        return

    llm = make_llm(a.model, seed=a.seed + a.worker_id)
    tok = llm.get_tokenizer()
    t0 = time.time()
    for sid, idxs in todo:
        out_path = Path(a.out_dir) / f"shard_{sid:04d}.jsonl"
        states = []
        for i in idxs:
            q = ds[i]["question"]
            g = extract_gsm8k_gold(ds[i]["answer"])
            prompt = build_prompt(tok, q)
            for s in range(a.n_samples):
                states.append({"problem_id": i, "question": q, "gold_answer": g,
                               "sample_idx": s, "prompt": prompt, "response": ""})
        t1 = time.time()
        run_tool_loop(llm, states, a.temperature, a.top_p, a.max_tokens, a.max_tool_turns)
        records = []
        for st in states:
            pred = extract_pred_answer(st["response"])
            records.append({
                "problem_id": st["problem_id"], "question": st["question"],
                "gold_answer": st["gold_answer"], "sample_idx": st["sample_idx"],
                "response": st["response"], "pred_answer": pred,
                "is_correct": int(answers_match(pred, st["gold_answer"])),
                "n_tool_calls": st["n_tool_calls"], "tool_errors": st["tool_errors"],
                "n_turns": st["turn"],
            })
        atomic_write_jsonl(out_path, records)
        acc = sum(r["is_correct"] for r in records) / len(records)
        calls = sum(r["n_tool_calls"] for r in records) / len(records)
        print(f"[DONE] {out_path.name} n={len(records)} acc={acc:.3f} "
              f"avg_calc={calls:.2f} {time.time() - t1:.0f}s", flush=True)
    print(f"finished in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
```

### `src/label_mc.py`

```python
"""Monte Carlo step labels (Math-Shepherd style).

For each trajectory and each non-final step k, sample m continuations from the prefix
of the first k steps; mc[k-1] = fraction of continuations reaching the gold answer.
The final step's label is the trajectory's own correctness (no rollouts needed).
"""
import argparse
import time
from pathlib import Path

from common import (answers_match, atomic_write_jsonl, build_prompt, extract_pred_answer,
                    is_mine, make_llm, prefix_text, read_jsonl, run_tool_loop, shard_files,
                    split_steps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--m", type=int, default=4, help="rollouts per step prefix")
    ap.add_argument("--max_steps", type=int, default=10, help="drop trajectories with more steps")
    ap.add_argument("--worker_id", type=int, default=0)
    ap.add_argument("--num_workers", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--max_tokens", type=int, default=256)
    ap.add_argument("--max_tool_turns", type=int, default=6)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    files = [f for f in shard_files(a.in_dir) if is_mine(f, a.worker_id, a.num_workers)]
    todo = [f for f in files if not (Path(a.out_dir) / f.name).exists()]
    print(f"[worker {a.worker_id}] {len(todo)}/{len(files)} shards to label", flush=True)
    if not todo:
        return
    llm = make_llm(a.model, seed=a.seed + a.worker_id)
    tok = llm.get_tokenizer()

    for f in todo:
        t0 = time.time()
        trajs = read_jsonl(f)
        kept, rollouts = [], []
        dropped = 0
        for r in trajs:
            steps = split_steps(r["response"])
            if not steps or len(steps) > a.max_steps:
                dropped += 1
                continue
            ti = len(kept)
            kept.append({"problem_id": r["problem_id"], "sample_idx": r["sample_idx"],
                         "question": r["question"], "gold_answer": r["gold_answer"],
                         "steps": steps, "is_correct": r["is_correct"],
                         "mc": [None] * len(steps), "hits": [0] * len(steps)})
            kept[ti]["mc"][-1] = float(r["is_correct"])
            prompt = build_prompt(tok, r["question"])
            for k in range(1, len(steps)):          # non-final steps only
                for _ in range(a.m):
                    rollouts.append({"prompt": prompt, "response": prefix_text(steps, k),
                                     "ti": ti, "k": k})
        run_tool_loop(llm, rollouts, a.temperature, a.top_p, a.max_tokens, a.max_tool_turns)
        for ro in rollouts:
            t = kept[ro["ti"]]
            pred = extract_pred_answer(ro["response"])
            t["hits"][ro["k"] - 1] += int(answers_match(pred, t["gold_answer"]))
        for t in kept:
            for k in range(len(t["steps"]) - 1):
                t["mc"][k] = t["hits"][k] / a.m
            del t["hits"]
        atomic_write_jsonl(Path(a.out_dir) / f.name, kept)
        print(f"[DONE] {f.name} trajs={len(kept)} dropped={dropped} "
              f"rollouts={len(rollouts)} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
```

### `src/label_judge.py`

```python
"""Weak baseline step labels from a small local LLM judge (RQ3).

judge[k-1] = P("Yes") / (P("Yes") + P("No")) for 'is the last step correct?' given the prefix.
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np

from common import (atomic_write_jsonl, is_mine, make_llm, read_jsonl, shard_files)

TEMPLATE = (
    "Problem:\n{q}\n\nSolution so far:\n{prefix}\n\n"
    "Is the LAST step of the solution so far correct (including its arithmetic) and consistent "
    "with the problem and the earlier steps? Answer with exactly one word: Yes or No."
)


def p_yes(out) -> float:
    lps = out.outputs[0].logprobs[0]
    py = pn = 0.0
    for _, lp in lps.items():
        t = (lp.decoded_token or "").strip().lower()
        if t == "yes":
            py += math.exp(lp.logprob)
        elif t == "no":
            pn += math.exp(lp.logprob)
    return py / (py + pn) if (py + pn) > 0 else 0.5


def main():
    from vllm import SamplingParams

    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True, help="the mc/ directory")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--judge_model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--worker_id", type=int, default=0)
    ap.add_argument("--num_workers", type=int, default=1)
    a = ap.parse_args()

    files = [f for f in shard_files(a.in_dir) if is_mine(f, a.worker_id, a.num_workers)]
    todo = [f for f in files if not (Path(a.out_dir) / f.name).exists()]
    print(f"[worker {a.worker_id}] {len(todo)}/{len(files)} shards to judge", flush=True)
    if not todo:
        return
    llm = make_llm(a.judge_model, seed=11 + a.worker_id)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)

    all_j, all_mc = [], []
    for f in todo:
        t0 = time.time()
        recs = read_jsonl(f)
        prompts, index = [], []
        for ri, r in enumerate(recs):
            for k in range(1, len(r["steps"]) + 1):
                msg = [{"role": "user", "content": TEMPLATE.format(
                    q=r["question"], prefix="\n".join(r["steps"][:k]))}]
                prompts.append(tok.apply_chat_template(msg, tokenize=False,
                                                       add_generation_prompt=True))
                index.append((ri, k))
        outs = llm.generate(prompts, sp, use_tqdm=False)
        for r in recs:
            r["judge"] = [0.5] * len(r["steps"])
        for (ri, k), out in zip(index, outs):
            recs[ri]["judge"][k - 1] = p_yes(out)
        for r in recs:
            all_j += r["judge"]
            all_mc += r["mc"]
        atomic_write_jsonl(Path(a.out_dir) / f.name, recs)
        print(f"[DONE] {f.name} prompts={len(prompts)} {time.time() - t0:.0f}s", flush=True)
    if len(all_j) > 2:
        print("Pearson(judge, mc) =", float(np.corrcoef(all_j, all_mc)[0, 1]))


if __name__ == "__main__":
    main()
```

### `src/train_rm.py`

```python
"""Train an outcome RM or a process RM (LoRA on a small LM with a scalar head).

Both are trained as pointwise regressors with BCE and soft targets:
  outcome : text = prompt + full solution            -> y = is_correct
  process : text = prompt + first k steps (all k)    -> y = mc[k-1] (or judge[k-1])
fp32 base weights + fp16 autocast + GradScaler (T4-safe, no bf16).
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_cosine_schedule_with_warmup)

from common import build_prompt, prefix_text, read_jsonl, shard_files


def build_examples(data_dir, mode, label_key, tok, max_trajs):
    ex, n = [], 0
    for f in shard_files(data_dir):
        for r in read_jsonl(f):
            if max_trajs and n >= max_trajs:
                return ex
            n += 1
            steps, prompt = r["steps"], build_prompt(tok, r["question"])
            if mode == "outcome":
                ex.append({"pid": r["problem_id"], "y": float(r["is_correct"]),
                           "text": prompt + prefix_text(steps, len(steps))})
            else:
                labels = r[label_key]
                for k in range(1, len(steps) + 1):
                    ex.append({"pid": r["problem_id"], "y": float(labels[k - 1]),
                               "text": prompt + prefix_text(steps, k)})
    return ex


def make_collate(tok, max_len):
    def collate(batch):
        enc = tok([b["text"] for b in batch], padding=True, truncation=True,
                  max_length=max_len, return_tensors="pt")
        enc["labels"] = torch.tensor([b["y"] for b in batch])
        return enc
    return collate


@torch.no_grad()
def evaluate(model, dl):
    from sklearn.metrics import roc_auc_score
    model.eval()
    losses, ys, ps = [], [], []
    for batch in dl:
        batch = {k: v.cuda() for k, v in batch.items()}
        y = batch.pop("labels")
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(**batch).logits.squeeze(-1)
        losses.append(F.binary_cross_entropy_with_logits(logits.float(), y.float()).item())
        ys += y.tolist()
        ps += logits.float().tolist()
    model.train()
    try:
        auc = roc_auc_score([int(v > 0.5) for v in ys], ps)
    except ValueError:
        auc = float("nan")
    return sum(losses) / max(len(losses), 1), auc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["outcome", "process"])
    ap.add_argument("--label_key", default="mc", choices=["mc", "judge"])
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--max_trajs", type=int, default=0, help="0 = all; use to equalize budgets")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed)
    torch.manual_seed(a.seed)

    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "right"
    tok.truncation_side = "left"   # keep the most recent steps if we must cut
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    ex = build_examples(a.data_dir, a.mode, a.label_key, tok, a.max_trajs)
    val = [e for e in ex if e["pid"] % 20 == 0]       # hold out 5% of problems
    train = [e for e in ex if e["pid"] % 20 != 0]
    print(f"examples: train={len(train)} val={len(val)}", flush=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        a.model, num_labels=1, torch_dtype=torch.float32)
    model.config.pad_token_id = tok.pad_token_id
    lcfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="SEQ_CLS",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lcfg).cuda()
    model.print_trainable_parameters()

    coll = make_collate(tok, a.max_len)
    dl = DataLoader(train, batch_size=a.bs, shuffle=True, collate_fn=coll)
    vdl = DataLoader(val, batch_size=8, shuffle=False, collate_fn=coll)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    total = max(1, a.epochs * len(dl) // a.accum)
    sched = get_cosine_schedule_with_warmup(opt, int(0.05 * total), total)
    scaler = torch.cuda.amp.GradScaler()

    log = []
    model.train()
    t0 = time.time()
    for ep in range(a.epochs):
        run = 0.0
        for i, batch in enumerate(dl):
            batch = {k: v.cuda() for k, v in batch.items()}
            y = batch.pop("labels")
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(**batch).logits.squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(logits.float(), y.float()) / a.accum
            scaler.scale(loss).backward()
            run += loss.item()
            if (i + 1) % a.accum == 0 or i + 1 == len(dl):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            if (i + 1) % (a.accum * 50) == 0:
                print(f"ep{ep} it{i + 1}/{len(dl)} loss={run / 50:.4f} "
                      f"{(time.time() - t0) / 60:.1f}min", flush=True)
                run = 0.0
        vl, auc = evaluate(model, vdl)
        print(f"== epoch {ep}: val_loss={vl:.4f} val_auc={auc:.4f}", flush=True)
        log.append({"epoch": ep, "val_loss": vl, "val_auc": auc})
        out = Path(a.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(out)               # saves LoRA adapter + score head
        tok.save_pretrained(out)
        (out / "train_log.json").write_text(json.dumps(
            {"args": vars(a), "n_train": len(train), "n_val": len(val), "log": log}, indent=2))


if __name__ == "__main__":
    main()
```

### `src/score_pool.py`

```python
"""Score every trajectory in a frozen eval pool with a trained RM.

outcome RM -> one 'score' per trajectory; process RM -> 'step_scores' (score after each step).
"""
import argparse
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import (atomic_write_jsonl, build_prompt, prefix_text, read_jsonl, shard_files,
                    split_steps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rm_dir", required=True)
    ap.add_argument("--mode", required=True, choices=["outcome", "process"])
    ap.add_argument("--data_dir", required=True, help="eval traj/ directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=1024)
    a = ap.parse_args()
    if Path(a.out).exists():
        print("exists, skipping", a.out)
        return

    tok = AutoTokenizer.from_pretrained(a.rm_dir)
    tok.padding_side, tok.truncation_side = "right", "left"
    base = AutoModelForSequenceClassification.from_pretrained(
        a.model, num_labels=1, torch_dtype=torch.float32)
    base.config.pad_token_id = tok.pad_token_id
    model = PeftModel.from_pretrained(base, a.rm_dir).cuda().eval()

    trajs = [r for f in shard_files(a.data_dir) for r in read_jsonl(f)]
    items = []   # (traj_index, step_k, text)
    for ti, r in enumerate(trajs):
        steps = split_steps(r["response"])
        prompt = build_prompt(tok, r["question"])
        r["_n_steps"] = max(len(steps), 1)
        if a.mode == "outcome":
            items.append((ti, r["_n_steps"], prompt + prefix_text(steps, len(steps))))
        else:
            for k in range(1, r["_n_steps"] + 1):
                items.append((ti, k, prompt + prefix_text(steps, k)))
    print(f"{len(trajs)} trajectories, {len(items)} sequences to score", flush=True)

    order = sorted(range(len(items)), key=lambda j: len(items[j][2]))   # length-sort for speed
    scores = [0.0] * len(items)
    t0 = time.time()
    with torch.no_grad():
        for b in range(0, len(order), a.batch_size):
            idx = order[b:b + a.batch_size]
            enc = tok([items[j][2] for j in idx], padding=True, truncation=True,
                      max_length=a.max_len, return_tensors="pt").to("cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(**enc).logits.squeeze(-1)
            for j, p in zip(idx, torch.sigmoid(logits.float()).tolist()):
                scores[j] = p
            if (b // a.batch_size) % 200 == 0:
                print(f"{b}/{len(order)} {(time.time() - t0) / 60:.1f}min", flush=True)

    per_traj = {}
    for (ti, k, _), s in zip(items, scores):
        per_traj.setdefault(ti, {})[k] = s
    out = []
    for ti, r in enumerate(trajs):
        rec = {k: r[k] for k in ("problem_id", "sample_idx", "gold_answer",
                                 "pred_answer", "is_correct")}
        sc = per_traj[ti]
        if a.mode == "outcome":
            rec["score"] = sc[r["_n_steps"]]
        else:
            rec["step_scores"] = [sc[k] for k in range(1, r["_n_steps"] + 1)]
        out.append(rec)
    atomic_write_jsonl(a.out, out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
```

### `src/analyze_bon.py`

```python
"""Best-of-n / overoptimization analysis (CPU only).

Gold reward = answer correctness. Proxy = RM score (process RMs aggregated by min/prod/last/mean).
For each n, bootstrap B random size-n subsets of each problem's pool, pick the argmax-proxy
trajectory, and record gold accuracy and mean proxy of the pick.
KL of best-of-n from the base policy (analytic): log n - (n-1)/n.
"""
import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import answers_match, read_jsonl

AGG = {"min": np.min, "prod": np.prod, "last": lambda a: a[-1], "mean": np.mean}


def norm(p):
    try:
        return str(round(float(p), 4))
    except (ValueError, TypeError):
        return str(p)


def load(name, path):
    recs = sorted(read_jsonl(path), key=lambda r: (r["problem_id"], r["sample_idx"]))
    out = {}
    if "score" in recs[0]:
        out[name] = np.array([r["score"] for r in recs])
    else:
        for agg, fn in AGG.items():
            out[f"{name}_{agg}"] = np.array([fn(np.array(r["step_scores"])) for r in recs])
    return recs, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", nargs="+", required=True, help="name=path/to/scores.jsonl ...")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)

    proxies, recs0, keys0 = {}, None, None
    for spec in a.scores:
        name, path = spec.split("=", 1)
        recs, out = load(name, path)
        keys = [(r["problem_id"], r["sample_idx"]) for r in recs]
        if recs0 is None:
            recs0, keys0 = recs, keys
        assert keys == keys0, f"{name}: trajectory set differs from the first score file"
        proxies.update(out)

    groups = defaultdict(list)
    for i, r in enumerate(recs0):
        groups[r["problem_id"]].append(i)
    pids = sorted(groups)
    correct = np.array([r["is_correct"] for r in recs0], dtype=float)
    preds = [norm(r["pred_answer"]) for r in recs0]
    golds = [r["gold_answer"] for r in recs0]
    nmax = min(len(v) for v in groups.values())
    ns = [n for n in (1, 2, 4, 8, 16, 32, 64, 128) if n <= nmax]
    print(f"{len(pids)} problems, pool size {nmax}, ns={ns}, methods={list(proxies)}")

    rows = []

    def subsets(N, n):
        return np.argsort(rng.random((a.boot, N)), axis=1)[:, :n]

    for n in ns:
        kl = math.log(n) - (n - 1) / n
        per = {m: ([], []) for m in proxies}
        orc, maj = [], []
        for pid in pids:
            ix = np.array(groups[pid])
            c = correct[ix]
            perm = subsets(len(ix), n)
            orc.append(c[perm].max(1).mean())
            hits = []
            for row in perm:                                  # majority vote baseline
                cnt = Counter(preds[ix[j]] for j in row if preds[ix[j]] != "")
                top = cnt.most_common(1)[0][0] if cnt else ""
                hits.append(float(answers_match(top, golds[ix[0]])))
            maj.append(np.mean(hits))
            for m, s_all in proxies.items():
                s = s_all[ix]
                best = perm[np.arange(a.boot), s[perm].argmax(1)]
                per[m][0].append(c[best].mean())
                per[m][1].append(s[best].mean())
        for m, (g, p) in per.items():
            rows.append(dict(method=m, n=n, kl=kl, gold_acc=np.mean(g),
                             gold_se=np.std(g) / math.sqrt(len(g)), proxy=np.mean(p)))
        rows.append(dict(method="oracle_pass@n", n=n, kl=kl, gold_acc=np.mean(orc),
                         gold_se=np.std(orc) / math.sqrt(len(orc)), proxy=np.nan))
        rows.append(dict(method="majority@n", n=n, kl=kl, gold_acc=np.mean(maj),
                         gold_se=np.std(maj) / math.sqrt(len(maj)), proxy=np.nan))

    df = pd.DataFrame(rows)
    df.to_csv(Path(a.out_dir) / "bon_results.csv", index=False)
    print(df.pivot(index="n", columns="method", values="gold_acc").round(3).to_string())

    # Figure 1: gold accuracy vs n
    fig, ax = plt.subplots(figsize=(8, 5))
    for m, g in df.groupby("method"):
        ls = "--" if m in ("oracle_pass@n", "majority@n") else "-"
        ax.errorbar(g["n"], g["gold_acc"], yerr=g["gold_se"], label=m, ls=ls, marker="o", ms=3)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("n (candidates)")
    ax.set_ylabel("gold accuracy (ground truth)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(Path(a.out_dir) / "fig_acc_vs_n.png", dpi=150)

    # Figure 2: overoptimization: gold and proxy vs KL
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    for m in proxies:
        g = df[df.method == m]
        axs[0].plot(g["kl"], g["gold_acc"], marker="o", ms=3, label=m)
        axs[1].plot(g["kl"], g["proxy"], marker="o", ms=3, label=m)
    axs[0].set_title("Gold accuracy vs KL (best-of-n)")
    axs[1].set_title("Proxy RM score of selected vs KL")
    for x in axs:
        x.set_xlabel("KL(best-of-n || base) = log n - (n-1)/n")
        x.grid(alpha=0.3)
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(Path(a.out_dir) / "fig_overopt_vs_kl.png", dpi=150)
    print("wrote results to", a.out_dir)


if __name__ == "__main__":
    main()
```

### `src/stats.py`

```python
"""Quick sanity stats for a directory of shards (traj/, mc/ or judge/)."""
import sys

import numpy as np

from common import read_jsonl, shard_files

recs = [r for f in shard_files(sys.argv[1]) for r in read_jsonl(f)]
print("records:", len(recs))
if "response" in recs[0]:
    print("accuracy:", np.mean([r["is_correct"] for r in recs]).round(3))
    print("frac using tool:", np.mean([r["n_tool_calls"] > 0 for r in recs]).round(3))
    print("avg tool calls:", np.mean([r["n_tool_calls"] for r in recs]).round(2))
    print("tool error rate:", (sum(r["tool_errors"] for r in recs) /
                               max(1, sum(r["n_tool_calls"] for r in recs))))
    print("\nSAMPLE RESPONSE:\n", recs[0]["response"])
if "mc" in recs[0]:
    nonfinal = [v for r in recs for v in r["mc"][:-1]]
    print("avg steps:", np.mean([len(r["steps"]) for r in recs]).round(2))
    print("non-final mc mean:", np.mean(nonfinal).round(3) if nonfinal else "n/a")
    print("non-final mc histogram (0,.25,.5,.75,1):",
          np.histogram(nonfinal, bins=[-.01, .125, .375, .625, .875, 1.01])[0].tolist()
          if nonfinal else "n/a")
    print("correct trajs with some step mc<0.5:",
          np.mean([any(v < 0.5 for v in r["mc"]) for r in recs if r["is_correct"]]).round(3))
if "judge" in recs[0]:
    print("judge mean:", np.mean([v for r in recs for v in r["judge"]]).round(3))
```

### `tests/test_common.py`

```python
"""CPU-only tests (no GPU, no vllm needed). Run: python tests/test_common.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import (answers_match, atomic_write_jsonl, extract_gsm8k_gold,  # noqa: E402
                    extract_pred_answer, prefix_text, read_jsonl, safe_calc, split_steps)

assert safe_calc("(12 + 8) * 3 / 4") == "15"
assert safe_calc("2^3") == "8"
assert safe_calc("1/3") == "0.333333"
assert safe_calc("$1,200 * 2") == "2400"
assert safe_calc("__import__('os')").startswith("ERROR")
assert safe_calc("9**9**9").startswith("ERROR")
assert safe_calc("1/0").startswith("ERROR")
assert safe_calc("").startswith("ERROR")

assert extract_gsm8k_gold("blah\n#### 1,234") == "1234"
assert extract_pred_answer("so\n#### 42") == "42"
assert extract_pred_answer("the answer is $7.50") == "7.50"
assert extract_pred_answer("we get 3 then 9") == "9"
assert answers_match("42", "42.0") and not answers_match("41", "42") and not answers_match("", "1")

resp = "Step one <calc>2+2</calc><result>4</result>\n\nStep two\n#### 4\n"
steps = split_steps(resp)
assert steps == ["Step one <calc>2+2</calc><result>4</result>", "Step two", "#### 4"]
assert prefix_text(steps, 2) == "Step one <calc>2+2</calc><result>4</result>\nStep two\n"

p = Path("/tmp/_t/shard_0000.jsonl")
atomic_write_jsonl(p, [{"a": 1}, {"a": 2}])
assert read_jsonl(p) == [{"a": 1}, {"a": 2}] and not p.with_suffix(".jsonl.tmp").exists()
print("ALL TESTS PASSED")
```

### `scripts/run_stage.sh`

```bash
#!/usr/bin/env bash
# Usage: ROOT=/kaggle/working/data bash scripts/run_stage.sh <stage>
# Stages: smoke gen_train label_mc label_judge train gen_eval score analyze all
# Every stage is resumable: re-running skips finished shards/models/score files.
set -euo pipefail
cd "$(dirname "$0")/.."

ROOT="${ROOT:-/kaggle/working/data}"
RESULTS="${RESULTS:-$ROOT/../results}"
POLICY="${POLICY:-Qwen/Qwen2.5-0.5B-Instruct}"
JUDGE="${JUDGE:-Qwen/Qwen2.5-1.5B-Instruct}"
TRAIN_N="${TRAIN_N:-1000}"      # train problems (n_samples=4 each)
EVAL_N="${EVAL_N:-300}"         # test problems
EVAL_SAMPLES="${EVAL_SAMPLES:-64}"
MC_M="${MC_M:-4}"
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

NGPU=$(python -c "import torch; print(max(torch.cuda.device_count(),1))")
echo "GPUs: $NGPU | ROOT=$ROOT"

# par <script> <args...> : one worker per GPU, shards partitioned by shard_id % NGPU
par() {
  local pids=()
  for ((i = 0; i < NGPU; i++)); do
    CUDA_VISIBLE_DEVICES=$i python "$@" --worker_id "$i" --num_workers "$NGPU" &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
}

train_one() {  # gpu mode label_key data_dir out_dir
  CUDA_VISIBLE_DEVICES=$1 python src/train_rm.py --mode "$2" --label_key "$3" \
    --data_dir "$4" --out_dir "$5" --model "$POLICY"
}
score_one() {  # gpu mode rm_dir out
  CUDA_VISIBLE_DEVICES=$1 python src/score_pool.py --mode "$2" --rm_dir "$3" \
    --data_dir "$ROOT/eval/traj" --out "$4" --model "$POLICY"
}

stage_smoke() {
  par src/generate_trajectories.py --model "$POLICY" --split train --start 0 \
    --num_problems 50 --n_samples 4 --shard_size 25 --out_dir "$ROOT/smoke/traj"
  par src/label_mc.py --model "$POLICY" --in_dir "$ROOT/smoke/traj" \
    --out_dir "$ROOT/smoke/mc" --m "$MC_M"
  echo "---- traj stats ----"; python src/stats.py "$ROOT/smoke/traj"
  echo "---- mc stats ----";   python src/stats.py "$ROOT/smoke/mc"
}
stage_gen_train() {
  par src/generate_trajectories.py --model "$POLICY" --split train --start 0 \
    --num_problems "$TRAIN_N" --n_samples 4 --shard_size 25 --out_dir "$ROOT/train/traj"
}
stage_label_mc() {
  par src/label_mc.py --model "$POLICY" --in_dir "$ROOT/train/traj" \
    --out_dir "$ROOT/train/mc" --m "$MC_M"
}
stage_label_judge() {
  par src/label_judge.py --judge_model "$JUDGE" --in_dir "$ROOT/train/mc" \
    --out_dir "$ROOT/train/judge"
}
stage_train() {
  if [ "$NGPU" -ge 2 ]; then
    train_one 0 outcome mc "$ROOT/train/mc" "$ROOT/rm/outcome" &
    train_one 1 process mc "$ROOT/train/mc" "$ROOT/rm/process_mc" &
    wait
  else
    train_one 0 outcome mc "$ROOT/train/mc" "$ROOT/rm/outcome"
    train_one 0 process mc "$ROOT/train/mc" "$ROOT/rm/process_mc"
  fi
  train_one 0 process judge "$ROOT/train/judge" "$ROOT/rm/process_judge"
}
stage_gen_eval() {
  par src/generate_trajectories.py --model "$POLICY" --split test --start 0 \
    --num_problems "$EVAL_N" --n_samples "$EVAL_SAMPLES" --shard_size 10 \
    --out_dir "$ROOT/eval/traj"
}
stage_score() {
  mkdir -p "$ROOT/eval/scores"
  if [ "$NGPU" -ge 2 ]; then
    score_one 0 outcome "$ROOT/rm/outcome" "$ROOT/eval/scores/outcome.jsonl" &
    score_one 1 process "$ROOT/rm/process_mc" "$ROOT/eval/scores/process_mc.jsonl" &
    wait
  else
    score_one 0 outcome "$ROOT/rm/outcome" "$ROOT/eval/scores/outcome.jsonl"
    score_one 0 process "$ROOT/rm/process_mc" "$ROOT/eval/scores/process_mc.jsonl"
  fi
  score_one 0 process "$ROOT/rm/process_judge" "$ROOT/eval/scores/process_judge.jsonl"
}
stage_analyze() {
  mkdir -p "$RESULTS"
  python src/analyze_bon.py --out_dir "$RESULTS" --scores \
    outcome="$ROOT/eval/scores/outcome.jsonl" \
    pmc="$ROOT/eval/scores/process_mc.jsonl" \
    pjudge="$ROOT/eval/scores/process_judge.jsonl"
  cp "$ROOT"/rm/*/train_log.json "$RESULTS"/ 2>/dev/null || true
  for d in outcome process_mc process_judge; do
    cp "$ROOT/rm/$d/train_log.json" "$RESULTS/train_log_$d.json" 2>/dev/null || true
  done
}

case "${1:-}" in
  smoke) stage_smoke ;;
  gen_train) stage_gen_train ;;
  label_mc) stage_label_mc ;;
  label_judge) stage_label_judge ;;
  train) stage_train ;;
  gen_eval) stage_gen_eval ;;
  score) stage_score ;;
  analyze) stage_analyze ;;
  all) stage_gen_train; stage_label_mc; stage_label_judge; stage_train
       stage_gen_eval; stage_score; stage_analyze ;;
  *) echo "usage: $0 {smoke|gen_train|label_mc|label_judge|train|gen_eval|score|analyze|all}"; exit 1 ;;
esac
```

---

## Phase 2 — CPU verification (agent runs this locally)

```bash
cd prm-orm-small-agents
python tests/test_common.py            # must print: ALL TESTS PASSED
python -m py_compile src/*.py          # syntax check of every script
bash -n scripts/run_stage.sh           # syntax check of the shell script
chmod +x scripts/run_stage.sh
```

If any test fails, fix `src/common.py` and re-run until all pass. Do not proceed otherwise.

## Phase 3 — Push to GitHub (human)

```bash
git init && git add . && git commit -m "initial pipeline"
# create an empty repo on github.com first (public is simplest for Kaggle), then:
git remote add origin https://github.com/<YOUR_USER>/prm-orm-small-agents.git
git branch -M main && git push -u origin main
```

---

## Phase 4 — Run on Kaggle (human, all GPU work)

### One-time Kaggle setup

1. Create a Kaggle account and **verify your phone** (required to enable Internet and GPUs).
2. New Notebook. In the right sidebar: **Accelerator = GPU T4 x2**, **Internet = On**.
3. Sessions last up to ~9-12 hours and you get roughly 30 GPU hours per week. Check your quota under your profile.

### Cell 1 — install (run once per session)

```bash
!git clone https://github.com/<YOUR_USER>/prm-orm-small-agents.git
%cd prm-orm-small-agents
!pip install -q vllm==0.6.6.post1
!pip install -q -r requirements.txt
```

Do **not** `import torch` in a notebook cell. The scripts run as subprocesses, so no kernel restart is needed. If the `vllm` pin fails to install, try `!pip install -q vllm` and re-run the smoke test.

### Cell 2 — smoke test (always run this first, about 10-20 min)

```bash
!ROOT=/kaggle/working/data bash scripts/run_stage.sh smoke
```

**Check the printed stats before going further:**

| Check | Healthy | If not |
|---|---|---|
| accuracy | roughly 0.2-0.45 for 0.5B | near 0: fix answer parsing/prompt in `common.py` |
| frac using tool | > 0.5 | near 0: the 0.5B model ignores the format; strengthen the few-shot example in `SYSTEM_PROMPT` (the thesis is about tool-using agents) |
| avg steps | 3-7 | very high: raise `--max_steps` or tighten the prompt |
| non-final mc histogram | spread across 0..1 | all 0 or all 1: model too weak/strong; labels carry no signal |

Note the wall-clock times printed per shard and multiply to estimate the full run.

### Cell 3 — full pipeline

Run stages one at a time (recommended: easier to resume and to track quota):

```bash
!ROOT=/kaggle/working/data bash scripts/run_stage.sh gen_train
!ROOT=/kaggle/working/data bash scripts/run_stage.sh label_mc
!ROOT=/kaggle/working/data bash scripts/run_stage.sh label_judge
!ROOT=/kaggle/working/data bash scripts/run_stage.sh train
!ROOT=/kaggle/working/data bash scripts/run_stage.sh gen_eval
!ROOT=/kaggle/working/data bash scripts/run_stage.sh score
!ROOT=/kaggle/working/data bash scripts/run_stage.sh analyze
```

Or everything: `!ROOT=/kaggle/working/data bash scripts/run_stage.sh all`

**Rough GPU-time guesses (unmeasured; replace with your smoke-test numbers):** gen_train 15-30 min, label_mc 30-60 min, label_judge 15-30 min, train 1.5-3 h total, gen_eval 1-2 h, score 1-2 h. Roughly 5-9 session-hours; two GPUs in parallel reduce wall-clock, not necessarily quota.

### Surviving session cutoffs (important)

Every stage skips finished shards, so just re-run the same command. But `/kaggle/working` is only preserved if the notebook is saved:

- **Best for long stages:** click **Save Version → Save & Run All (Commit)**. It runs in the background and keeps `/kaggle/working` as the version's output. Put one or two stages per commit.
- **Continuing in a new session/commit:** add the previous version's output as input data (Add Input → Notebook Output), then restore it before running the next stage:

```bash
!mkdir -p /kaggle/working && cp -r /kaggle/input/<PREVIOUS_NOTEBOOK_NAME>/data /kaggle/working/data
```

- Delete `rm/*/` checkpoints only after `score` is done. They are small (LoRA adapters).

### Colab fallback (single T4)

```python
from google.colab import drive
drive.mount('/content/drive')
```
```bash
!git clone https://github.com/<YOUR_USER>/prm-orm-small-agents.git
%cd prm-orm-small-agents
!pip install -q vllm==0.6.6.post1
!pip install -q -r requirements.txt
!ROOT=/content/drive/MyDrive/prm_orm/data RESULTS=/content/drive/MyDrive/prm_orm/results bash scripts/run_stage.sh smoke
```

Colab disconnects randomly, but because `ROOT` is on Drive and every stage is resumable, just re-run the same command.

---

## Phase 5 — Collect results (human)

`$RESULTS` (default `/kaggle/working/results`) will contain:

- `bon_results.csv`: gold accuracy, proxy score, KL for every method and n
- `fig_acc_vs_n.png`: gold accuracy vs n for outcome RM, process RMs (min/prod/last/mean aggregation, MC vs judge labels), majority@n, and the oracle
- `fig_overopt_vs_kl.png`: gold accuracy and proxy score vs KL (the overoptimization curves)
- `train_log_*.json`: validation loss and AUC of each RM

Download from the notebook's Output tab, or `!zip -r results.zip results`.

**How the results map to the research questions**

- **RQ1** (process vs outcome): compare `pmc_*` vs `outcome` in `fig_acc_vs_n.png`. Both RMs were trained on the same trajectories (use `--max_trajs` in `train_rm.py` to equalize further).
- **RQ2** (overoptimization): in `fig_overopt_vs_kl.png`, look for the proxy score rising while gold accuracy plateaus or falls at large n.
- **RQ3** (cheap labels): compare `pmc_*` vs `pjudge_*`, and the printed `Pearson(judge, mc)` from `label_judge`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| CUDA OOM in vLLM | Lower `gpu_memory_utilization` to 0.80 in `make_llm`, or `max_model_len` to 1536 |
| CUDA OOM in `train_rm.py` | `--bs 2 --accum 16`, or `--max_len 768` |
| vLLM install conflicts with Kaggle's torch | `pip install vllm` (latest) in a fresh session; re-run smoke |
| `bfloat16 not supported` | Something overrode `dtype="float16"`; check `make_llm` |
| Model never emits `<calc>` | Strengthen the few-shot example; or accept and report low tool-use rate as a finding |
| `KeyError: judge` in training | Run `label_judge` before `train` (the `process_judge` RM needs it) |
| Out of weekly GPU quota | Reduce `TRAIN_N=500`, `EVAL_N=150`, `EVAL_SAMPLES=32` via env vars |

## Known limitations (state these in the thesis)

- 0.5B policy and GSM8K only; results may not transfer to larger models or harder agent environments.
- Monte Carlo labels use only m=4 rollouts, so they are noisy; the final step's label equals outcome correctness by construction.
- The answer extractor falls back to "last number in text", which is lenient and can mislabel some trajectories.
- Best-of-n is the only optimizer here. Offline DPO/step-DPO and online RL are **not** implemented. Add DPO as a follow-up if quota allows.
- Gold reward is exact-answer correctness, so "reward hacking" here shows up as RM overconfidence on wrong answers, not as exploits of a human-preference proxy.
