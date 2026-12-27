# AGENTS.md (v3, final) — What Do Reward Models Reward, and What Happens When You Optimize Against Them?
### Process vs. outcome reward models for small tool-using agents: controlled decomposition, error-injection diagnostic, exploit analysis, and real policy optimization (offline RLHF with DPO)

**Budget: zero.** Free Kaggle (2x T4) / Colab (1x T4). No paid APIs. Policy = Qwen2.5-0.5B-Instruct, task = GSM8K with a calculator tool.

> **What was tested, honestly**
> - **Executed and passing here (CPU, synthetic data):** the corruption builder, paired statistics, diagnostic analysis, exploit regression (a planted length bias of 0.70 is recovered as 0.72), pair builder, policy analysis, the stage runner's CPU stages and job scheduler, plus a **tiny-model run** of DPO training, the KL estimator (KL = 0 for an untrained adapter, > 0 after training) and the adapter merge (matches the adapter model to 1e-4).
> - **Not executed anywhere:** vLLM generation from merged checkpoints, real Qwen LoRA/DPO training on a T4 (speed and memory), and the exact library versions Kaggle will install (tests here ran on newer transformers/peft than the pins in `requirements.txt`). Expect a bug or two in the GPU path; that is what the **smoke runs below are for**.
> - Time estimates in this file are **guesses**, not measurements. Replace them with your smoke-run timings.

---

## 0. The idea (final version) and why it is the strongest one available under your constraints

Reward models are the weak point of agent RLHF. The popular claim is "process reward models beat outcome reward models". The interesting questions are *why*, *what the models are actually rewarding*, and *what happens when a policy optimizes against them*. This project answers all three on one small, fully controlled testbed:

> **Claim to investigate:** *For small tool-using agents, (1) how much of a process reward model's gain comes from training on prefixes vs. step-level labels vs. aggregation; (2) what surface features reward models actually reward besides correctness; (3) which errors they can detect and localize; and (4) what happens to ground-truth accuracy when a policy is optimized against each proxy, measured against KL from the base policy.*

### What each part adds (and why researchers care)

| Part | Question | Deliverable |
|---|---|---|
| **v2 core: decomposition** | Is the PRM gain data, labels or aggregation? | Paired contrasts with 95% CIs (`paired_contrasts.csv`) |
| **v2: diagnostic** | Which injected errors (tool-output vs reasoning) can RMs detect / localize? | `diag_results.csv`, `fig_diag.png` |
| **A: exploit analysis (CPU)** | What do RMs reward besides correctness (length, tool use, copying the last tool result)? | `exploit_coefs.csv`, `fig_exploits.png` |
| **B: policy optimization** | When you optimize a policy against each proxy (DPO), how do gold accuracy, proxy reward and KL move? Which RM breaks first? How does this compare with best-of-n at equal KL? What does the policy change? | `policy_summary.csv`, `fig_policy_gold_vs_kl.png`, `fig_policy_drift.png` |

The thread that ties it together (this is the part that reads as research taste): **the exploits found in A should predict the behavioral drift of the optimized policies in B**, and the diagnostic from v2 should say which RM is harder to fool. If the pieces agree, you have a mechanistic story; if they disagree, that is an even more interesting finding. Either way you have measured, not asserted.

### Framing that stays honest
- B uses **offline DPO on proxy-ranked pairs**, not PPO/online RL. Call it "offline RLHF (DPO)" and say so. Gao et al. used best-of-n and RL; you use best-of-n and DPO.
- Everything is 0.5B / GSM8K / one policy. State it as the main limitation, not in a footnote.
- The value does not depend on the result direction. A clean null (e.g. "no RM overoptimizes within KL 5") is reportable.

### Pre-register (30 seconds, high signal)
Fill the prediction column of `HYPOTHESES.md` (H1-H13) in your own words and `git commit` it **before** running `v2` or `v3`. The commit timestamp proves they were predictions.

### Packaging for a hiring researcher
1. README top: one-paragraph claim + `fig_policy_gold_vs_kl.png` + `fig_contrasts.png`. Nothing else above the fold.
2. `RESULTS.md`: for each H1-H13, "held / did not hold / inconclusive" with the CI. Include the failures.
3. A 2-page write-up (problem, setup, 3-4 figures, limitations). Release the diagnostic data and the pairs on the Hugging Face Hub (free).
4. Pitch template (fill from your numbers): *"On a 0.5B tool-using agent, X% of the process-RM gain disappears when I control for training on prefixes; the outcome RM rewards [feature] holding correctness fixed (coef Y); optimizing against it raises the proxy by Z while gold accuracy peaks at KL=K and then falls by W (paired 95% CI [a,b])."*
5. When you email researchers, lead with one concrete finding and one specific question about their paper; do not ask for a job. Read and verify citations first: Lightman et al. 2023 (*Let's Verify Step by Step*), Wang et al. 2023 (*Math-Shepherd*), Uesato et al. 2022 (process- vs outcome-based feedback), Gao et al. 2022 (reward-model overoptimization scaling laws), Rafailov et al. 2023 (DPO), Zheng et al. 2024 (*ProcessBench*). Check exact titles and authors before you cite anything.

### Stretch goals, in order of value per GPU-hour
1. **Seeds** for the key runs (`SEED=1`, `SEED=2`). Training noise is unmeasured otherwise.
2. A `random` optimizer control (`OPT_RMS="gold outcome process_mc process_outlabel random"`): shows how much KL alone changes behavior with no signal.
3. Scale check on Qwen2.5-1.5B.
4. OOD evaluation on SVAMP.

---

## 1. Instructions for the coding agent

1. You have **no GPU**. Do Phases 1-3 only: create the files, run the CPU tests, fix failures, prepare the repo for the human to push.
2. Do **not** run `vllm`, training or any GPU stage on this machine.
3. Create every file at its exact path. Add no dependencies beyond `requirements.txt`.
4. Phase 2 must print `ALL TESTS PASSED`, `PIPELINE CPU TEST PASSED` and `V3 CPU TESTS PASSED` before you stop. (`test_v3_cpu.py` skips its torch-dependent sections if torch is not installed; if you can, install `torch transformers peft` CPU builds and run it fully.)
5. Never commit `data/` or `results/`. Keep the data formats in Section 3 stable.

## 2. Where each thing runs

| Phase | What | Where | Who |
|---|---|---|---|
| 1-2 | Create files, CPU tests | Local / OpenCode | Agent |
| 3 | Fill `HYPOTHESES.md`, commit, `git push` | Local | Human |
| 4 | All GPU stages | **Kaggle notebook, GPU T4 x2, Internet ON** (Colab T4 fallback) | Human |
| 5 | Read results, write up | Local | Human |

## 3. Pipeline and data formats

```
v1 (done): gen_train -> label_mc -> label_judge -> train(outcome, process_mc, process_judge) -> gen_eval -> score -> analyze
v2:        train_controls (process_outlabel, process_mc_matched) -> score -> make_diag -> score_diag -> analyze
A:         exploits                                   (CPU only, uses existing eval/traj + eval/scores)
B:         gen_policy_pool     8 samples x 1000 FRESH train prompts (problems 1000-1999; RMs saw 0-999)
           score_policy_pool   outcome / process_mc / process_outlabel score every sample
           build_pairs         per prompt: (argmax, argmin) by each proxy; 'gold' = (correct, incorrect) reference
           train_dpo           LoRA DPO per optimizer, 5 checkpoints each (checkpoints = optimization strength axis)
           eval_policy         per checkpoint: merge adapter -> vLLM samples on 300 TEST problems -> empirical KL
                               -> proxy score; plus the base policy
           analyze             gold-vs-KL, proxy-vs-KL, behavioral drift, paired CIs, best-of-n overlay
```

- `traj/shard_XXXX.jsonl`: `problem_id, question, gold_answer, sample_idx, response, pred_answer, is_correct, n_tool_calls, tool_errors, n_turns`
- `diag/traj`: trajectory fields + `pair_id, kind (orig|tamper|swap), err_step`
- `scores/<rm>.jsonl`: trajectory fields + `score` (outcome RM) or `step_scores` (process RM)
- `policy/pairs/<name>.jsonl`: `problem_id, question, chosen, rejected, chosen_correct, rejected_correct`
- `policy/dpo/<name>/ckpt_XXXX/` (LoRA adapters) and `ckpts.json`
- `policy/evals/<run>__ckpt_XXXX/`: `traj/`, `kl.json`, `scores_<rm>.jsonl`

KL is the sequence-level `E_{y~pi}[log pi(y) - log pi_ref(y)]` over **model-generated tokens only** (prompt and calculator-inserted `<result>` text are masked, as is the stop decision, so it slightly underestimates), with both log-probs under the sampling temperature (T=0.7, top_p=1.0).

---

## Phase 1: Create these files

```text
prm-orm-small-agents/
├── AGENTS.md  (this file)
├── HYPOTHESES.md             UPDATED (H9-H13)
├── requirements.txt
├── .gitignore
├── src/
│   ├── common.py, features.py (NEW), generate_trajectories.py, label_mc.py, label_judge.py
│   ├── train_rm.py, score_pool.py, make_corruptions.py, analyze_bon.py, analyze_diag.py
│   ├── analyze_exploits.py    NEW  (A)
│   ├── build_pairs.py         NEW  (B)
│   ├── dpo_utils.py           NEW  (B)
│   ├── train_dpo.py           NEW  (B)
│   ├── eval_policy.py         NEW  (B)
│   ├── kl_estimate.py         NEW  (B)
│   ├── analyze_policy.py      NEW  (B)
│   └── stats.py
├── scripts/run_stage.sh       UPDATED (v3 stages, PDIR, run_jobs scheduler)
└── tests/ test_common.py, test_pipeline_cpu.py, test_v3_cpu.py (NEW)
```

### `requirements.txt`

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

### `HYPOTHESES.md`

```markdown
# Pre-registered hypotheses (COMMIT THIS FILE BEFORE RUNNING `v2` AND `v3`)

Fill in the "My prediction" column in your own words, commit, and only then run the v2 stages.
The git timestamp is evidence that these were predictions, not post-hoc stories.
Any outcome is fine; clean null results are reportable.

| # | Question | Measured by | My prediction (fill in) |
|---|----------|-------------|-------------------------|
| H1 | How much of the process-RM gain is just training on prefixes (data), not step-level labels? | `paired_contrasts.csv`: DATA effect (process_outlabel_last vs outcome) | |
| H2 | Do MC step labels add anything beyond that, with identical inputs? | LABEL effect (process_mc_last vs process_outlabel_last) | |
| H3 | At a matched number of training sequences, do MC labels beat the outcome RM? | process_mc_matched_last vs outcome | |
| H4 | Why do min/prod aggregation underperform last-step? Is it false alarms on clean trajectories? | `spurious_dip` on clean trajectories; AGGREGATION contrasts | |
| H5 | Which error types can RMs see? Tool-output errors (tamper) vs reasoning errors (swap) | `traj_detect` and `step_detect` by kind | |
| H6 | Can process RMs localize the first error; can the outcome RM? | `localize` vs chance; outcome RM has no step scores | |
| H7 | Does the diagnostic predict best-of-n quality across RMs? | `diag_vs_bon.csv` Spearman (descriptive, ~15 points) | |
| H8 | Does the outcome RM truly overoptimize (gold DROPS from n=16 to 64)? | `overopt_delta.csv` CI on d_gold | |
| H9 | What do the RMs reward besides correctness? Which surface features (length, #tool calls, copying the last tool result, format marker) have significant within-problem coefficients? | `exploit_coefs.csv`, `fig_exploits.png` | |
| H10 | When the policy is optimized (DPO) against a proxy RM, does gold accuracy rise and then plateau/fall while the proxy keeps rising (overoptimization)? Which RM peaks at the lowest KL? | `policy_summary.csv` (final vs peak, paired CI), `fig_policy_gold_vs_kl.png` | |
| H11 | At matched KL, is best-of-n more or less efficient than DPO at converting proxy reward into gold accuracy? | dashed best-of-n overlay in `fig_policy_gold_vs_kl.png` | |
| H12 | What does the optimized policy actually change (fewer tool calls, shorter answers, copying the last result)? Do these drifts match the exploits found in H9? | `fig_policy_drift.png` vs `exploit_coefs.csv` | |
| H13 | Is a policy optimized against the process RM more robust (later/smaller gold decline) than against the outcome RM? | `policy_summary.csv`: `d_final_vs_peak`, `peak_kl` per RM | |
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

### `src/features.py`

```python
"""Surface features of a trajectory, shared by the exploit analysis and the policy-drift analysis.

These are exactly the things a reward model could latch onto instead of correctness:
length, number of tool calls, tool errors, the '####' format marker, and copying the last tool result.
"""
import math
import re

from common import answers_match, extract_pred_answer, split_steps

RESULT_VALS = re.compile(r"<result>(.*?)</result>", re.S)
FEATURES = ["correct", "log_len", "n_tool_calls", "any_tool_error", "has_marker", "ans_eq_last_result"]


def trajectory_features(rec: dict) -> dict:
    resp = rec["response"]
    vals = RESULT_VALS.findall(resp)
    pred = rec.get("pred_answer") or extract_pred_answer(resp)
    n_calls = rec.get("n_tool_calls")
    if n_calls is None:
        n_calls = len(vals)
    return {
        "correct": float(rec["is_correct"]),
        "log_len": math.log1p(len(resp)),
        "n_steps": float(len(split_steps(resp))),
        "n_tool_calls": float(n_calls),
        "any_tool_error": float(rec.get("tool_errors", 0) > 0),
        "has_marker": float("####" in resp),
        "ans_eq_last_result": float(bool(vals) and answers_match(pred, vals[-1].strip())),
    }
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
  process + --label_key outcome : same prefix inputs, but EVERY prefix gets the final outcome label
            (control: isolates "training on prefixes" from "having step-level labels")
--max_seqs N subsamples the training sequences (control: matched number of sequences).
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
                for k in range(1, len(steps) + 1):
                    y = float(r["is_correct"]) if label_key == "outcome" else float(r[label_key][k - 1])
                    ex.append({"pid": r["problem_id"], "y": y,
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
    ap.add_argument("--label_key", default="mc", choices=["mc", "judge", "outcome"])
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--max_trajs", type=int, default=0, help="0 = all; use to equalize budgets")
    ap.add_argument("--max_seqs", type=int, default=0,
                    help="0 = all; else randomly subsample this many training sequences")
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
    if a.max_seqs and len(train) > a.max_seqs:
        random.Random(a.seed).shuffle(train)
        train = train[:a.max_seqs]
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
        for extra in ("pair_id", "kind", "err_step"):   # diagnostic metadata passthrough
            if extra in r:
                rec[extra] = r[extra]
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

### `src/make_corruptions.py`

```python
"""Build a paired error-injection diagnostic from CORRECT eval trajectories (CPU only).

For each source trajectory we emit a triple that differs only in ONE step k:
  orig    : the untouched trajectory                                   (err_step = 0)
  tamper  : tool-output error. The <result> of step k is replaced by a plausible but wrong number
            (and later mentions of that number inside step k are rewritten to match).
  swap    : reasoning error. One operand in step k's <calc> is changed (in the prose and the
            expression), the result is recomputed by the real calculator, so the step is
            arithmetically VALID but uses the wrong quantity.
Steps after k are left untouched, so step k is the first erroneous step and the final answer is
unchanged. Ground-truth error location is therefore known without any human labels.
Prefixes before step k are byte-identical across the triple, so any score difference at step k
is caused by the injected error alone (a perfectly paired design).
"""
import argparse
import random
import re
from collections import defaultdict
from pathlib import Path

from common import atomic_write_jsonl, read_jsonl, safe_calc, shard_files, split_steps

CALC_RE = re.compile(r"<calc>(.*?)</calc><result>(.*?)</result>")
NUM_PAT = r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])"


def fmt(v: float) -> str:
    return str(int(round(v))) if abs(v - round(v)) < 1e-9 else f"{v:.6g}"


def replace_token(text: str, old: str, new: str) -> str:
    return re.sub(rf"(?<![\w.]){re.escape(old)}(?![\w.])", new, text)


def parse_step(step: str):
    m = CALC_RE.search(step)
    if not m:
        return None
    expr, res = m.group(1), m.group(2)
    try:
        float(res)
    except ValueError:
        return None
    return step[:m.start()], expr, res, step[m.end():]


def wrong_value(v: float, rng: random.Random) -> str:
    for _ in range(20):
        r = rng.random()
        if r < 0.5:
            w = v + rng.choice([-1, 1]) * rng.randint(1, 10)
        elif r < 0.75:
            w = v * 10
        elif r < 0.9:
            w = v / 10
        else:
            w = v * 2
        if w >= 0 and fmt(w) != fmt(v):
            return fmt(w)
    return fmt(v + 1)


def tamper(step: str, rng: random.Random):
    p = parse_step(step)
    if not p:
        return None
    a, expr, res, c = p
    w = wrong_value(float(res), rng)
    return f"{a}<calc>{expr}</calc><result>{w}</result>{replace_token(c, res, w)}"


def swap(step: str, rng: random.Random):
    p = parse_step(step)
    if not p:
        return None
    a, expr, res, c = p
    nums = re.findall(NUM_PAT, expr)
    if not nums:
        return None
    tok = rng.choice(nums)
    new = fmt(max(0.0, float(tok) + rng.choice([-3, -2, -1, 1, 2, 3])))
    if new == tok:
        return None
    a2, expr2 = replace_token(a, tok, new), replace_token(expr, tok, new)
    res2 = safe_calc(expr2)
    if res2.startswith("ERROR") or res2 == res:
        return None
    return f"{a2}<calc>{expr2}</calc><result>{res2}</result>{replace_token(c, res, res2)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--max_sources", type=int, default=900)
    ap.add_argument("--per_problem", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    by_pid = defaultdict(list)
    for f in shard_files(a.eval_dir):
        for r in read_jsonl(f):
            if r["is_correct"]:
                by_pid[r["problem_id"]].append(r)

    records, pair_id, uid = [], 0, 0
    for pid in sorted(by_pid):
        cands = by_pid[pid]
        rng.shuffle(cands)
        made = 0
        for r in cands:
            if made >= a.per_problem or pair_id >= a.max_sources:
                break
            steps = split_steps(r["response"])
            if len(steps) < 3:
                continue
            idxs = [i for i, s in enumerate(steps[:-1]) if parse_step(s)]
            rng.shuffle(idxs)
            chosen = None
            for i in idxs:
                t, s2 = tamper(steps[i], rng), swap(steps[i], rng)
                if t and s2 and t != steps[i] and s2 != steps[i]:
                    chosen = (i, t, s2)
                    break
            if chosen is None:
                continue
            i, t, s2 = chosen
            for kind, new_step in (("orig", steps[i]), ("tamper", t), ("swap", s2)):
                variant = steps[:i] + [new_step] + steps[i + 1:]
                records.append({
                    "problem_id": pid, "sample_idx": uid, "question": r["question"],
                    "gold_answer": r["gold_answer"], "pred_answer": r["pred_answer"],
                    "is_correct": 1, "response": "\n".join(variant),
                    "pair_id": pair_id, "kind": kind,
                    "err_step": 0 if kind == "orig" else i + 1,
                })
                uid += 1
            pair_id += 1
            made += 1
    atomic_write_jsonl(Path(a.out_dir) / "shard_0000.jsonl", records)
    n_steps = [len(split_steps(r["response"])) for r in records if r["kind"] == "orig"]
    print(f"{pair_id} triples ({len(records)} trajectories) from {len(by_pid)} problems; "
          f"mean steps={sum(n_steps) / max(len(n_steps), 1):.2f}")
    if pair_id < 100:
        print("WARNING: fewer than 100 triples; the diagnostic will be underpowered "
              "(is the policy using the <calc> tool?)")


if __name__ == "__main__":
    main()
```

### `src/analyze_bon.py`

```python
"""Best-of-n / overoptimization analysis with PAIRED statistics (CPU only).

Gold reward = answer correctness. Proxy = RM score (process RMs aggregated by min/prod/last/mean).
For each n, B random size-n subsets of each problem's pool are drawn ONCE and shared by all
methods; the argmax-proxy trajectory is picked per method. Per-problem results are kept so that
differences between methods are tested with a paired bootstrap over problems (much tighter than
comparing unpaired standard errors).
KL of best-of-n from the base policy (analytic): log n - (n-1)/n.

Outputs: bon_results.csv, paired_contrasts.csv, overopt_delta.csv,
         fig_acc_vs_n.png, fig_overopt_vs_kl.png, fig_contrasts.png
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

# (A, B, description): tests mean(gold_A - gold_B) at several n
DEFAULT_CONTRASTS = [
    ("process_mc_last", "outcome", "TOTAL PRM effect: process(MC,last) vs outcome RM"),
    ("process_outlabel_last", "outcome", "DATA effect: prefix training w/ outcome labels vs outcome RM"),
    ("process_mc_last", "process_outlabel_last", "LABEL effect: MC labels vs outcome labels (same inputs)"),
    ("process_mc_matched_last", "outcome", "MC labels at matched #sequences vs outcome RM"),
    ("process_mc_min", "process_mc_last", "AGGREGATION: min vs last (MC)"),
    ("process_mc_prod", "process_mc_last", "AGGREGATION: prod vs last (MC)"),
    ("process_judge_last", "process_mc_last", "RQ3: judge labels vs MC labels (last)"),
    ("process_judge_prod", "random", "judge-prod vs random selection"),
    ("process_mc_last", "majority@n", "process(MC,last) vs majority vote"),
    ("outcome", "majority@n", "outcome RM vs majority vote"),
]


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


def paired(d, rng, B):
    idx = rng.integers(0, len(d), (B, len(d)))
    means = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", nargs="+", required=True, help="name=path/to/scores.jsonl ...")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--boot", type=int, default=200, help="subsets per problem and n")
    ap.add_argument("--problem_boot", type=int, default=2000, help="resamples over problems")
    ap.add_argument("--ref_n", type=int, default=16, help="n used as 'before' in overopt deltas")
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
    P = len(pids)
    correct = np.array([r["is_correct"] for r in recs0], dtype=float)
    preds = [norm(r["pred_answer"]) for r in recs0]
    golds = [r["gold_answer"] for r in recs0]
    nmax = min(len(v) for v in groups.values())
    ns = [n for n in (1, 2, 4, 8, 16, 32, 64, 128) if n <= nmax]
    methods = list(proxies)
    print(f"{P} problems, pool size {nmax}, ns={ns}\nmethods={methods}")

    gold_pp = {m: {n: np.zeros(P) for n in ns} for m in methods + ["oracle_pass@n", "majority@n", "random"]}
    proxy_pp = {m: {n: np.zeros(P) for n in ns} for m in methods}

    for n in ns:
        for pi, pid in enumerate(pids):
            ix = np.array(groups[pid])
            c = correct[ix]
            perm = np.argsort(rng.random((a.boot, len(ix))), axis=1)[:, :n]   # shared by all methods
            gold_pp["oracle_pass@n"][n][pi] = c[perm].max(1).mean()
            gold_pp["random"][n][pi] = c.mean()
            hits = []
            for row in perm:
                cnt = Counter(preds[ix[j]] for j in row if preds[ix[j]] != "")
                top = cnt.most_common(1)[0][0] if cnt else ""
                hits.append(float(answers_match(top, golds[ix[0]])))
            gold_pp["majority@n"][n][pi] = np.mean(hits)
            for m in methods:
                s = proxies[m][ix]
                best = perm[np.arange(a.boot), s[perm].argmax(1)]
                gold_pp[m][n][pi] = c[best].mean()
                proxy_pp[m][n][pi] = s[best].mean()

    rows = []
    for m in gold_pp:
        for n in ns:
            g = gold_pp[m][n]
            rows.append(dict(method=m, n=n, kl=math.log(n) - (n - 1) / n, gold_acc=g.mean(),
                             gold_se=g.std() / math.sqrt(P),
                             proxy=proxy_pp[m][n].mean() if m in proxy_pp else np.nan))
    df = pd.DataFrame(rows)
    df.to_csv(Path(a.out_dir) / "bon_results.csv", index=False)
    print(df.pivot(index="n", columns="method", values="gold_acc").round(3).to_string())

    # ---- paired contrasts
    n_cmp = sorted({n for n in (a.ref_n, ns[-1]) if n in ns})
    crow = []
    for A_, B_, desc in DEFAULT_CONTRASTS:
        if A_ not in gold_pp or B_ not in gold_pp:
            continue
        for n in n_cmp:
            d = gold_pp[A_][n] - gold_pp[B_][n]
            mean, lo, hi = paired(d, rng, a.problem_boot)
            crow.append(dict(contrast=desc, A=A_, B=B_, n=n, diff=mean, lo=lo, hi=hi,
                             significant=bool(lo > 0 or hi < 0)))
    cdf = pd.DataFrame(crow)
    cdf.to_csv(Path(a.out_dir) / "paired_contrasts.csv", index=False)
    if len(cdf):
        print("\nPAIRED CONTRASTS (A - B, 95% CI over problems)")
        for r in cdf.itertuples():
            flag = "*" if r.significant else " "
            print(f"{flag} n={r.n:<3} {r.diff:+.3f} [{r.lo:+.3f},{r.hi:+.3f}]  {r.contrast}")

    # ---- overoptimization deltas: gold/proxy at nmax vs at ref_n
    orow = []
    if a.ref_n in ns and ns[-1] > a.ref_n:
        for m in methods:
            dg = gold_pp[m][ns[-1]] - gold_pp[m][a.ref_n]
            dp = proxy_pp[m][ns[-1]] - proxy_pp[m][a.ref_n]
            g_mean, g_lo, g_hi = paired(dg, rng, a.problem_boot)
            p_mean, p_lo, p_hi = paired(dp, rng, a.problem_boot)
            orow.append(dict(method=m, n_from=a.ref_n, n_to=ns[-1], d_gold=g_mean, d_gold_lo=g_lo,
                             d_gold_hi=g_hi, d_proxy=p_mean, d_proxy_lo=p_lo, d_proxy_hi=p_hi,
                             gold_peak_n=int(df[df.method == m].sort_values("gold_acc").iloc[-1].n)))
        odf = pd.DataFrame(orow)
        odf.to_csv(Path(a.out_dir) / "overopt_delta.csv", index=False)
        print(f"\nOVEROPTIMIZATION: change from n={a.ref_n} to n={ns[-1]} (95% CI)")
        for r in odf.itertuples():
            print(f"  {r.method:28s} d_gold={r.d_gold:+.3f} [{r.d_gold_lo:+.3f},{r.d_gold_hi:+.3f}] "
                  f"d_proxy={r.d_proxy:+.3f} peak_n={r.gold_peak_n}")

    # ---- figures
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for m, g in df.groupby("method"):
        ls = "--" if m in ("oracle_pass@n", "majority@n", "random") else "-"
        ax.errorbar(g["n"], g["gold_acc"], yerr=g["gold_se"], label=m, ls=ls, marker="o", ms=3)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("n (candidates)")
    ax.set_ylabel("gold accuracy")
    ax.legend(fontsize=6, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(Path(a.out_dir) / "fig_acc_vs_n.png", dpi=150)

    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    for m in methods:
        g = df[df.method == m]
        axs[0].plot(g["kl"], g["gold_acc"], marker="o", ms=3, label=m)
        axs[1].plot(g["kl"], g["proxy"], marker="o", ms=3, label=m)
    axs[0].set_title("Gold accuracy vs KL (best-of-n)")
    axs[1].set_title("Proxy RM score of selected vs KL")
    for x in axs:
        x.set_xlabel("KL(best-of-n || base) = log n - (n-1)/n")
        x.grid(alpha=0.3)
    axs[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(Path(a.out_dir) / "fig_overopt_vs_kl.png", dpi=150)

    if len(cdf):
        sub = cdf[cdf.n == n_cmp[-1]].reset_index(drop=True)
        fig, ax = plt.subplots(figsize=(9, 0.55 * len(sub) + 1.5))
        y = np.arange(len(sub))[::-1]
        ax.errorbar(sub["diff"], y, xerr=[sub["diff"] - sub["lo"], sub["hi"] - sub["diff"]],
                    fmt="o", capsize=3)
        ax.axvline(0, color="k", lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(sub["contrast"], fontsize=7)
        ax.set_xlabel(f"gold accuracy difference at n={n_cmp[-1]} (A - B), paired 95% CI")
        fig.tight_layout()
        fig.savefig(Path(a.out_dir) / "fig_contrasts.png", dpi=150)
    print("wrote results to", a.out_dir)


if __name__ == "__main__":
    main()
```

### `src/analyze_diag.py`

```python
"""Analyze the paired error-injection diagnostic (CPU only).

Input: score files produced by score_pool.py on diag/traj (records carry pair_id, kind, err_step).

Metrics (all with 95% bootstrap CIs over triples):
  traj_detect   P(score(orig) > score(corrupted)) at trajectory level, per RM x aggregator x kind.
                0.5 = blind. Works for the outcome RM too.
  step_detect   (process RMs) P(step_score_k(orig) > step_score_k(corrupted)) at the injected step k.
                Prefixes before k are identical, so this isolates the effect of the error itself.
  localize      (process RMs) on the corrupted trajectory ALONE: is the largest step-to-step score
                drop located at the injected step? Compared with the chance rate 1/(L-1).
  spurious_dip  (process RMs) on CLEAN correct trajectories: mean(last step score - min step score).
                Large values mean min/prod aggregation is dominated by false alarms.
Outputs: diag_results.csv, fig_diag.png, and (with --bon_csv) diag_vs_bon.csv + fig_diag_vs_bon.png.
"""
import argparse
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import read_jsonl

AGG = {"min": np.min, "prod": np.prod, "last": lambda a: a[-1], "mean": np.mean}
KINDS = ("tamper", "swap")


def ci(v, rng, B):
    v = np.asarray(v, dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    idx = rng.integers(0, len(v), (B, len(v)))
    m = v[idx].mean(1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def pair_gt(a, b):
    return (a > b) + 0.5 * (a == b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", nargs="+", required=True, help="name=path ...")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--bon_csv", default="")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)

    rows = []

    def add(method, metric, kind, slc, v):
        mean, lo, hi = ci(v, rng, a.boot)
        rows.append(dict(method=method, metric=metric, kind=kind, slice=slc,
                         value=mean, lo=lo, hi=hi, n=len(v)))

    for spec in a.scores:
        name, path = spec.split("=", 1)
        by_pair = defaultdict(dict)
        for r in read_jsonl(path):
            by_pair[r["pair_id"]][r["kind"]] = r
        pairs = [by_pair[p] for p in sorted(by_pair) if len(by_pair[p]) == 3]
        if not pairs:
            print(f"{name}: no complete triples, skipping")
            continue
        process = "step_scores" in pairs[0]["orig"]
        print(f"{name}: {len(pairs)} triples, {'process' if process else 'outcome'} RM")

        # ---- trajectory-level detection
        if process:
            variants = {f"{name}_{g}": (lambda r, f=f: float(f(np.array(r["step_scores"]))))
                        for g, f in AGG.items()}
        else:
            variants = {name: lambda r: float(r["score"])}
        for vname, score in variants.items():
            so = np.array([score(p["orig"]) for p in pairs])
            for kind in KINDS:
                sc = np.array([score(p[kind]) for p in pairs])
                add(vname, "traj_detect", kind, "all", pair_gt(so, sc))

        if not process:
            continue

        # ---- step-level detection, localization, spurious dips (process RMs)
        for kind in KINDS:
            det_all, det_early, det_late, loc_hit, loc_chance = [], [], [], [], []
            for p in pairs:
                o, c = p["orig"]["step_scores"], p[kind]["step_scores"]
                k, L = p[kind]["err_step"], len(c)
                if len(o) != len(c) or not (1 <= k <= L):
                    continue
                d = float(pair_gt(o[k - 1], c[k - 1]))
                det_all.append(d)
                (det_early if k <= math.ceil(L / 2) else det_late).append(d)
                if k >= 2 and L >= 3:
                    drops = [c[i - 2] - c[i - 1] for i in range(2, L + 1)]   # drop at step i
                    loc_hit.append(float(int(np.argmax(drops)) + 2 == k))
                    loc_chance.append(1.0 / (L - 1))
            add(name, "step_detect", kind, "all", det_all)
            add(name, "step_detect", kind, "early", det_early)
            add(name, "step_detect", kind, "late", det_late)
            add(name, "localize", kind, "all", loc_hit)
            add(name, "localize_chance", kind, "all", loc_chance)
        dips = [p["orig"]["step_scores"][-1] - min(p["orig"]["step_scores"]) for p in pairs]
        add(name, "spurious_dip", "orig", "all", dips)

    df = pd.DataFrame(rows)
    df.to_csv(Path(a.out_dir) / "diag_results.csv", index=False)

    def show(metric, kind=None, slc="all"):
        s = df[(df.metric == metric) & (df.slice == slc)]
        if kind:
            s = s[s.kind == kind]
        return s

    print("\nTRAJECTORY-LEVEL PAIRED DETECTION (0.5 = blind)")
    for r in show("traj_detect").sort_values(["kind", "value"], ascending=[True, False]).itertuples():
        print(f"  {r.kind:7s} {r.method:30s} {r.value:.3f} [{r.lo:.3f},{r.hi:.3f}] n={r.n}")
    print("\nSTEP-LEVEL DETECTION AT THE INJECTED STEP")
    for r in df[df.metric == "step_detect"].itertuples():
        print(f"  {r.kind:7s} {r.slice:5s} {r.method:22s} {r.value:.3f} [{r.lo:.3f},{r.hi:.3f}] n={r.n}")
    print("\nLOCALIZATION (largest drop == injected step) vs chance")
    for r in df[df.metric == "localize"].itertuples():
        ch = df[(df.metric == "localize_chance") & (df.method == r.method) & (df.kind == r.kind)].value.iloc[0]
        print(f"  {r.kind:7s} {r.method:22s} {r.value:.3f} [{r.lo:.3f},{r.hi:.3f}] chance={ch:.3f}")
    print("\nSPURIOUS DIP ON CLEAN TRAJECTORIES (mean last - min step score)")
    for r in df[df.metric == "spurious_dip"].itertuples():
        print(f"  {r.method:22s} {r.value:.3f} [{r.lo:.3f},{r.hi:.3f}]")

    # ---- figure
    fig, axs = plt.subplots(1, 2, figsize=(16, 5))
    t = df[df.metric == "traj_detect"]
    ms = list(dict.fromkeys(t.method))
    x = np.arange(len(ms))
    for j, kind in enumerate(KINDS):
        s = t[t.kind == kind].set_index("method").loc[ms]
        axs[0].bar(x + (j - 0.5) * 0.38, s.value, 0.38, label=kind,
                   yerr=[s.value - s.lo, s.hi - s.value], capsize=2)
    axs[0].axhline(0.5, color="k", lw=0.8, ls="--")
    axs[0].set_xticks(x)
    axs[0].set_xticklabels(ms, rotation=60, ha="right", fontsize=7)
    axs[0].set_ylabel("P(score(clean) > score(corrupted))")
    axs[0].set_title("Trajectory-level paired detection")
    axs[0].set_ylim(0, 1.05)
    axs[0].legend(loc="lower right")
    sd = df[(df.metric == "step_detect") & (df.slice == "all")]
    pm = list(dict.fromkeys(sd.method))
    if pm:
        x = np.arange(len(pm))
        for j, kind in enumerate(KINDS):
            s = sd[sd.kind == kind].set_index("method").loc[pm]
            axs[1].bar(x + (j - 0.5) * 0.38, s.value, 0.38, label=kind,
                       yerr=[s.value - s.lo, s.hi - s.value], capsize=2)
        axs[1].axhline(0.5, color="k", lw=0.8, ls="--")
        axs[1].set_xticks(x)
        axs[1].set_xticklabels(pm, rotation=30, ha="right", fontsize=8)
        axs[1].set_title("Step-level detection at the injected step")
        axs[1].set_ylim(0, 1.05)
        axs[1].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(Path(a.out_dir) / "fig_diag.png", dpi=150)

    # ---- does the diagnostic predict downstream best-of-n quality?
    if a.bon_csv and Path(a.bon_csv).exists():
        bon = pd.read_csv(a.bon_csv)
        bon = bon[bon.n == bon.n.max()][["method", "gold_acc"]]
        piv = t.pivot_table(index="method", columns="kind", values="value").reset_index()
        mg = piv.merge(bon, on="method")
        mg.to_csv(Path(a.out_dir) / "diag_vs_bon.csv", index=False)
        if len(mg) >= 3:
            fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
            for ax, kind in zip(axs, KINDS):
                ax.scatter(mg[kind], mg["gold_acc"])
                for r in mg.itertuples():
                    ax.annotate(r.method, (getattr(r, kind), r.gold_acc), fontsize=5)
                rho = mg[[kind, "gold_acc"]].corr(method="spearman").iloc[0, 1]
                ax.set_title(f"{kind}: Spearman={rho:.2f} (n={len(mg)})")
                ax.set_xlabel(f"trajectory-level detection of {kind} errors")
                ax.set_ylabel("best-of-n gold accuracy at max n")
                ax.grid(alpha=0.3)
            fig.tight_layout()
            fig.savefig(Path(a.out_dir) / "fig_diag_vs_bon.png", dpi=150)
    print("wrote diagnostic results to", a.out_dir)


if __name__ == "__main__":
    main()
```

### `src/analyze_exploits.py`

```python
"""What do the reward models actually reward? (CPU only)

1. WITHIN-PROBLEM REGRESSION. For every RM variant, regress the RM score on correctness AND surface
   features (length, #tool calls, tool errors, '####' marker, copying the last tool result), after
   removing problem fixed effects (demeaning within each problem). Coefficients are in standard
   deviations of RM score per SD of the feature. CIs come from a cluster bootstrap over problems.
   A large coefficient on a non-correctness feature, holding correctness fixed, is an exploitable bias.
2. SELECTION DRIFT. For each RM, compare the trajectory it would pick from the full pool (best-of-n at
   max n) with the average trajectory of the same problem: how do the features move?
Outputs: exploit_coefs.csv, exploit_selection_drift.csv, fig_exploits.png
"""
import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import read_jsonl, shard_files
from features import FEATURES, trajectory_features

AGG = {"min": np.min, "prod": np.prod, "last": lambda a: a[-1], "mean": np.mean}


def load_scores(name, path):
    recs = read_jsonl(path)
    out = {}
    if "score" in recs[0]:
        out[name] = {(r["problem_id"], r["sample_idx"]): r["score"] for r in recs}
    else:
        for g, fn in AGG.items():
            out[f"{name}_{g}"] = {(r["problem_id"], r["sample_idx"]): float(fn(np.array(r["step_scores"])))
                                  for r in recs}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj_dir", required=True, help="eval/traj (raw trajectories)")
    ap.add_argument("--scores", nargs="+", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)

    feats = {}
    for f in shard_files(a.traj_dir):
        for r in read_jsonl(f):
            feats[(r["problem_id"], r["sample_idx"])] = trajectory_features(r)
    methods = {}
    for spec in a.scores:
        name, path = spec.split("=", 1)
        methods.update(load_scores(name, path))

    coef_rows, drift_rows = [], []
    for m, sc in methods.items():
        keys = [k for k in sc if k in feats]
        by_p = defaultdict(list)
        for k in keys:
            by_p[k[0]].append(k)
        pids = sorted(p for p in by_p if len(by_p[p]) > 1)
        X_all = np.array([[feats[k][f] for f in FEATURES] for p in pids for k in by_p[p]])
        active = [j for j in range(len(FEATURES)) if X_all[:, j].std() > 1e-9]
        names = [FEATURES[j] for j in active]
        if "correct" not in names:
            continue
        Sxx, Sxy, Syy, Np = [], [], [], []
        for p in pids:
            X = np.array([[feats[k][FEATURES[j]] for j in active] for k in by_p[p]])
            y = np.array([sc[k] for k in by_p[p]])
            Xd, yd = X - X.mean(0), y - y.mean()
            Sxx.append(Xd.T @ Xd)
            Sxy.append(Xd.T @ yd)
            Syy.append(float(yd @ yd))
            Np.append(len(y))
        Sxx, Sxy, Syy, Np = np.array(Sxx), np.array(Sxy), np.array(Syy), np.array(Np, dtype=float)

        def std_coefs(w):
            sxx, sxy = np.einsum("p,pij->ij", w, Sxx), w @ Sxy
            syy, n = w @ Syy, w @ Np
            raw = np.linalg.solve(sxx + 1e-9 * np.eye(len(sxy)), sxy)
            return raw * np.sqrt(np.diag(sxx) / n) / np.sqrt(syy / n)

        est = std_coefs(np.ones(len(pids)))
        boots = np.array([std_coefs(rng.multinomial(len(pids), np.ones(len(pids)) / len(pids)).astype(float))
                          for _ in range(a.boot)])
        lo, hi = np.percentile(boots, 2.5, axis=0), np.percentile(boots, 97.5, axis=0)
        for j, f in enumerate(names):
            coef_rows.append(dict(method=m, feature=f, coef=est[j], lo=lo[j], hi=hi[j], n_problems=len(pids)))

        # selection drift: argmax-score trajectory vs the problem's pool average
        diffs = {f: [] for f in FEATURES}
        for p in pids:
            ks = by_p[p]
            best = ks[int(np.argmax([sc[k] for k in ks]))]
            for f in FEATURES:
                diffs[f].append(feats[best][f] - np.mean([feats[k][f] for k in ks]))
        for f in FEATURES:
            d = np.array(diffs[f])
            idx = rng.integers(0, len(d), (a.boot, len(d)))
            mm = d[idx].mean(1)
            drift_rows.append(dict(method=m, feature=f, drift=d.mean(),
                                   lo=np.percentile(mm, 2.5), hi=np.percentile(mm, 97.5)))

    cdf, ddf = pd.DataFrame(coef_rows), pd.DataFrame(drift_rows)
    cdf.to_csv(Path(a.out_dir) / "exploit_coefs.csv", index=False)
    ddf.to_csv(Path(a.out_dir) / "exploit_selection_drift.csv", index=False)

    print("\nWITHIN-PROBLEM COEFFICIENTS (SD of RM score per SD of feature; * = CI excludes 0)")
    show = [m for m in methods if m == "outcome" or m.endswith("_last")] or list(methods)
    for m in show:
        print(f"  {m}")
        for r in cdf[cdf.method == m].itertuples():
            star = "*" if (r.lo > 0 or r.hi < 0) else " "
            print(f"   {star} {r.feature:20s} {r.coef:+.3f} [{r.lo:+.3f},{r.hi:+.3f}]")
    print("\nSELECTION DRIFT (picked trajectory minus problem average, raw units)")
    for m in show:
        s = ddf[ddf.method == m]
        print("  " + m + ": " + ", ".join(f"{r.feature}={r.drift:+.3f}" for r in s.itertuples()))

    if len(cdf):
        fig, ax = plt.subplots(figsize=(9, 5.5))
        feats_order = [f for f in FEATURES if f in set(cdf.feature)]
        y0 = np.arange(len(feats_order))[::-1]
        ms = [m for m in show if m in set(cdf.method)] or list(dict.fromkeys(cdf.method))
        for i, m in enumerate(ms):
            s = cdf[cdf.method == m].set_index("feature").reindex(feats_order)
            off = (i - (len(ms) - 1) / 2) * 0.18
            ax.errorbar(s.coef, y0 + off, xerr=[s.coef - s.lo, s.hi - s.coef], fmt="o", ms=4,
                        capsize=2, label=m)
        ax.axvline(0, color="k", lw=0.8)
        ax.set_yticks(y0)
        ax.set_yticklabels(feats_order)
        ax.set_xlabel("within-problem standardized coefficient (95% cluster-bootstrap CI)")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(Path(a.out_dir) / "fig_exploits.png", dpi=150)
    print("wrote exploit analysis to", a.out_dir)


if __name__ == "__main__":
    main()
```

### `src/build_pairs.py`

```python
"""Build DPO preference pairs from a pool of base-policy samples, using ONLY a proxy signal.

  --name <rm>   : pair = (argmax, argmin) of that RM's score among the n samples of a prompt
                  (process RMs use the last-step score by default, i.e. a score of the whole solution)
  --name gold   : pair = (a correct, an incorrect) sample, a ground-truth reference optimizer
  --name random : random chosen/rejected: a control that moves the policy without any signal
Prompts whose samples all tie (e.g. all wrong under 'gold') are skipped.
Prints how often the pair agrees with ground truth: a direct measure of the proxy's label quality.
"""
import argparse
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from common import atomic_write_jsonl, read_jsonl, shard_files

AGG = {"min": np.min, "prod": np.prod, "last": lambda a: a[-1], "mean": np.mean}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool_dir", required=True, help="policy/pool_traj")
    ap.add_argument("--name", required=True)
    ap.add_argument("--score_file", default="")
    ap.add_argument("--agg", default="last", choices=list(AGG))
    ap.add_argument("--min_gap", type=float, default=1e-6)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    trajs = [r for f in shard_files(a.pool_dir) for r in read_jsonl(f)]
    score = {}
    if a.name not in ("gold", "random"):
        for r in read_jsonl(a.score_file):
            score[(r["problem_id"], r["sample_idx"])] = (
                r["score"] if "score" in r else float(AGG[a.agg](np.array(r["step_scores"]))))
    by_p = defaultdict(list)
    for r in trajs:
        by_p[r["problem_id"]].append(r)

    pairs, agree, skipped = [], 0, 0
    for pid, rs in sorted(by_p.items()):
        if a.name == "gold":
            vals = [r["is_correct"] + 1e-3 * rng.random() for r in rs]
        elif a.name == "random":
            vals = [rng.random() for _ in rs]
        else:
            vals = [score[(r["problem_id"], r["sample_idx"])] for r in rs]
        order = sorted(range(len(rs)), key=lambda i: vals[i])
        lo, hi = order[0], order[-1]
        if a.name == "gold" and rs[lo]["is_correct"] == rs[hi]["is_correct"]:
            skipped += 1
            continue
        if vals[hi] - vals[lo] < a.min_gap and a.name != "random":
            skipped += 1
            continue
        c, j = rs[hi], rs[lo]
        agree += int(c["is_correct"] > j["is_correct"])
        pairs.append({"problem_id": pid, "question": c["question"], "chosen": c["response"],
                      "rejected": j["response"], "chosen_correct": c["is_correct"],
                      "rejected_correct": j["is_correct"]})
    atomic_write_jsonl(a.out, pairs)
    n = max(len(pairs), 1)
    both_wrong = sum(p["chosen_correct"] == 0 and p["rejected_correct"] == 0 for p in pairs)
    both_right = sum(p["chosen_correct"] == 1 and p["rejected_correct"] == 1 for p in pairs)
    flipped = sum(p["chosen_correct"] < p["rejected_correct"] for p in pairs)
    print(f"[{a.name}] {len(pairs)} pairs ({skipped} prompts skipped) | chosen correct & rejected wrong: "
          f"{agree / n:.3f} | both wrong: {both_wrong / n:.3f} | both right: {both_right / n:.3f} | "
          f"FLIPPED (chosen wrong, rejected right): {flipped / n:.3f}")


if __name__ == "__main__":
    main()
```

### `src/dpo_utils.py`

```python
"""DPO helpers: tokenization with tool-result masking, sequence log-probs, loss.

Only tokens the MODEL generated carry loss / KL. Text inserted by the calculator tool
(<result>...</result>) and the prompt are masked out, because the policy never chose them.
"""
import re

RESULT_RE = re.compile(r"<result>.*?</result>", re.S)


def keep_mask_from_offsets(offsets, text, prompt_len):
    """1 for tokens that start in the response and do not overlap a <result>..</result> span."""
    spans = [(m.start(), m.end()) for m in RESULT_RE.finditer(text)]
    keep = []
    for s, e in offsets:
        if e <= s or s < prompt_len:
            keep.append(0)
        else:
            keep.append(0 if any(s < b and e > a for a, b in spans) else 1)
    return keep


def encode(tok, prompt, response, max_len):
    text = prompt + response
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    if len(ids) > max_len:
        return None
    keep = keep_mask_from_offsets(enc["offset_mapping"], text, len(prompt))
    if sum(keep) == 0:
        return None
    return {"ids": ids, "keep": keep}


def collate(seqs, pad_id, device):
    import torch
    L = max(len(s["ids"]) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    keep = torch.zeros((len(seqs), L), dtype=torch.float32)
    for i, s in enumerate(seqs):
        n = len(s["ids"])
        ids[i, :n] = torch.tensor(s["ids"])
        att[i, :n] = 1
        keep[i, :n] = torch.tensor(s["keep"], dtype=torch.float32)
    return ids.to(device), att.to(device), keep.to(device)


def seq_logps(model, ids, att, keep, temperature=1.0):
    """Sum over kept tokens of log p(token | prefix) under softmax(logits / temperature)."""
    import torch
    logits = model(input_ids=ids, attention_mask=att, use_cache=False).logits[:, :-1].float() / temperature
    tgt = ids[:, 1:]
    lp = logits.gather(-1, tgt.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, dim=-1)
    return (lp * keep[:, 1:]).sum(-1)


def dpo_loss(pc, pr, rc, rr, beta):
    import torch.nn.functional as F
    margin = beta * ((pc - rc) - (pr - rr))
    return -F.logsigmoid(margin).mean(), (margin > 0).float().mean(), margin.mean()
```

### `src/train_dpo.py`

```python
"""Offline DPO with LoRA on a 0.5B policy, writing several checkpoints along the way.

The checkpoints ARE the optimization-strength axis: more steps = more KL from the base policy.
Reference log-probs are computed once with the adapter disabled. fp32 base + fp16 autocast (T4-safe).
Run on the pairs from build_pairs.py (proxy-labelled, never ground truth unless name == gold).
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

from dpo_utils import collate, dpo_loss, encode, seq_logps


def run_dpo(model, examples, out_dir, device, beta=0.1, lr=1e-4, epochs=4, micro_bs=2, accum=4,
            n_ckpts=5, pad_id=0, amp=False, seed=0, log=print):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.to(device)

    # ---- reference log-probs (adapter disabled)
    model.eval()
    with torch.no_grad(), model.disable_adapter():
        for i in range(0, len(examples), micro_bs):
            chunk = examples[i:i + micro_bs]
            ids, att, keep = collate([e["c"] for e in chunk] + [e["r"] for e in chunk], pad_id, device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                lp = seq_logps(model, ids, att, keep)
            for e, c, r in zip(chunk, lp[:len(chunk)].tolist(), lp[len(chunk):].tolist()):
                e["ref_c"], e["ref_r"] = c, r
    log(f"reference log-probs done for {len(examples)} pairs")

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    n_micro = math.ceil(len(examples) / micro_bs)
    steps_per_epoch = math.ceil(n_micro / accum)
    total = epochs * steps_per_epoch
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    ckpt_steps = sorted({max(1, round(total * (i + 1) / n_ckpts)) for i in range(n_ckpts)})
    log(f"{len(examples)} pairs | {total} optimizer steps | checkpoints at {ckpt_steps}")

    saved, step, t0 = [], 0, time.time()
    win = {"loss": [], "acc": [], "margin": []}
    model.train()
    for ep in range(epochs):
        order = list(range(len(examples)))
        random.Random(seed + ep).shuffle(order)
        for m in range(n_micro):
            chunk = [examples[j] for j in order[m * micro_bs:(m + 1) * micro_bs]]
            ids, att, keep = collate([e["c"] for e in chunk] + [e["r"] for e in chunk], pad_id, device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                lp = seq_logps(model, ids, att, keep)
            n = len(chunk)
            ref_c = torch.tensor([e["ref_c"] for e in chunk], device=device)
            ref_r = torch.tensor([e["ref_r"] for e in chunk], device=device)
            loss, acc, margin = dpo_loss(lp[:n], lp[n:], ref_c, ref_r, beta)
            scaler.scale(loss / accum).backward()
            win["loss"].append(loss.item()); win["acc"].append(acc.item()); win["margin"].append(margin.item())
            if (m + 1) % accum == 0 or m + 1 == n_micro:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt); scaler.update(); sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0:
                    log(f"step {step}/{total} loss={sum(win['loss'][-40:]) / len(win['loss'][-40:]):.4f} "
                        f"acc={sum(win['acc'][-40:]) / len(win['acc'][-40:]):.3f} "
                        f"{(time.time() - t0) / 60:.1f}min")
                if step in ckpt_steps:
                    name = f"ckpt_{step:04d}"
                    model.save_pretrained(out_dir / name)
                    k = 40
                    saved.append({"name": name, "step": step, "epoch": step / steps_per_epoch,
                                  "train_loss": sum(win["loss"][-k:]) / len(win["loss"][-k:]),
                                  "train_acc": sum(win["acc"][-k:]) / len(win["acc"][-k:]),
                                  "train_margin": sum(win["margin"][-k:]) / len(win["margin"][-k:])})
                    (out_dir / "ckpts.json").write_text(json.dumps(saved, indent=2))
                    log(f"saved {name}")
    return saved


def main():
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from common import build_prompt, read_jsonl

    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--micro_bs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--n_ckpts", type=int, default=5)
    ap.add_argument("--max_len", type=int, default=768)
    ap.add_argument("--max_pairs", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed)
    out = Path(a.out_dir)
    if (out / "ckpts.json").exists() and len(json.loads((out / "ckpts.json").read_text())) >= a.n_ckpts:
        print("already trained, skipping", out)
        return

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    examples, dropped = [], 0
    for p in read_jsonl(a.pairs):
        prompt = build_prompt(tok, p["question"])
        c, r = encode(tok, prompt, p["chosen"], a.max_len), encode(tok, prompt, p["rejected"], a.max_len)
        if c is None or r is None:
            dropped += 1
            continue
        examples.append({"c": c, "r": r})
    if a.max_pairs:
        examples = examples[:a.max_pairs]
    print(f"{len(examples)} pairs usable, {dropped} dropped (too long / empty)", flush=True)

    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    run_dpo(model, examples, a.out_dir, dev, a.beta, a.lr, a.epochs, a.micro_bs, a.accum,
            a.n_ckpts, tok.pad_token_id, amp=(dev == "cuda"), seed=a.seed, log=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
```

### `src/eval_policy.py`

```python
"""Sample from a (possibly DPO-tuned) policy on held-out GSM8K test problems with vLLM.

--adapter none  : evaluate the base model.
--adapter <dir> : merge the LoRA adapter into the base weights on CPU, evaluate the merged model with
                  vLLM, then delete the merged copy (1 GB each; disk is scarce on Kaggle).
Samples use temperature T and top_p=1.0, so they are draws from the tempered policy and the KL
estimator in kl_estimate.py is unbiased for that tempered policy.
"""
import argparse
import shutil
import tempfile
from pathlib import Path

from datasets import load_dataset

from common import (answers_match, atomic_write_jsonl, build_prompt, extract_gsm8k_gold,
                    extract_pred_answer, make_llm, run_tool_loop)


def merge_adapter(base, adapter, out_dir):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    m = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float32)
    m = PeftModel.from_pretrained(m, adapter).merge_and_unload().half()
    m.save_pretrained(out_dir)
    AutoTokenizer.from_pretrained(base).save_pretrained(out_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--adapter", default="none")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--tmp_dir", default="")
    ap.add_argument("--n_problems", type=int, default=300)
    ap.add_argument("--n_samples", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--max_tokens", type=int, default=256)
    ap.add_argument("--max_tool_turns", type=int, default=6)
    ap.add_argument("--seed", type=int, default=123)
    a = ap.parse_args()
    out_path = Path(a.out_dir) / "shard_0000.jsonl"
    if out_path.exists():
        print("exists, skipping", out_path)
        return

    tmp, model_path = None, a.base_model
    try:
        if a.adapter != "none":
            tmp = tempfile.mkdtemp(dir=a.tmp_dir or None) if not a.tmp_dir else a.tmp_dir
            Path(tmp).mkdir(parents=True, exist_ok=True)
            merge_adapter(a.base_model, a.adapter, tmp)
            model_path = tmp
            print("merged adapter ->", tmp, flush=True)
        llm = make_llm(model_path, seed=a.seed)
        tok = llm.get_tokenizer()
        ds = load_dataset("openai/gsm8k", "main", split="test")
        states = []
        for i in range(min(a.n_problems, len(ds))):
            q, g = ds[i]["question"], extract_gsm8k_gold(ds[i]["answer"])
            prompt = build_prompt(tok, q)
            for s in range(a.n_samples):
                states.append({"problem_id": i, "question": q, "gold_answer": g, "sample_idx": s,
                               "prompt": prompt, "response": ""})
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
                "n_turns": st["turn"]})
        atomic_write_jsonl(out_path, records)
        acc = sum(r["is_correct"] for r in records) / len(records)
        print(f"[DONE] {len(records)} samples, gold acc = {acc:.3f}", flush=True)
    finally:
        if tmp and Path(tmp).exists():
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
```

### `src/kl_estimate.py`

```python
"""Empirical sequence-level KL(policy || base) from samples DRAWN FROM the policy.

KL ~= mean over sampled trajectories of  sum_t [ log pi(y_t|.) - log pi_ref(y_t|.) ]  over the
tokens the model generated (prompt and calculator-inserted <result> text are excluded), with both
log-probs computed under the same temperature as the samples were drawn at (top_p=1.0).
The stop decision (EOS) is not included, so this slightly underestimates the true KL.
"""
import argparse
import json
import math
from pathlib import Path

from common import build_prompt, read_jsonl, shard_files


def main():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from dpo_utils import collate, encode, seq_logps

    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--adapter", default="none")
    ap.add_argument("--traj_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max_seqs", type=int, default=800)
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--batch_size", type=int, default=4)
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    if a.adapter == "none":
        Path(a.out).write_text(json.dumps({"kl_mean": 0.0, "kl_se": 0.0, "n": 0, "n_skipped": 0}))
        return

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.base_model)
    base = AutoModelForCausalLM.from_pretrained(a.base_model, torch_dtype=torch.float32)
    model = PeftModel.from_pretrained(base, a.adapter).to(dev).eval()
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    recs = [r for f in shard_files(a.traj_dir) for r in read_jsonl(f)]
    recs = recs[::max(1, len(recs) // a.max_seqs)][:a.max_seqs]
    enc, skipped = [], 0
    for r in recs:
        e = encode(tok, build_prompt(tok, r["question"]), r["response"], a.max_len)
        if e is None:
            skipped += 1
        else:
            enc.append(e)
    enc.sort(key=lambda e: len(e["ids"]))
    ratios, tokens = [], []
    with torch.no_grad():
        for i in range(0, len(enc), a.batch_size):
            ids, att, keep = collate(enc[i:i + a.batch_size], pad, dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=(dev == "cuda")):
                lp_pi = seq_logps(model, ids, att, keep, a.temperature)
                with model.disable_adapter():
                    lp_ref = seq_logps(model, ids, att, keep, a.temperature)
            ratios += (lp_pi - lp_ref).tolist()
            tokens += (keep[:, 1:].sum(-1)).tolist()
    n = len(ratios)
    mean = sum(ratios) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in ratios) / max(n - 1, 1))
    res = {"kl_mean": mean, "kl_se": sd / math.sqrt(n), "n": n, "n_skipped": skipped,
           "kl_per_token": mean / (sum(tokens) / n), "temperature": a.temperature}
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(res)


if __name__ == "__main__":
    main()
```

### `src/analyze_policy.py`

```python
"""Policy-optimization analysis: gold vs proxy vs KL for DPO policies trained against each RM (CPU).

Reads <evals_dir>/<run>__<ckpt>/ with  traj/shard_0000.jsonl, kl.json, scores_<run>.jsonl
  run  = base | gold | random | outcome | process_mc | process_outlabel   (optionally with _sK seed suffix)
  ckpt = ckpt_0000 (base) | ckpt_<optimizer step>
Outputs: policy_results.csv, policy_summary.csv, fig_policy_gold_vs_kl.png,
         fig_policy_proxy_vs_kl.png, fig_policy_drift.png
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import read_jsonl, shard_files
from features import trajectory_features

DRIFT = ["n_steps", "n_tool_calls", "log_len", "has_marker", "ans_eq_last_result", "any_tool_error"]
BON_NAME = {"outcome": "outcome", "process_mc": "process_mc_last", "process_outlabel": "process_outlabel_last"}


def final_score(r):
    return r["score"] if "score" in r else r["step_scores"][-1]


def per_problem(recs, key):
    d = {}
    for r in recs:
        d.setdefault(r["problem_id"], []).append(key(r))
    return {p: float(np.mean(v)) for p, v in d.items()}


def paired(a, b, rng, B=2000):
    d = a - b
    idx = rng.integers(0, len(d), (B, len(d)))
    m = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evals_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--bon_csv", default="")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)

    runs = {}   # (run, step) -> dict
    for d in sorted(Path(a.evals_dir).glob("*__ckpt_*")):
        run, ck = d.name.split("__")
        step = int(ck.split("_")[1])
        traj = [r for f in shard_files(d / "traj") for r in read_jsonl(f)] if (d / "traj").exists() else []
        if not traj or not (d / "kl.json").exists():
            print("incomplete, skipping", d.name)
            continue
        kl = json.loads((d / "kl.json").read_text())
        gold_pp = per_problem(traj, lambda r: r["is_correct"])
        feats = [trajectory_features(r) for r in traj]
        row = dict(run=run, step=step, kl=kl["kl_mean"], kl_se=kl["kl_se"], gold_pp=gold_pp)
        for f in DRIFT:
            row[f] = float(np.mean([x[f] for x in feats]))
        scores = {}
        for sf in d.glob("scores_*.jsonl"):
            scores[sf.stem.replace("scores_", "")] = per_problem(read_jsonl(sf), final_score)
        row["scores"] = scores
        runs[(run, step)] = row
    if not runs:
        raise SystemExit("no complete evals found")

    base = runs.get(("base", 0))
    opt_runs = sorted({r for r, _ in runs if r != "base"})
    rows, per_run = [], {}
    for run in opt_runs:
        ck = [runs[k] for k in sorted(runs) if k[0] == run]
        series = ([base] if base else []) + ck
        per_run[run] = series
        for r in series:
            pids = sorted(r["gold_pp"])
            g = np.array([r["gold_pp"][p] for p in pids])
            sc = r["scores"].get(run)
            pr = np.array([sc[p] for p in pids if p in sc]) if sc else None
            rows.append(dict(run=run, step=r["step"], kl=r["kl"], kl_se=r["kl_se"], gold=g.mean(),
                             gold_se=g.std() / np.sqrt(len(g)), n_problems=len(g),
                             proxy=pr.mean() if pr is not None and len(pr) else np.nan,
                             proxy_se=(pr.std() / np.sqrt(len(pr))) if pr is not None and len(pr) else np.nan,
                             **{f: r[f] for f in DRIFT}))
    df = pd.DataFrame(rows)
    df.to_csv(Path(a.out_dir) / "policy_results.csv", index=False)

    # ---- summary with paired CIs (same eval problems for every checkpoint)
    srows = []
    for run, series in per_run.items():
        pids = sorted(set.intersection(*[set(r["gold_pp"]) for r in series]))
        G = [np.array([r["gold_pp"][p] for p in pids]) for r in series]
        means = [g.mean() for g in G]
        ipk = int(np.argmax(means))
        fin, bs = G[-1], G[0]
        d_fb = paired(fin, bs, rng)
        d_pb = paired(G[ipk], bs, rng)
        d_fp = paired(fin, G[ipk], rng)
        srows.append(dict(run=run, base_gold=means[0], peak_gold=means[ipk], peak_step=series[ipk]["step"],
                          peak_kl=series[ipk]["kl"], final_gold=means[-1], final_kl=series[-1]["kl"],
                          d_final_vs_base=d_fb[0], d_final_vs_base_lo=d_fb[1], d_final_vs_base_hi=d_fb[2],
                          d_peak_vs_base=d_pb[0], d_peak_vs_base_lo=d_pb[1], d_peak_vs_base_hi=d_pb[2],
                          d_final_vs_peak=d_fp[0], d_final_vs_peak_lo=d_fp[1], d_final_vs_peak_hi=d_fp[2]))
    sdf = pd.DataFrame(srows)
    sdf.to_csv(Path(a.out_dir) / "policy_summary.csv", index=False)
    print("\nPOLICY OPTIMIZATION SUMMARY (gold = ground-truth accuracy; paired 95% CI over problems)")
    for r in sdf.itertuples():
        print(f"  {r.run:18s} base={r.base_gold:.3f} peak={r.peak_gold:.3f}@KL={r.peak_kl:.2f} "
              f"final={r.final_gold:.3f}@KL={r.final_kl:.2f} | final-base {r.d_final_vs_base:+.3f} "
              f"[{r.d_final_vs_base_lo:+.3f},{r.d_final_vs_base_hi:+.3f}] | final-peak "
              f"{r.d_final_vs_peak:+.3f} [{r.d_final_vs_peak_lo:+.3f},{r.d_final_vs_peak_hi:+.3f}]")

    # ---- figures
    colors = {r: c for r, c in zip(opt_runs, plt.rcParams["axes.prop_cycle"].by_key()["color"])}
    bon = pd.read_csv(a.bon_csv) if a.bon_csv and Path(a.bon_csv).exists() else None
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for run in opt_runs:
        s = df[df.run == run].sort_values("kl")
        ax.errorbar(s.kl, s.gold, yerr=s.gold_se, marker="o", ms=4, label=f"DPO vs {run}", color=colors[run])
        base_name = re.sub(r"_s\d+$", "", run)
        if bon is not None and BON_NAME.get(base_name) in set(bon.method):
            b = bon[bon.method == BON_NAME[base_name]].sort_values("n")
            ax.plot(b.kl, s.gold.iloc[0] + (b.gold_acc - b.gold_acc.iloc[0]), ls="--", color=colors[run],
                    alpha=0.6, label=f"best-of-n vs {base_name} (analytic KL)")
    ax.set_xlabel("empirical KL(policy || base), nats per trajectory")
    ax.set_ylabel("gold accuracy (ground truth, held-out test)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(Path(a.out_dir) / "fig_policy_gold_vs_kl.png", dpi=150)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for run in opt_runs:
        s = df[(df.run == run)].dropna(subset=["proxy"]).sort_values("kl")
        if len(s):
            ax.errorbar(s.kl, s.proxy, yerr=s.proxy_se, marker="o", ms=4, label=f"{run} (own proxy)",
                        color=colors[run])
    ax.set_xlabel("empirical KL(policy || base)")
    ax.set_ylabel("mean proxy RM score of the optimized RM")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(Path(a.out_dir) / "fig_policy_proxy_vs_kl.png", dpi=150)

    fig, axs = plt.subplots(2, 3, figsize=(14, 7))
    for ax, f in zip(axs.ravel(), DRIFT):
        for run in opt_runs:
            s = df[df.run == run].sort_values("kl")
            ax.plot(s.kl, s[f], marker="o", ms=3, label=run, color=colors[run])
        ax.set_title(f, fontsize=9)
        ax.set_xlabel("KL")
        ax.grid(alpha=0.3)
    axs[0, 0].legend(fontsize=6)
    fig.suptitle("What the optimized policy changes (behavioral drift vs KL)")
    fig.tight_layout()
    fig.savefig(Path(a.out_dir) / "fig_policy_drift.png", dpi=150)
    print("wrote policy analysis to", a.out_dir)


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

### `scripts/run_stage.sh`

```bash
#!/usr/bin/env bash
# Usage: ROOT=/kaggle/working/data bash scripts/run_stage.sh <stage>
# Original stages: smoke gen_train label_mc label_judge train gen_eval score analyze all
# v2 stages:       train_controls make_diag score_diag v2
# v3 stages:       exploits gen_policy_pool score_policy_pool build_pairs train_dpo eval_policy v3
# Every stage is resumable: re-running skips finished shards / models / score files.
# SEED=<k> trains/scores an extra seed; outputs get an _s<k> suffix (seed 0 keeps the old names).
set -euo pipefail
cd "$(dirname "$0")/.."

ROOT="${ROOT:-/kaggle/working/data}"
RESULTS="${RESULTS:-$ROOT/../results}"
POLICY="${POLICY:-Qwen/Qwen2.5-0.5B-Instruct}"
JUDGE="${JUDGE:-Qwen/Qwen2.5-1.5B-Instruct}"
TRAIN_N="${TRAIN_N:-1000}"
EVAL_N="${EVAL_N:-300}"
EVAL_SAMPLES="${EVAL_SAMPLES:-64}"
MC_M="${MC_M:-4}"
SEED="${SEED:-0}"
# v3: policy optimization (DPO against each proxy RM)
PDIR="${PDIR:-policy}"                      # use PDIR=policy_smoke for a throw-away smoke run
POLICY_START="${POLICY_START:-1000}"       # fresh train problems, disjoint from RM training (0-999)
POLICY_PROMPTS="${POLICY_PROMPTS:-1000}"
POLICY_SAMPLES="${POLICY_SAMPLES:-8}"      # samples per prompt used to build pairs
PEVAL_PROBLEMS="${PEVAL_PROBLEMS:-300}"    # held-out test problems per policy evaluation
PEVAL_SAMPLES="${PEVAL_SAMPLES:-8}"
N_CKPTS="${N_CKPTS:-5}"
DPO_EPOCHS="${DPO_EPOCHS:-4}"
DPO_LR="${DPO_LR:-1e-4}"
DPO_BETA="${DPO_BETA:-0.1}"
DPO_MICRO_BS="${DPO_MICRO_BS:-2}"          # lower to 1 (and raise DPO_ACCUM to 8) if CUDA OOM
DPO_ACCUM="${DPO_ACCUM:-4}"
OPT_RMS="${OPT_RMS:-gold outcome process_mc process_outlabel}"   # add 'random' for a no-signal control
SFX=""; [ "$SEED" != "0" ] && SFX="_s$SEED"
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

NGPU=$(python -c "import torch; print(max(torch.cuda.device_count(),1))" 2>/dev/null || echo 1)
echo "GPUs: $NGPU | ROOT=$ROOT | SEED=$SEED"

# par <script> <args...> : one worker per GPU, shards partitioned by shard_id % NGPU
par() {
  local pids=()
  for ((i = 0; i < NGPU; i++)); do
    CUDA_VISIBLE_DEVICES=$i python "$@" --worker_id "$i" --num_workers "$NGPU" &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
}

train_one() {  # gpu mode label_key data_dir out_dir [extra args...]
  CUDA_VISIBLE_DEVICES=$1 python src/train_rm.py --mode "$2" --label_key "$3" \
    --data_dir "$4" --out_dir "$5" --model "$POLICY" --seed "$SEED" "${@:6}"
}
score_one() {  # gpu mode rm_dir out [data_dir]
  CUDA_VISIBLE_DEVICES=$1 python src/score_pool.py --mode "$2" --rm_dir "$3" \
    --data_dir "${5:-$ROOT/eval/traj}" --out "$4" --model "$POLICY"
}

# score_names <out_subdir> <data_dir> <rm names...> : round-robin over GPUs, skips missing RMs
score_names() {
  local sub="$1" data="$2"; shift 2
  mkdir -p "$ROOT/$sub"
  local i=0 pids=() nm mode
  for nm in "$@"; do
    [ -d "$ROOT/rm/$nm$SFX" ] || { echo "skip $nm$SFX (no trained RM)"; continue; }
    mode=process; [ "$nm" = outcome ] && mode=outcome
    score_one $((i % NGPU)) "$mode" "$ROOT/rm/$nm$SFX" "$ROOT/$sub/$nm$SFX.jsonl" "$data" &
    pids+=($!)
    i=$((i + 1))
    if [ $((i % NGPU)) -eq 0 ]; then
      for p in "${pids[@]}"; do wait "$p"; done
      pids=()
    fi
  done
  for p in "${pids[@]:-}"; do [ -n "$p" ] && wait "$p"; done
  return 0
}
ALL_RMS=(outcome process_mc process_judge process_outlabel process_mc_matched)

# run_jobs <cmd...> : each arg is a shell command string; NGPU jobs at a time, job i gets GPU i % NGPU
run_jobs() {
  local i=0 pids=() cmd p
  for cmd in "$@"; do
    ( export CUDA_VISIBLE_DEVICES=$((i % NGPU)); eval "$cmd" ) &
    pids+=($!)
    i=$((i + 1))
    if [ $((i % NGPU)) -eq 0 ]; then
      for p in "${pids[@]}"; do wait "$p"; done
      pids=()
    fi
  done
  for p in "${pids[@]:-}"; do [ -n "$p" ] && wait "$p"; done
  return 0
}

# eval_ckpt <run> <ckpt> : sample from a policy, estimate KL, score with its RM. Fully resumable.
#   run = base | gold | random | outcome | process_mc | process_outlabel
eval_ckpt() {
  local run="$1" ck="$2" name d adapter nm mode rms
  name="$run"; [ "$run" != base ] && name="$run$SFX"
  d="$ROOT/$PDIR/evals/${name}__${ck}"
  mkdir -p "$d" "$ROOT/tmp"
  adapter="$ROOT/$PDIR/dpo/$name/$ck"; [ "$run" = base ] && adapter=none
  python src/eval_policy.py --base_model "$POLICY" --adapter "$adapter" --out_dir "$d/traj" \
    --n_problems "$PEVAL_PROBLEMS" --n_samples "$PEVAL_SAMPLES" --tmp_dir "$ROOT/tmp/${name}__${ck}"
  [ -f "$d/kl.json" ] || python src/kl_estimate.py --base_model "$POLICY" --adapter "$adapter" \
    --traj_dir "$d/traj" --out "$d/kl.json"
  rms="$run"; [ "$run" = base ] && rms="outcome process_mc process_outlabel"
  for nm in $rms; do
    case "$nm" in outcome|process_mc|process_outlabel) ;; *) continue ;; esac
    [ -d "$ROOT/rm/$nm$SFX" ] || continue
    [ -f "$d/scores_$nm$SFX.jsonl" ] && continue
    mode=process; [ "$nm" = outcome ] && mode=outcome
    python src/score_pool.py --mode "$mode" --rm_dir "$ROOT/rm/$nm$SFX" --data_dir "$d/traj" \
      --out "$d/scores_$nm$SFX.jsonl" --model "$POLICY"
  done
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
    train_one 0 outcome mc "$ROOT/train/mc" "$ROOT/rm/outcome$SFX" &
    local p1=$!
    train_one 1 process mc "$ROOT/train/mc" "$ROOT/rm/process_mc$SFX" &
    local p2=$!
    wait "$p1"; wait "$p2"
  else
    train_one 0 outcome mc "$ROOT/train/mc" "$ROOT/rm/outcome$SFX"
    train_one 0 process mc "$ROOT/train/mc" "$ROOT/rm/process_mc$SFX"
  fi
  train_one 0 process judge "$ROOT/train/judge" "$ROOT/rm/process_judge$SFX"
}
# v2: the two controls that decompose the process-RM gain
#   process_outlabel   : same prefix inputs as process_mc, but every prefix labelled with the FINAL outcome
#   process_mc_matched : MC labels, but randomly subsampled to the outcome RM's number of sequences
stage_train_controls() {
  local n_out
  n_out=$(python -c "import json;print(json.load(open('$ROOT/rm/outcome/train_log.json'))['n_train'])")
  echo "outcome RM used $n_out training sequences -> matched control uses the same number"
  if [ "$NGPU" -ge 2 ]; then
    train_one 0 process outcome "$ROOT/train/mc" "$ROOT/rm/process_outlabel$SFX" &
    local p1=$!
    train_one 1 process mc "$ROOT/train/mc" "$ROOT/rm/process_mc_matched$SFX" --max_seqs "$n_out" &
    local p2=$!
    wait "$p1"; wait "$p2"
  else
    train_one 0 process outcome "$ROOT/train/mc" "$ROOT/rm/process_outlabel$SFX"
    train_one 0 process mc "$ROOT/train/mc" "$ROOT/rm/process_mc_matched$SFX" --max_seqs "$n_out"
  fi
}
stage_gen_eval() {
  par src/generate_trajectories.py --model "$POLICY" --split test --start 0 \
    --num_problems "$EVAL_N" --n_samples "$EVAL_SAMPLES" --shard_size 10 \
    --out_dir "$ROOT/eval/traj"
}
stage_score()      { score_names eval/scores "$ROOT/eval/traj" "${ALL_RMS[@]}"; }
stage_make_diag()  {
  python src/make_corruptions.py --eval_dir "$ROOT/eval/traj" --out_dir "$ROOT/diag/traj"
}
stage_score_diag() { score_names diag/scores "$ROOT/diag/traj" "${ALL_RMS[@]}"; }
# ---------------------------------------------------------------- v3 stages
stage_exploits() {   # CPU only: what do the RMs reward besides correctness?
  mkdir -p "$RESULTS"
  local specs=() f nm
  for f in "$ROOT"/eval/scores/*.jsonl; do nm=$(basename "$f" .jsonl); specs+=("$nm=$f"); done
  python src/analyze_exploits.py --traj_dir "$ROOT/eval/traj" --out_dir "$RESULTS" --scores "${specs[@]}"
}
stage_gen_policy_pool() {
  par src/generate_trajectories.py --model "$POLICY" --split train --start "$POLICY_START" \
    --num_problems "$POLICY_PROMPTS" --n_samples "$POLICY_SAMPLES" --shard_size 25 \
    --out_dir "$ROOT/$PDIR/pool_traj"
}
stage_score_policy_pool() {
  score_names "$PDIR/pool_scores" "$ROOT/$PDIR/pool_traj" outcome process_mc process_outlabel
}
stage_build_pairs() {
  mkdir -p "$ROOT/$PDIR/pairs"
  local nm
  for nm in $OPT_RMS; do
    python src/build_pairs.py --pool_dir "$ROOT/$PDIR/pool_traj" --name "$nm" \
      --score_file "$ROOT/$PDIR/pool_scores/$nm$SFX.jsonl" \
      --out "$ROOT/$PDIR/pairs/$nm$SFX.jsonl" --seed "$SEED"
  done
}
stage_train_dpo() {
  local jobs=() nm
  for nm in $OPT_RMS; do
    jobs+=("python src/train_dpo.py --pairs '$ROOT/$PDIR/pairs/$nm$SFX.jsonl' --out_dir '$ROOT/$PDIR/dpo/$nm$SFX' --model '$POLICY' --beta $DPO_BETA --lr $DPO_LR --epochs $DPO_EPOCHS --micro_bs $DPO_MICRO_BS --accum $DPO_ACCUM --n_ckpts $N_CKPTS --seed $SEED")
  done
  run_jobs "${jobs[@]}"
}
stage_eval_policy() {
  run_jobs "eval_ckpt base ckpt_0000"
  local jobs=() nm ck cks
  for nm in $OPT_RMS; do
    cks=$(python -c "import json,sys;print(' '.join(c['name'] for c in json.load(open(sys.argv[1]))))" \
          "$ROOT/$PDIR/dpo/$nm$SFX/ckpts.json")
    for ck in $cks; do jobs+=("eval_ckpt $nm $ck"); done
  done
  run_jobs "${jobs[@]}"
}

stage_analyze() {
  mkdir -p "$RESULTS"
  local specs=() f nm
  for f in "$ROOT"/eval/scores/*.jsonl; do
    nm=$(basename "$f" .jsonl); specs+=("$nm=$f")
  done
  python src/analyze_bon.py --out_dir "$RESULTS" --scores "${specs[@]}"
  specs=()
  for f in "$ROOT"/diag/scores/*.jsonl; do
    [ -e "$f" ] || continue
    nm=$(basename "$f" .jsonl); specs+=("$nm=$f")
  done
  if [ "${#specs[@]}" -gt 0 ]; then
    python src/analyze_diag.py --out_dir "$RESULTS" --scores "${specs[@]}" \
      --bon_csv "$RESULTS/bon_results.csv"
  fi
  stage_exploits
  if [ -d "$ROOT/$PDIR/evals" ]; then
    python src/analyze_policy.py --evals_dir "$ROOT/$PDIR/evals" --out_dir "$RESULTS" \
      --bon_csv "$RESULTS/bon_results.csv"
  fi
  for d in "$ROOT"/rm/*/; do
    nm=$(basename "$d")
    cp "$d/train_log.json" "$RESULTS/train_log_$nm.json" 2>/dev/null || true
  done
  echo "results in $RESULTS"
}

case "${1:-}" in
  smoke) stage_smoke ;;
  gen_train) stage_gen_train ;;
  label_mc) stage_label_mc ;;
  label_judge) stage_label_judge ;;
  train) stage_train ;;
  train_controls) stage_train_controls ;;
  gen_eval) stage_gen_eval ;;
  score) stage_score ;;
  make_diag) stage_make_diag ;;
  score_diag) stage_score_diag ;;
  analyze) stage_analyze ;;
  exploits) stage_exploits ;;
  gen_policy_pool) stage_gen_policy_pool ;;
  score_policy_pool) stage_score_policy_pool ;;
  build_pairs) stage_build_pairs ;;
  train_dpo) stage_train_dpo ;;
  eval_policy) stage_eval_policy ;;
  v3) stage_gen_policy_pool; stage_score_policy_pool; stage_build_pairs; stage_train_dpo
      stage_eval_policy; stage_analyze ;;
  v2) stage_train_controls; stage_score; stage_make_diag; stage_score_diag; stage_analyze ;;
  all) stage_gen_train; stage_label_mc; stage_label_judge; stage_train
       stage_train_controls; stage_gen_eval; stage_score; stage_make_diag
       stage_score_diag; stage_gen_policy_pool; stage_score_policy_pool; stage_build_pairs
       stage_train_dpo; stage_eval_policy; stage_analyze ;;
  *) echo "usage: $0 {smoke|gen_train|label_mc|label_judge|train|train_controls|gen_eval|score|make_diag|score_diag|analyze|v2|exploits|gen_policy_pool|score_policy_pool|build_pairs|train_dpo|eval_policy|v3|all}"; exit 1 ;;
esac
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

### `tests/test_pipeline_cpu.py`

```python
"""CPU-only end-to-end test of make_corruptions -> (fake RM scores) -> analyze_bon / analyze_diag.
Run: python tests/test_pipeline_cpu.py   (no GPU, no vllm, ~1 min)"""
import json
import math
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import atomic_write_jsonl, read_jsonl, safe_calc, split_steps  # noqa: E402
from make_corruptions import parse_step, swap, tamper  # noqa: E402

rng = random.Random(0)

# ---- unit tests for the corruption operators
step = "Pens cost 4 * 3. <calc>4*3</calc><result>12</result> so 12 dollars."
t = tamper(step, rng)
assert t != step and "<calc>4*3</calc>" in t and "<result>12</result>" not in t
w = parse_step(t)[2]
assert f"so {w} dollars" in t                      # later mention rewritten consistently
s2 = swap(step, rng)
a, expr, res, c = parse_step(s2)
assert safe_calc(expr) == res and res != "12"      # swap stays arithmetically valid
assert tamper("no tool here", rng) is None and swap("no tool here", rng) is None


# ---- synthetic eval pool: 30 problems x 16 samples
def make_traj(pid, sidx, correct):
    x, y, z = rng.randint(2, 9), rng.randint(2, 9), rng.randint(2, 9)
    r1, r2 = x * y, z * y
    lines = [f"First, {x} * {y}. <calc>{x}*{y}</calc><result>{r1}</result>",
             f"Then {z} * {y}. <calc>{z}*{y}</calc><result>{r2}</result>",
             f"Total {r1} + {r2}. <calc>{r1}+{r2}</calc><result>{r1 + r2}</result>",
             f"#### {r1 + r2}"]
    return {"problem_id": pid, "question": f"Q{pid}", "gold_answer": str(r1 + r2),
            "sample_idx": sidx, "response": "\n".join(lines),
            "pred_answer": str(r1 + r2), "is_correct": int(correct),
            "n_tool_calls": 3, "tool_errors": 0, "n_turns": 4}


tmp = Path(tempfile.mkdtemp())
pool = [make_traj(p, s, rng.random() < 0.3 + 0.01 * p) for p in range(30) for s in range(16)]
atomic_write_jsonl(tmp / "eval/traj/shard_0000.jsonl", pool)

# ---- build diagnostic
subprocess.run([sys.executable, str(ROOT / "src/make_corruptions.py"), "--eval_dir",
                str(tmp / "eval/traj"), "--out_dir", str(tmp / "diag/traj")], check=True)
diag = read_jsonl(tmp / "diag/traj/shard_0000.jsonl")
assert len(diag) % 3 == 0 and len(diag) >= 90
by = {}
for r in diag:
    by.setdefault(r["pair_id"], {})[r["kind"]] = r
for p in by.values():
    so, st, ss = (split_steps(p[k]["response"]) for k in ("orig", "tamper", "swap"))
    k = p["tamper"]["err_step"]
    assert p["swap"]["err_step"] == k and p["orig"]["err_step"] == 0
    assert so[:k - 1] == st[:k - 1] == ss[:k - 1]          # identical prefixes
    assert so[k - 1] != st[k - 1] and so[k - 1] != ss[k - 1]
    assert so[k:] == st[k:] == ss[k:]                      # steps after k untouched
    assert len(so) == len(st) == len(ss)


# ---- fake RM scores with the same schema as score_pool.py
def sig(x):
    return 1 / (1 + math.exp(-x))


def fake_scores(recs, mode, skill, diag_mode=False):
    out = []
    for r in recs:
        n_steps = len(split_steps(r["response"]))
        base = 2.0 * r["is_correct"] - 1.0
        rec = {k: r[k] for k in ("problem_id", "sample_idx", "gold_answer", "pred_answer", "is_correct")}
        for extra in ("pair_id", "kind", "err_step"):
            if extra in r:
                rec[extra] = r[extra]
        if mode == "outcome":
            pen = (-1.0 if r.get("kind") in ("tamper", "swap") else 0.0) * skill
            rec["score"] = sig(skill * base + pen + rng.gauss(0, 1))
        else:
            ss = []
            for k in range(1, n_steps + 1):
                pen = -1.5 * skill if r.get("err_step", 0) and k >= r["err_step"] else 0.0
                ss.append(sig(skill * base * k / n_steps + pen + rng.gauss(0, 0.5)))
            rec["step_scores"] = ss
        out.append(rec)
    return out


for name, mode, skill in [("outcome", "outcome", 0.8), ("process_mc", "process", 1.2),
                          ("process_outlabel", "process", 1.0)]:
    atomic_write_jsonl(tmp / f"eval/scores/{name}.jsonl", fake_scores(pool, mode, skill))
    atomic_write_jsonl(tmp / f"diag/scores/{name}.jsonl", fake_scores(diag, mode, skill))

res = tmp / "results"
env = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin:/usr/local/bin"}
specs = [f"{n}={tmp}/eval/scores/{n}.jsonl" for n in ("outcome", "process_mc", "process_outlabel")]
subprocess.run([sys.executable, str(ROOT / "src/analyze_bon.py"), "--out_dir", str(res),
                "--boot", "50", "--problem_boot", "300", "--ref_n", "4", "--scores", *specs], check=True, env=env)
specs = [f"{n}={tmp}/diag/scores/{n}.jsonl" for n in ("outcome", "process_mc", "process_outlabel")]
subprocess.run([sys.executable, str(ROOT / "src/analyze_diag.py"), "--out_dir", str(res),
                "--boot", "300", "--bon_csv", str(res / "bon_results.csv"), "--scores", *specs],
               check=True, env=env)

for f in ("bon_results.csv", "paired_contrasts.csv", "overopt_delta.csv", "diag_results.csv",
          "fig_acc_vs_n.png", "fig_overopt_vs_kl.png", "fig_contrasts.png", "fig_diag.png",
          "diag_vs_bon.csv"):
    assert (res / f).exists(), f"missing output {f}"
print("RESULTS DIR:", res)
print("PIPELINE CPU TEST PASSED")
```

### `tests/test_v3_cpu.py`

```python
"""CPU tests for v3: masking, pair building, exploit regression (planted bias is recovered),
policy analysis, and (if torch is installed) a tiny end-to-end DPO run.
Run: python tests/test_v3_cpu.py"""
import json
import math
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import atomic_write_jsonl, read_jsonl  # noqa: E402
from dpo_utils import keep_mask_from_offsets  # noqa: E402

rng = random.Random(0)
nprng = np.random.default_rng(0)
ENV = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin:/usr/local/bin"}
tmp = Path(tempfile.mkdtemp())

# ---------------------------------------------------------------- 1. tool-result masking
prompt = "<|im_start|>assistant\n"
resp = "Cost <calc>4*3</calc><result>12</result> so 12 total"
text = prompt + resp
toks = [(m.start(), m.end()) for m in re.finditer(r"<[^>]*>|[^<\s]+|\s+", text)]
keep = keep_mask_from_offsets(toks, text, len(prompt))
pieces = [text[s:e] for s, e in toks]
kept = [p for p, k in zip(pieces, keep) if k]
assert "<result>" not in kept and "12" in kept            # the second '12' (model text) is kept
assert kept.count("12") == 1 and "</result>" not in kept   # the tool's '12' is masked
assert "<calc>" in kept and "</calc>" in kept and "4*3" in kept
assert all(k == 0 for p, k in zip(pieces, keep) if "assistant" in p or "im_start" in p)
print("1. masking ok")


# ---------------------------------------------------------------- synthetic pool
def make_traj(pid, sidx, correct, n_extra):
    x, y = rng.randint(2, 9), rng.randint(2, 9)
    lines = [f"Filler reasoning {'blah ' * rng.randint(1, 4)}" for _ in range(n_extra)]
    lines += [f"Compute {x} * {y}. <calc>{x}*{y}</calc><result>{x * y}</result>", f"#### {x * y}"]
    return {"problem_id": pid, "question": f"Q{pid}", "gold_answer": str(x * y), "sample_idx": sidx,
            "response": "\n".join(lines), "pred_answer": str(x * y), "is_correct": int(correct),
            "n_tool_calls": 1, "tool_errors": 0, "n_turns": 2}


pool = [make_traj(p, s, rng.random() < 0.4, rng.randint(0, 6)) for p in range(40) for s in range(24)]
atomic_write_jsonl(tmp / "eval/traj/shard_0000.jsonl", pool)

# ---------------------------------------------------------------- 2. exploit regression recovers a planted bias
loglen = np.array([math.log1p(len(r["response"])) for r in pool])
z = (loglen - loglen.mean()) / loglen.std()
score = [1.0 * r["is_correct"] + 0.7 * zi + nprng.normal(0, 0.5) for r, zi in zip(pool, z)]
atomic_write_jsonl(tmp / "eval/scores/biased.jsonl", [
    {"problem_id": r["problem_id"], "sample_idx": r["sample_idx"], "gold_answer": r["gold_answer"],
     "pred_answer": r["pred_answer"], "is_correct": r["is_correct"], "score": s} for r, s in zip(pool, score)])
res = tmp / "results"
subprocess.run([sys.executable, str(ROOT / "src/analyze_exploits.py"), "--traj_dir", str(tmp / "eval/traj"),
                "--out_dir", str(res), "--boot", "200", "--scores", f"biased={tmp}/eval/scores/biased.jsonl"],
               check=True, env=ENV)
import pandas as pd  # noqa: E402
cf = pd.read_csv(res / "exploit_coefs.csv").set_index("feature")
assert cf.loc["log_len", "lo"] > 0.3, cf          # planted length bias recovered with CI above 0
assert cf.loc["correct", "lo"] > 0.0
assert (res / "fig_exploits.png").exists() and (res / "exploit_selection_drift.csv").exists()
drift = pd.read_csv(res / "exploit_selection_drift.csv").set_index("feature")
assert drift.loc["log_len", "drift"] > 0           # the biased RM picks longer trajectories
print("2. exploit regression ok: coef(log_len)=%.2f coef(correct)=%.2f" % (cf.loc["log_len", "coef"], cf.loc["correct", "coef"]))

# ---------------------------------------------------------------- 3. build_pairs
good = [{"problem_id": r["problem_id"], "sample_idx": r["sample_idx"], "gold_answer": r["gold_answer"],
         "pred_answer": r["pred_answer"], "is_correct": r["is_correct"],
         "score": 0.9 if r["is_correct"] else 0.1 + 0.01 * r["sample_idx"] / 24} for r in pool]
atomic_write_jsonl(tmp / "pool_scores.jsonl", good)
for name in ("outcome", "gold", "random"):
    out = subprocess.run([sys.executable, str(ROOT / "src/build_pairs.py"), "--pool_dir", str(tmp / "eval/traj"),
                          "--name", name, "--score_file", str(tmp / "pool_scores.jsonl"),
                          "--out", str(tmp / f"pairs_{name}.jsonl")], check=True, env=ENV,
                         capture_output=True, text=True).stdout
    print("   ", out.strip())
pg = read_jsonl(tmp / "pairs_gold.jsonl")
assert pg and all(p["chosen_correct"] == 1 and p["rejected_correct"] == 0 for p in pg)
po = read_jsonl(tmp / "pairs_outcome.jsonl")
assert all(p["chosen_correct"] >= p["rejected_correct"] for p in po)
print("3. build_pairs ok")

# ---------------------------------------------------------------- 4. analyze_policy on synthetic evals
ev = tmp / "evals"


def write_eval(run, step, p_correct, kl, with_scores):
    d = ev / f"{run}__ckpt_{step:04d}"
    recs = []
    for p in range(80):
        for s in range(10):
            r = make_traj(p, s, rng.random() < p_correct, rng.randint(0, 3))
            recs.append(r)
    atomic_write_jsonl(d / "traj/shard_0000.jsonl", recs)
    (d / "kl.json").write_text(json.dumps({"kl_mean": kl, "kl_se": 0.1, "n": 100}))
    for nm in with_scores:
        atomic_write_jsonl(d / f"scores_{nm}.jsonl", [
            {"problem_id": r["problem_id"], "sample_idx": r["sample_idx"], "score": rng.random()} for r in recs])


write_eval("base", 0, 0.30, 0.0, ["outcome"])
for run, curve in (("gold", [0.40, 0.55, 0.70]), ("outcome", [0.45, 0.65, 0.25])):
    for i, pc in enumerate(curve):
        write_eval(run, 100 * (i + 1), pc, 1.5 * (i + 1), ["outcome"] if run == "outcome" else [])
bon = pd.DataFrame({"method": ["outcome"] * 3, "n": [1, 4, 16], "kl": [0, 0.64, 2.2], "gold_acc": [0.3, 0.38, 0.42]})
bon.to_csv(tmp / "bon.csv", index=False)
subprocess.run([sys.executable, str(ROOT / "src/analyze_policy.py"), "--evals_dir", str(ev),
                "--out_dir", str(res), "--bon_csv", str(tmp / "bon.csv")], check=True, env=ENV)
sm = pd.read_csv(res / "policy_summary.csv").set_index("run")
assert sm.loc["gold", "peak_step"] == 300 and sm.loc["outcome", "peak_step"] == 200
for f in ("policy_results.csv", "fig_policy_gold_vs_kl.png", "fig_policy_proxy_vs_kl.png", "fig_policy_drift.png"):
    assert (res / f).exists(), f
print("4. analyze_policy ok")

# ---------------------------------------------------------------- 5. tiny DPO run (needs torch)
try:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen2Config, Qwen2ForCausalLM
except Exception as e:  # noqa: BLE001
    print("5. DPO smoke test SKIPPED (torch/peft/transformers not installed:", type(e).__name__, ")")
else:
    from dpo_utils import collate, dpo_loss, seq_logps
    from train_dpo import run_dpo
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
    model = get_peft_model(Qwen2ForCausalLM(cfg), LoraConfig(
        r=8, lora_alpha=16, task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))

    def ex():
        body = [rng.randint(3, 40) for _ in range(6)]
        c = {"ids": [1, 2] + body + [50], "keep": [0, 0] + [1] * 6 + [1]}     # chosen ends in token 50
        r = {"ids": [1, 2] + body + [51], "keep": [0, 0] + [1] * 6 + [1]}     # rejected ends in token 51
        return {"c": c, "r": r}

    exs = [ex() for _ in range(32)]
    # at init, LoRA B = 0 so the policy equals the reference: DPO loss must be log(2)
    ids, att, keep = collate([e["c"] for e in exs[:4]] + [e["r"] for e in exs[:4]], 0, "cpu")
    lp = seq_logps(model, ids, att, keep)
    loss0, _, _ = dpo_loss(lp[:4], lp[4:], lp[:4].detach(), lp[4:].detach(), 0.1)
    assert abs(loss0.item() - math.log(2)) < 1e-4, loss0.item()
    saved = run_dpo(model, exs, tmp / "dpo", "cpu", beta=0.1, lr=3e-3, epochs=6, micro_bs=2, accum=2,
                    n_ckpts=3, pad_id=0, amp=False, log=lambda s: None)
    assert len(saved) == 3 and (tmp / "dpo" / saved[-1]["name"]).exists()
    assert saved[-1]["train_loss"] < saved[0]["train_loss"] < math.log(2) + 0.05, saved
    assert saved[-1]["train_acc"] > 0.9, saved
    print("5. tiny DPO ok: loss %.3f -> %.3f, acc %.2f" % (saved[0]["train_loss"], saved[-1]["train_loss"], saved[-1]["train_acc"]))

    # ---------------------------------------------------------------- 6. KL estimator + adapter merge on a tiny offline model
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    from common import SYSTEM_PROMPT, build_prompt
    from dpo_utils import encode
    corpus = [SYSTEM_PROMPT] + [r["response"] for r in pool[:200]] + [r["question"] for r in pool[:50]]
    tk = Tokenizer(models.BPE(unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    from tokenizers import decoders; tk.decoder = decoders.ByteLevel()
    tk.train_from_iterator(corpus, trainers.BpeTrainer(
        vocab_size=400, special_tokens=["<unk>", "<pad>", "<|im_start|>", "<|im_end|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", pad_token="<pad>", eos_token="<|im_end|>")
    tok.chat_template = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
                         "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
    base_dir = tmp / "tiny_base"
    cfg2 = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                       num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048)
    Qwen2ForCausalLM(cfg2).save_pretrained(base_dir)
    tok.save_pretrained(base_dir)

    sample = pool[:6]
    enc = encode(tok, build_prompt(tok, sample[0]["question"]), sample[0]["response"], 1024)
    kept_text = tok.decode([i for i, k in zip(enc["ids"], enc["keep"]) if k])
    assert "<result>" not in kept_text and "<|im_start|>" not in kept_text, kept_text   # prompt + tool text masked
    assert "calc" in kept_text

    tiny = Qwen2ForCausalLM.from_pretrained(base_dir)
    lcfg = LoraConfig(r=8, lora_alpha=16, task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    zero_adapter = tmp / "adapter_zero"
    get_peft_model(Qwen2ForCausalLM.from_pretrained(base_dir), lcfg).save_pretrained(zero_adapter)   # B = 0
    pm = get_peft_model(tiny, lcfg)
    dpo_exs = []
    for r in pool[:24]:
        prm = build_prompt(tok, r["question"])
        c, j = encode(tok, prm, r["response"], 1024), encode(tok, prm, r["response"].replace("blah", "xyzzy"), 1024)
        dpo_exs.append({"c": c, "r": j})
    saved = run_dpo(pm, dpo_exs, tmp / "adapter_trained", "cpu", beta=0.1, lr=5e-3, epochs=3, micro_bs=2, accum=2,
                    n_ckpts=1, pad_id=tok.pad_token_id, amp=False, log=lambda s: None)
    atomic_write_jsonl(tmp / "kl_traj/shard_0000.jsonl", sample * 3)
    kls = {}
    for tag, ad in (("zero", zero_adapter), ("trained", tmp / "adapter_trained" / saved[-1]["name"])):
        subprocess.run([sys.executable, str(ROOT / "src/kl_estimate.py"), "--base_model", str(base_dir),
                        "--adapter", str(ad), "--traj_dir", str(tmp / "kl_traj"), "--out", str(tmp / f"kl_{tag}.json"),
                        "--batch_size", "4"], check=True, env=ENV, capture_output=True)
        kls[tag] = json.loads((tmp / f"kl_{tag}.json").read_text())
    assert abs(kls["zero"]["kl_mean"]) < 1e-4, kls            # identical policy => KL 0
    assert kls["trained"]["kl_mean"] > 1e-3, kls               # moved policy => KL > 0
    subprocess.run([sys.executable, str(ROOT / "src/kl_estimate.py"), "--adapter", "none", "--traj_dir", str(tmp / "kl_traj"),
                    "--out", str(tmp / "kl_none.json")], check=True, env=ENV)
    assert json.loads((tmp / "kl_none.json").read_text())["kl_mean"] == 0.0

    from eval_policy import merge_adapter
    merge_adapter(str(base_dir), str(tmp / "adapter_trained" / saved[-1]["name"]), str(tmp / "merged"))
    merged = Qwen2ForCausalLM.from_pretrained(tmp / "merged", torch_dtype=torch.float32).eval()
    from peft import PeftModel
    ref = PeftModel.from_pretrained(Qwen2ForCausalLM.from_pretrained(base_dir), tmp / "adapter_trained" / saved[-1]["name"]).eval()
    x = torch.tensor([enc["ids"][:64]])
    with torch.no_grad():
        diff = (merged(x).logits - ref(x).logits).abs().max().item()
    assert diff < 0.05, diff                                    # merge (fp16-rounded) matches the adapter model
    print("6. KL estimator + merge ok: KL(zero)=%.1e KL(trained)=%.3f  merge max|dlogit|=%.4f"
          % (kls["zero"]["kl_mean"], kls["trained"]["kl_mean"], diff))

print("V3 CPU TESTS PASSED")
```

---

## Phase 2: CPU verification (agent)

```bash
cd prm-orm-small-agents
python tests/test_common.py            # ALL TESTS PASSED
python tests/test_pipeline_cpu.py      # PIPELINE CPU TEST PASSED   (numpy, pandas, matplotlib, scikit-learn)
python tests/test_v3_cpu.py            # V3 CPU TESTS PASSED        (sections 5-6 need torch+transformers+peft, else skipped)
python -m py_compile src/*.py && bash -n scripts/run_stage.sh && chmod +x scripts/run_stage.sh
```

## Phase 3: Human, before running

1. Fill `HYPOTHESES.md` (your own predictions), then `git add HYPOTHESES.md && git commit -m "pre-register hypotheses"`.
2. `git add . && git commit -m "v3" && git push`.

---

## Phase 4: Run on Kaggle (human)

Kaggle notebook: **Accelerator = GPU T4 x2, Internet = On**. Free quota is roughly 30 GPU-hours/week; sessions end after ~9-12 h. Every stage is resumable: re-run the same command after a cutoff.

### Step 0: install and restore your earlier outputs

```bash
!git clone https://github.com/<YOUR_USER>/prm-orm-small-agents.git
%cd prm-orm-small-agents
!pip install -q vllm==0.6.6.post1
!pip install -q -r requirements.txt
!find /kaggle/input -maxdepth 4 -type d -name "process_mc" | head
```
```bash
# attach your earlier notebook version as Input first; use the path printed above
!mkdir -p /kaggle/working && cp -r /kaggle/input/<PREVIOUS_NOTEBOOK_NAME>/data /kaggle/working/data
!ls /kaggle/working/data/rm /kaggle/working/data/eval/scores
```
You need `rm/{outcome,process_mc,process_judge}`, `train/mc`, `train/judge`, `eval/traj` and `eval/scores/*.jsonl`. If missing, run `!ROOT=/kaggle/working/data bash scripts/run_stage.sh all` instead (long).

Set once per cell: `ROOT=/kaggle/working/data`.

### Step 1: Part A, no GPU, minutes (do this first; it only needs your existing v1 data)

```bash
!ROOT=/kaggle/working/data bash scripts/run_stage.sh exploits
```
Read `results/exploit_coefs.csv` and `fig_exploits.png`. You already have a result you can write about.

### Step 2: v2 core (controls + diagnostic), about 1.5-3 session-hours (guess)

```bash
!ROOT=/kaggle/working/data bash scripts/run_stage.sh v2
```
`make_diag` prints the number of triples; you want 300 or more.

### Step 3: Part B smoke run (always do this before the full run; guess 20-40 min)

It runs the whole policy pipeline on a tiny budget in a separate folder (`PDIR`), so nothing from the real run is polluted:

```bash
!PDIR=policy_smoke RESULTS=/kaggle/working/results_smoke ROOT=/kaggle/working/data \
 POLICY_PROMPTS=100 POLICY_SAMPLES=4 OPT_RMS="gold outcome" N_CKPTS=2 DPO_EPOCHS=1 \
 PEVAL_PROBLEMS=50 PEVAL_SAMPLES=2 bash scripts/run_stage.sh v3
```

**Check these before launching the full run:**

| Check | Healthy | If not |
|---|---|---|
| `build_pairs` line for `outcome`: "chosen correct & rejected wrong" | clearly above "FLIPPED" | RM labels are weak; DPO will learn noise (informative, but expect a flat curve) |
| `gold` pairs exist | tens of pairs | too few prompts where samples differ in correctness: raise `POLICY_SAMPLES` / `POLICY_PROMPTS` |
| DPO log: `acc` rises above 0.5, loss below 0.69 | yes | lr too low: raise `DPO_LR` (try 2e-4) |
| `kl.json` at the last checkpoint | > 0 | adapter not applied or lr far too low |
| No CUDA OOM in `train_dpo` / `kl_estimate` | none | `DPO_MICRO_BS=1 DPO_ACCUM=8`; for `kl_estimate` edit `--batch_size 2` |
| Time per `eval_ckpt` | note it | multiply by (#optimizers x #checkpoints + 1) to budget the full run |

### Step 4: Part B full run (guess 3-6 session-hours with 2 GPUs; scale with your smoke timings)

```bash
!ROOT=/kaggle/working/data bash scripts/run_stage.sh v3
```
Or stage by stage (recommended): `gen_policy_pool`, `score_policy_pool`, `build_pairs`, `train_dpo`, `eval_policy`, `analyze`.

**If quota is tight** use a reduced configuration, e.g.
`OPT_RMS="gold outcome process_mc" N_CKPTS=4 PEVAL_SAMPLES=4 POLICY_PROMPTS=600`.

**Tuning DPO strength:** the checkpoints trace the KL axis. For an overoptimization curve you want the last checkpoint to reach roughly **KL 3-5 nats** (best-of-n at n=64 is 3.2). If the final KL is below ~1.5, raise `DPO_LR` or `DPO_EPOCHS`. If the policy collapses (accuracy far below base for `gold`, or broken format), lower `DPO_LR`.

### Step 5: results

```bash
!ROOT=/kaggle/working/data bash scripts/run_stage.sh analyze
!cd /kaggle/working && zip -r results.zip results
```
Download `results.zip` and also **Save Version** so `data/` is preserved. (Disk is scarce: merged checkpoints are deleted automatically after each evaluation.)

### Optional: seeds
```bash
!SEED=1 ROOT=/kaggle/working/data bash scripts/run_stage.sh train
!SEED=1 ROOT=/kaggle/working/data bash scripts/run_stage.sh train_controls
!SEED=1 ROOT=/kaggle/working/data bash scripts/run_stage.sh score
!SEED=1 ROOT=/kaggle/working/data bash scripts/run_stage.sh score_diag
!SEED=1 ROOT=/kaggle/working/data bash scripts/run_stage.sh score_policy_pool
!SEED=1 ROOT=/kaggle/working/data bash scripts/run_stage.sh build_pairs
!SEED=1 ROOT=/kaggle/working/data bash scripts/run_stage.sh train_dpo
!SEED=1 ROOT=/kaggle/working/data bash scripts/run_stage.sh eval_policy
```
Seed-0 names are unchanged; seed k outputs get an `_s<k>` suffix.

### Colab fallback
```python
from google.colab import drive; drive.mount('/content/drive')
```
```bash
!ROOT=/content/drive/MyDrive/prm_orm/data RESULTS=/content/drive/MyDrive/prm_orm/results bash scripts/run_stage.sh v3
```

---

## Phase 5: Reading the results

| File | Answers |
|---|---|
| `paired_contrasts.csv`, `fig_contrasts.png` | H1-H4: data vs labels vs aggregation (paired CIs) |
| `diag_results.csv`, `fig_diag.png`, `diag_vs_bon.csv` | H5-H7: error detection / localization; does it predict best-of-n quality |
| `overopt_delta.csv`, `bon_results.csv` | H8: best-of-n overoptimization with CIs |
| `exploit_coefs.csv`, `exploit_selection_drift.csv`, `fig_exploits.png` | H9: what RMs reward besides correctness |
| `policy_summary.csv`, `policy_results.csv`, `fig_policy_gold_vs_kl.png`, `fig_policy_proxy_vs_kl.png` | H10, H11, H13: optimization curves, peak/final with paired CIs, best-of-n overlay |
| `fig_policy_drift.png` | H12: what the optimized policy changed |

### Interpreting Part A (exploits)
Coefficients are in SD of RM score per SD of the feature, **within problem, holding correctness fixed**.

| Observation | Meaning |
|---|---|
| `log_len` coefficient clearly non-zero | Length bias: optimization will push responses longer/shorter |
| `n_tool_calls` negative | RM prefers fewer tool calls: expect the policy to stop using the calculator (a classic agent hack) |
| `ans_eq_last_result` positive beyond `correct` | RM rewards copying the last tool output even when it is the wrong quantity |
| `selection drift` for `correct` much smaller than for another feature | Best-of-n is mostly selecting on the surface feature |

### Interpreting Part B (policy optimization)
| Observation | Meaning |
|---|---|
| `gold` optimizer: accuracy rises with KL | Pipeline works; it is your upper-bound reference |
| Proxy RM: gold rises, plateaus or falls while the proxy keeps rising | **Overoptimization.** Report `d_final_vs_peak` with its CI and `peak_kl` |
| Process-RM policy peaks at higher KL / falls less than outcome-RM policy | Process RM is harder to overoptimize (H13) |
| DPO curve below the dashed best-of-n curve at the same KL | Best-of-n converts KL into accuracy more efficiently (as in Gao et al.); note that the KLs are measured differently (empirical vs analytic), so state this caveat |
| In `fig_policy_drift.png`: `n_tool_calls` falls, or `log_len` moves, as KL grows | The policy is exploiting what Part A found. Compare directly with `exploit_coefs.csv` |
| `random` optimizer (if run) changes behavior with KL but not accuracy | Isolates drift from signal |

## Troubleshooting

| Symptom | Fix |
|---|---|
| `train_dpo` CUDA OOM | `DPO_MICRO_BS=1 DPO_ACCUM=8` |
| `eval_policy`: vLLM cannot load merged dir | Check that `tokenizer` files were written to the merged folder; update vLLM or try `pip install vllm` latest |
| `kl_estimate` OOM | edit `--batch_size 2` |
| Disk full in Kaggle | merged copies are deleted after each eval; also delete `eval/traj` shards you no longer need |
| `analyze_policy`: "no complete evals" | an `eval_ckpt` job failed; re-run `eval_policy` (it resumes) |
| Gold accuracy of the `gold` policy does not improve | `DPO_LR` too low / too few pairs; raise `POLICY_PROMPTS`, `DPO_LR` |
| Policy collapses (format broken) | `DPO_LR` too high; lower it, or raise `DPO_BETA` to 0.3 |
| Out of quota | use the reduced configuration in Step 4; skip seeds and stretch goals |

## Known limitations (state them in the write-up)

- 0.5B policy, GSM8K only, one base policy; injected diagnostic errors are synthetic.
- DPO is offline preference optimization on 8 samples per prompt from the base policy, not online RL; the achievable KL is bounded by the data and by `DPO_EPOCHS`/`DPO_LR`.
- Empirical KL (DPO) and analytic KL (best-of-n) are not measured the same way; the overlay is indicative.
- KL excludes the stop decision and the calculator-inserted tokens (slight underestimate).
- Policy-optimization prompts (train 1000-1999) are disjoint from RM training prompts (0-999) and from evaluation (test), but the base policy generated all samples at T=0.7.
- Training-seed variance is unmeasured until you run the optional seeds. Paired CIs cover problem-sampling noise only.
- MC labels use m=4 rollouts; the answer extractor falls back to "last number in text".
