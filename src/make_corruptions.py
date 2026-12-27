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
