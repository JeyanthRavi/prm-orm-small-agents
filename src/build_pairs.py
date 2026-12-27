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
