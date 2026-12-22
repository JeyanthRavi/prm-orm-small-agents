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
