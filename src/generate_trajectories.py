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
