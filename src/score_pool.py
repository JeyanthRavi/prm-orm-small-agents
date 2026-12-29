"""Score every trajectory in a frozen eval pool with a trained RM.

outcome RM -> one 'score' per trajectory; process RM -> 'step_scores' (score after each step).
With --last_only, a process RM scores only the final step (one sequence per trajectory,
~10x cheaper) and writes a single 'score' instead of 'step_scores'. That score matches the
last element of the full run's step_scores.
"""
import argparse
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import (atomic_write_jsonl, build_prompt, prefix_text, read_jsonl, shard_files,
                    split_steps)


def load_tokenizer(model: str, rm_dir=None):
    """Load the tokenizer from the base model, not the RM folder.

    The RM folder may hold a tokenizer saved under a different transformers
    version whose config is incompatible (e.g. extra_special_tokens as a list
    instead of a dict), which raises AttributeError on load. The base-model
    tokenizer is always compatible with the LoRA adapter because the adapter
    was trained against the base model's token vocabulary.
    """
    return AutoTokenizer.from_pretrained(model)


def build_items(trajs, tok, mode, last_only):
    """Build (traj_index, step_k, text) sequences to score.

    With last_only=True and mode='process', only the final step is scored,
    giving one sequence per trajectory (~10x fewer than scoring all steps).
    """
    items = []
    for ti, r in enumerate(trajs):
        steps = split_steps(r["response"])
        prompt = build_prompt(tok, r["question"])
        r["_n_steps"] = max(len(steps), 1)
        if mode == "outcome" or last_only:
            items.append((ti, r["_n_steps"], prompt + prefix_text(steps, len(steps))))
        else:
            for k in range(1, r["_n_steps"] + 1):
                items.append((ti, k, prompt + prefix_text(steps, k)))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rm_dir", required=True)
    ap.add_argument("--mode", required=True, choices=["outcome", "process"])
    ap.add_argument("--data_dir", required=True, help="eval traj/ directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--last_only", action="store_true",
                    help="process RM: score only the final step (one sequence per trajectory)")
    a = ap.parse_args()
    if Path(a.out).exists():
        print("exists, skipping", a.out)
        return

    tok = load_tokenizer(a.model, a.rm_dir)
    tok.padding_side, tok.truncation_side = "right", "left"
    base = AutoModelForSequenceClassification.from_pretrained(
        a.model, num_labels=1, torch_dtype=torch.float32)
    base.config.pad_token_id = tok.pad_token_id
    model = PeftModel.from_pretrained(base, a.rm_dir).cuda().eval()

    trajs = [r for f in shard_files(a.data_dir) for r in read_jsonl(f)]
    items = build_items(trajs, tok, a.mode, a.last_only)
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
        if a.mode == "outcome" or a.last_only:
            rec["score"] = sc[r["_n_steps"]]
        else:
            rec["step_scores"] = [sc[k] for k in range(1, r["_n_steps"] + 1)]
        out.append(rec)
    atomic_write_jsonl(a.out, out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
