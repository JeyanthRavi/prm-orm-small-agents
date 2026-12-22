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
