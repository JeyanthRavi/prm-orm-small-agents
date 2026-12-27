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
