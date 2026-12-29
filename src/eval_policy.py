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
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if dev == "cuda" else torch.float32
    m = AutoModelForCausalLM.from_pretrained(base, torch_dtype=dtype)
    m = PeftModel.from_pretrained(m, adapter).to(dev).merge_and_unload()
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
