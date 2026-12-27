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
