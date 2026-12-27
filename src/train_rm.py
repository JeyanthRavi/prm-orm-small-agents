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
