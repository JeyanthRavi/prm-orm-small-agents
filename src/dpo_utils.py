"""DPO helpers: tokenization with tool-result masking, sequence log-probs, loss.

Only tokens the MODEL generated carry loss / KL. Text inserted by the calculator tool
(<result>...</result>) and the prompt are masked out, because the policy never chose them.
"""
import re

RESULT_RE = re.compile(r"<result>.*?</result>", re.S)


def keep_mask_from_offsets(offsets, text, prompt_len):
    """1 for tokens that start in the response and do not overlap a <result>..</result> span."""
    spans = [(m.start(), m.end()) for m in RESULT_RE.finditer(text)]
    keep = []
    for s, e in offsets:
        if e <= s or s < prompt_len:
            keep.append(0)
        else:
            keep.append(0 if any(s < b and e > a for a, b in spans) else 1)
    return keep


def encode(tok, prompt, response, max_len):
    text = prompt + response
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    if len(ids) > max_len:
        return None
    keep = keep_mask_from_offsets(enc["offset_mapping"], text, len(prompt))
    if sum(keep) == 0:
        return None
    return {"ids": ids, "keep": keep}


def collate(seqs, pad_id, device):
    import torch
    L = max(len(s["ids"]) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    keep = torch.zeros((len(seqs), L), dtype=torch.float32)
    for i, s in enumerate(seqs):
        n = len(s["ids"])
        ids[i, :n] = torch.tensor(s["ids"])
        att[i, :n] = 1
        keep[i, :n] = torch.tensor(s["keep"], dtype=torch.float32)
    return ids.to(device), att.to(device), keep.to(device)


def seq_logps(model, ids, att, keep, temperature=1.0):
    """Sum over kept tokens of log p(token | prefix) under softmax(logits / temperature)."""
    import torch
    logits = model(input_ids=ids, attention_mask=att, use_cache=False).logits[:, :-1].float() / temperature
    tgt = ids[:, 1:]
    lp = logits.gather(-1, tgt.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, dim=-1)
    return (lp * keep[:, 1:]).sum(-1)


def dpo_loss(pc, pr, rc, rr, beta):
    import torch.nn.functional as F
    margin = beta * ((pc - rc) - (pr - rr))
    return -F.logsigmoid(margin).mean(), (margin > 0).float().mean(), margin.mean()
