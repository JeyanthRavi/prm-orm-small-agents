"""CPU tests for v3: masking, pair building, exploit regression (planted bias is recovered),
policy analysis, and (if torch is installed) a tiny end-to-end DPO run.
Run: python tests/test_v3_cpu.py"""
import json
import math
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import atomic_write_jsonl, read_jsonl  # noqa: E402
from dpo_utils import keep_mask_from_offsets  # noqa: E402

rng = random.Random(0)
nprng = np.random.default_rng(0)
ENV = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin:/usr/local/bin"}
tmp = Path(tempfile.mkdtemp())

# ---------------------------------------------------------------- 1. tool-result masking
prompt = "assistant\n"
resp = "Cost <calc>4*3</calc><result>12</result> so 12 total"
text = prompt + resp
toks = [(m.start(), m.end()) for m in re.finditer(r"<[^>]*>|[^<\s]+|\s+", text)]
keep = keep_mask_from_offsets(toks, text, len(prompt))
pieces = [text[s:e] for s, e in toks]
kept = [p for p, k in zip(pieces, keep) if k]
assert "<result>" not in kept and "12" in kept            # the second '12' (model text) is kept
assert kept.count("12") == 1 and "</result>" not in kept   # the tool's '12' is masked
assert "<calc>" in kept and "</calc>" in kept and "4*3" in kept
assert all(k == 0 for p, k in zip(pieces, keep) if "assistant" in p or "im_start" in p)
print("1. masking ok")


# ---------------------------------------------------------------- synthetic pool
def make_traj(pid, sidx, correct, n_extra):
    x, y = rng.randint(2, 9), rng.randint(2, 9)
    lines = [f"Filler reasoning {'blah ' * rng.randint(1, 4)}" for _ in range(n_extra)]
    lines += [f"Compute {x} * {y}. <calc>{x}*{y}</calc><result>{x * y}</result>", f"#### {x * y}"]
    return {"problem_id": pid, "question": f"Q{pid}", "gold_answer": str(x * y), "sample_idx": sidx,
            "response": "\n".join(lines), "pred_answer": str(x * y), "is_correct": int(correct),
            "n_tool_calls": 1, "tool_errors": 0, "n_turns": 2}


pool = [make_traj(p, s, rng.random() < 0.4, rng.randint(0, 6)) for p in range(40) for s in range(24)]
atomic_write_jsonl(tmp / "eval/traj/shard_0000.jsonl", pool)

# ---------------------------------------------------------------- 2. exploit regression recovers a planted bias
loglen = np.array([math.log1p(len(r["response"])) for r in pool])
z = (loglen - loglen.mean()) / loglen.std()
score = [1.0 * r["is_correct"] + 0.7 * zi + nprng.normal(0, 0.5) for r, zi in zip(pool, z)]
atomic_write_jsonl(tmp / "eval/scores/biased.jsonl", [
    {"problem_id": r["problem_id"], "sample_idx": r["sample_idx"], "gold_answer": r["gold_answer"],
     "pred_answer": r["pred_answer"], "is_correct": r["is_correct"], "score": s} for r, s in zip(pool, score)])
res = tmp / "results"
subprocess.run([sys.executable, str(ROOT / "src/analyze_exploits.py"), "--traj_dir", str(tmp / "eval/traj"),
                "--out_dir", str(res), "--boot", "200", "--scores", f"biased={tmp}/eval/scores/biased.jsonl"],
               check=True, env=ENV)
import pandas as pd  # noqa: E402
cf = pd.read_csv(res / "exploit_coefs.csv").set_index("feature")
assert cf.loc["log_len", "lo"] > 0.3, cf          # planted length bias recovered with CI above 0
assert cf.loc["correct", "lo"] > 0.0
assert (res / "fig_exploits.png").exists() and (res / "exploit_selection_drift.csv").exists()
drift = pd.read_csv(res / "exploit_selection_drift.csv").set_index("feature")
assert drift.loc["log_len", "drift"] > 0           # the biased RM picks longer trajectories
print("2. exploit regression ok: coef(log_len)=%.2f coef(correct)=%.2f" % (cf.loc["log_len", "coef"], cf.loc["correct", "coef"]))

# ---------------------------------------------------------------- 3. build_pairs
good = [{"problem_id": r["problem_id"], "sample_idx": r["sample_idx"], "gold_answer": r["gold_answer"],
         "pred_answer": r["pred_answer"], "is_correct": r["is_correct"],
         "score": 0.9 if r["is_correct"] else 0.1 + 0.01 * r["sample_idx"] / 24} for r in pool]
atomic_write_jsonl(tmp / "pool_scores.jsonl", good)
for name in ("outcome", "gold", "random"):
    out = subprocess.run([sys.executable, str(ROOT / "src/build_pairs.py"), "--pool_dir", str(tmp / "eval/traj"),
                          "--name", name, "--score_file", str(tmp / "pool_scores.jsonl"),
                          "--out", str(tmp / f"pairs_{name}.jsonl")], check=True, env=ENV,
                         capture_output=True, text=True).stdout
    print("   ", out.strip())
pg = read_jsonl(tmp / "pairs_gold.jsonl")
assert pg and all(p["chosen_correct"] == 1 and p["rejected_correct"] == 0 for p in pg)
po = read_jsonl(tmp / "pairs_outcome.jsonl")
assert all(p["chosen_correct"] >= p["rejected_correct"] for p in po)
print("3. build_pairs ok")

# ---------------------------------------------------------------- 4. analyze_policy on synthetic evals
ev = tmp / "evals"


def write_eval(run, step, p_correct, kl, with_scores):
    d = ev / f"{run}__ckpt_{step:04d}"
    recs = []
    for p in range(80):
        for s in range(10):
            r = make_traj(p, s, rng.random() < p_correct, rng.randint(0, 3))
            recs.append(r)
    atomic_write_jsonl(d / "traj/shard_0000.jsonl", recs)
    (d / "kl.json").write_text(json.dumps({"kl_mean": kl, "kl_se": 0.1, "n": 100}))
    for nm in with_scores:
        atomic_write_jsonl(d / f"scores_{nm}.jsonl", [
            {"problem_id": r["problem_id"], "sample_idx": r["sample_idx"], "score": rng.random()} for r in recs])


write_eval("base", 0, 0.30, 0.0, ["outcome"])
for run, curve in (("gold", [0.40, 0.55, 0.70]), ("outcome", [0.45, 0.65, 0.25])):
    for i, pc in enumerate(curve):
        write_eval(run, 100 * (i + 1), pc, 1.5 * (i + 1), ["outcome"] if run == "outcome" else [])
bon = pd.DataFrame({"method": ["outcome"] * 3, "n": [1, 4, 16], "kl": [0, 0.64, 2.2], "gold_acc": [0.3, 0.38, 0.42]})
bon.to_csv(tmp / "bon.csv", index=False)
subprocess.run([sys.executable, str(ROOT / "src/analyze_policy.py"), "--evals_dir", str(ev),
                "--out_dir", str(res), "--bon_csv", str(tmp / "bon.csv")], check=True, env=ENV)
sm = pd.read_csv(res / "policy_summary.csv").set_index("run")
assert sm.loc["gold", "peak_step"] == 300 and sm.loc["outcome", "peak_step"] == 200
for f in ("policy_results.csv", "fig_policy_gold_vs_kl.png", "fig_policy_proxy_vs_kl.png", "fig_policy_drift.png"):
    assert (res / f).exists(), f
print("4. analyze_policy ok")

# ---------------------------------------------------------------- 5. tiny DPO run (needs torch)
try:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen2Config, Qwen2ForCausalLM
except Exception as e:  # noqa: BLE001
    print("5. DPO smoke test SKIPPED (torch/peft/transformers not installed:", type(e).__name__, ")")
else:
    from dpo_utils import collate, dpo_loss, seq_logps
    from train_dpo import run_dpo
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
    model = get_peft_model(Qwen2ForCausalLM(cfg), LoraConfig(
        r=8, lora_alpha=16, task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))

    def ex():
        body = [rng.randint(3, 40) for _ in range(6)]
        c = {"ids": [1, 2] + body + [50], "keep": [0, 0] + [1] * 6 + [1]}     # chosen ends in token 50
        r = {"ids": [1, 2] + body + [51], "keep": [0, 0] + [1] * 6 + [1]}     # rejected ends in token 51
        return {"c": c, "r": r}

    exs = [ex() for _ in range(32)]
    # at init, LoRA B = 0 so the policy equals the reference: DPO loss must be log(2)
    ids, att, keep = collate([e["c"] for e in exs[:4]] + [e["r"] for e in exs[:4]], 0, "cpu")
    lp = seq_logps(model, ids, att, keep)
    loss0, _, _ = dpo_loss(lp[:4], lp[4:], lp[:4].detach(), lp[4:].detach(), 0.1)
    assert abs(loss0.item() - math.log(2)) < 1e-4, loss0.item()
    saved = run_dpo(model, exs, tmp / "dpo", "cpu", beta=0.1, lr=3e-3, epochs=6, micro_bs=2, accum=2,
                    n_ckpts=3, pad_id=0, amp=False, log=lambda s: None)
    assert len(saved) == 3 and (tmp / "dpo" / saved[-1]["name"]).exists()
    assert saved[-1]["train_loss"] < saved[0]["train_loss"] < math.log(2) + 0.05, saved
    assert saved[-1]["train_acc"] > 0.9, saved
    print("5. tiny DPO ok: loss %.3f -> %.3f, acc %.2f" % (saved[0]["train_loss"], saved[-1]["train_loss"], saved[-1]["train_acc"]))

    # ---------------------------------------------------------------- 6. KL estimator + adapter merge on a tiny offline model
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    from common import SYSTEM_PROMPT, build_prompt
    from dpo_utils import encode
    corpus = [SYSTEM_PROMPT] + [r["response"] for r in pool[:200]] + [r["question"] for r in pool[:50]]
    tk = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    from tokenizers import decoders; tk.decoder = decoders.ByteLevel()
    tk.train_from_iterator(corpus, trainers.BpeTrainer(
        vocab_size=400, special_tokens=["<|unk|>", "<pad>", "<|s|>", "<|t|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<|unk|>", pad_token="<pad>", eos_token="<|t|>")
    tok.chat_template = ("{% for m in messages %}<|s|>{{ m['role'] }}\n{{ m['content'] }}<|t|>\n"
                         "{% endfor %}{% if add_generation_prompt %}<|s|>assistant\n{% endif %}")
    base_dir = tmp / "tiny_base"
    cfg2 = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                       num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048)
    Qwen2ForCausalLM(cfg2).save_pretrained(base_dir)
    tok.save_pretrained(base_dir)

    sample = pool[:6]
    enc = encode(tok, build_prompt(tok, sample[0]["question"]), sample[0]["response"], 1024)
    kept_text = tok.decode([i for i, k in zip(enc["ids"], enc["keep"]) if k])
    assert "<result>" not in kept_text and "<|s|>" not in kept_text, kept_text   # prompt + tool text masked
    assert "calc" in kept_text

    tiny = Qwen2ForCausalLM.from_pretrained(base_dir)
    lcfg = LoraConfig(r=8, lora_alpha=16, task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    zero_adapter = tmp / "adapter_zero"
    get_peft_model(Qwen2ForCausalLM.from_pretrained(base_dir), lcfg).save_pretrained(zero_adapter)   # B = 0
    pm = get_peft_model(tiny, lcfg)
    dpo_exs = []
    for r in pool[:24]:
        prm = build_prompt(tok, r["question"])
        c, j = encode(tok, prm, r["response"], 1024), encode(tok, prm, r["response"].replace("blah", "xyzzy"), 1024)
        dpo_exs.append({"c": c, "r": j})
    saved = run_dpo(pm, dpo_exs, tmp / "adapter_trained", "cpu", beta=0.1, lr=5e-3, epochs=3, micro_bs=2, accum=2,
                    n_ckpts=1, pad_id=tok.pad_token_id, amp=False, log=lambda s: None)
    atomic_write_jsonl(tmp / "kl_traj/shard_0000.jsonl", sample * 3)
    kls = {}
    for tag, ad in (("zero", zero_adapter), ("trained", tmp / "adapter_trained" / saved[-1]["name"])):
        subprocess.run([sys.executable, str(ROOT / "src/kl_estimate.py"), "--base_model", str(base_dir),
                        "--adapter", str(ad), "--traj_dir", str(tmp / "kl_traj"), "--out", str(tmp / f"kl_{tag}.json"),
                        "--batch_size", "4"], check=True, env=ENV, capture_output=True)
        kls[tag] = json.loads((tmp / f"kl_{tag}.json").read_text())
    assert abs(kls["zero"]["kl_mean"]) < 1e-4, kls            # identical policy => KL 0
    assert kls["trained"]["kl_mean"] > 1e-3, kls               # moved policy => KL > 0
    subprocess.run([sys.executable, str(ROOT / "src/kl_estimate.py"), "--adapter", "none", "--traj_dir", str(tmp / "kl_traj"),
                    "--out", str(tmp / "kl_none.json")], check=True, env=ENV)
    assert json.loads((tmp / "kl_none.json").read_text())["kl_mean"] == 0.0

    from eval_policy import merge_adapter
    merge_adapter(str(base_dir), str(tmp / "adapter_trained" / saved[-1]["name"]), str(tmp / "merged"))
    merged = Qwen2ForCausalLM.from_pretrained(tmp / "merged", torch_dtype=torch.float32).eval()
    from peft import PeftModel
    ref = PeftModel.from_pretrained(Qwen2ForCausalLM.from_pretrained(base_dir), tmp / "adapter_trained" / saved[-1]["name"]).eval()
    x = torch.tensor([enc["ids"][:64]])
    with torch.no_grad():
        diff = (merged(x).logits - ref(x).logits).abs().max().item()
    assert diff < 0.05, diff                                    # merge (fp16-rounded) matches the adapter model
    print("6. KL estimator + merge ok: KL(zero)=%.1e KL(trained)=%.3f  merge max|dlogit|=%.4f"
          % (kls["zero"]["kl_mean"], kls["trained"]["kl_mean"], diff))

print("V3 CPU TESTS PASSED")
