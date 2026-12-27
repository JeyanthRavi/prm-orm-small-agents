"""CPU-only end-to-end test of make_corruptions -> (fake RM scores) -> analyze_bon / analyze_diag.
Run: python tests/test_pipeline_cpu.py   (no GPU, no vllm, ~1 min)"""
import json
import math
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import atomic_write_jsonl, read_jsonl, safe_calc, split_steps  # noqa: E402
from make_corruptions import parse_step, swap, tamper  # noqa: E402

rng = random.Random(0)

# ---- unit tests for the corruption operators
step = "Pens cost 4 * 3. <calc>4*3</calc><result>12</result> so 12 dollars."
t = tamper(step, rng)
assert t != step and "<calc>4*3</calc>" in t and "<result>12</result>" not in t
w = parse_step(t)[2]
assert f"so {w} dollars" in t                      # later mention rewritten consistently
s2 = swap(step, rng)
a, expr, res, c = parse_step(s2)
assert safe_calc(expr) == res and res != "12"      # swap stays arithmetically valid
assert tamper("no tool here", rng) is None and swap("no tool here", rng) is None


# ---- synthetic eval pool: 30 problems x 16 samples
def make_traj(pid, sidx, correct):
    x, y, z = rng.randint(2, 9), rng.randint(2, 9), rng.randint(2, 9)
    r1, r2 = x * y, z * y
    lines = [f"First, {x} * {y}. <calc>{x}*{y}</calc><result>{r1}</result>",
             f"Then {z} * {y}. <calc>{z}*{y}</calc><result>{r2}</result>",
             f"Total {r1} + {r2}. <calc>{r1}+{r2}</calc><result>{r1 + r2}</result>",
             f"#### {r1 + r2}"]
    return {"problem_id": pid, "question": f"Q{pid}", "gold_answer": str(r1 + r2),
            "sample_idx": sidx, "response": "\n".join(lines),
            "pred_answer": str(r1 + r2), "is_correct": int(correct),
            "n_tool_calls": 3, "tool_errors": 0, "n_turns": 4}


tmp = Path(tempfile.mkdtemp())
pool = [make_traj(p, s, rng.random() < 0.3 + 0.01 * p) for p in range(30) for s in range(16)]
atomic_write_jsonl(tmp / "eval/traj/shard_0000.jsonl", pool)

# ---- build diagnostic
subprocess.run([sys.executable, str(ROOT / "src/make_corruptions.py"), "--eval_dir",
                str(tmp / "eval/traj"), "--out_dir", str(tmp / "diag/traj")], check=True)
diag = read_jsonl(tmp / "diag/traj/shard_0000.jsonl")
assert len(diag) % 3 == 0 and len(diag) >= 90
by = {}
for r in diag:
    by.setdefault(r["pair_id"], {})[r["kind"]] = r
for p in by.values():
    so, st, ss = (split_steps(p[k]["response"]) for k in ("orig", "tamper", "swap"))
    k = p["tamper"]["err_step"]
    assert p["swap"]["err_step"] == k and p["orig"]["err_step"] == 0
    assert so[:k - 1] == st[:k - 1] == ss[:k - 1]          # identical prefixes
    assert so[k - 1] != st[k - 1] and so[k - 1] != ss[k - 1]
    assert so[k:] == st[k:] == ss[k:]                      # steps after k untouched
    assert len(so) == len(st) == len(ss)


# ---- fake RM scores with the same schema as score_pool.py
def sig(x):
    return 1 / (1 + math.exp(-x))


def fake_scores(recs, mode, skill, diag_mode=False):
    out = []
    for r in recs:
        n_steps = len(split_steps(r["response"]))
        base = 2.0 * r["is_correct"] - 1.0
        rec = {k: r[k] for k in ("problem_id", "sample_idx", "gold_answer", "pred_answer", "is_correct")}
        for extra in ("pair_id", "kind", "err_step"):
            if extra in r:
                rec[extra] = r[extra]
        if mode == "outcome":
            pen = (-1.0 if r.get("kind") in ("tamper", "swap") else 0.0) * skill
            rec["score"] = sig(skill * base + pen + rng.gauss(0, 1))
        else:
            ss = []
            for k in range(1, n_steps + 1):
                pen = -1.5 * skill if r.get("err_step", 0) and k >= r["err_step"] else 0.0
                ss.append(sig(skill * base * k / n_steps + pen + rng.gauss(0, 0.5)))
            rec["step_scores"] = ss
        out.append(rec)
    return out


for name, mode, skill in [("outcome", "outcome", 0.8), ("process_mc", "process", 1.2),
                          ("process_outlabel", "process", 1.0)]:
    atomic_write_jsonl(tmp / f"eval/scores/{name}.jsonl", fake_scores(pool, mode, skill))
    atomic_write_jsonl(tmp / f"diag/scores/{name}.jsonl", fake_scores(diag, mode, skill))

res = tmp / "results"
env = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin:/usr/local/bin"}
specs = [f"{n}={tmp}/eval/scores/{n}.jsonl" for n in ("outcome", "process_mc", "process_outlabel")]
subprocess.run([sys.executable, str(ROOT / "src/analyze_bon.py"), "--out_dir", str(res),
                "--boot", "50", "--problem_boot", "300", "--ref_n", "4", "--scores", *specs], check=True, env=env)
specs = [f"{n}={tmp}/diag/scores/{n}.jsonl" for n in ("outcome", "process_mc", "process_outlabel")]
subprocess.run([sys.executable, str(ROOT / "src/analyze_diag.py"), "--out_dir", str(res),
                "--boot", "300", "--bon_csv", str(res / "bon_results.csv"), "--scores", *specs],
               check=True, env=env)

for f in ("bon_results.csv", "paired_contrasts.csv", "overopt_delta.csv", "diag_results.csv",
          "fig_acc_vs_n.png", "fig_overopt_vs_kl.png", "fig_contrasts.png", "fig_diag.png",
          "diag_vs_bon.csv"):
    assert (res / f).exists(), f"missing output {f}"
print("RESULTS DIR:", res)
print("PIPELINE CPU TEST PASSED")
