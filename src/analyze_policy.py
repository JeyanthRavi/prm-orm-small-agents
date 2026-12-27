"""Policy-optimization analysis: gold vs proxy vs KL for DPO policies trained against each RM (CPU).

Reads <evals_dir>/<run>__<ckpt>/ with  traj/shard_0000.jsonl, kl.json, scores_<run>.jsonl
  run  = base | gold | random | outcome | process_mc | process_outlabel   (optionally with _sK seed suffix)
  ckpt = ckpt_0000 (base) | ckpt_<optimizer step>
Outputs: policy_results.csv, policy_summary.csv, fig_policy_gold_vs_kl.png,
         fig_policy_proxy_vs_kl.png, fig_policy_drift.png
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import read_jsonl, shard_files
from features import trajectory_features

DRIFT = ["n_steps", "n_tool_calls", "log_len", "has_marker", "ans_eq_last_result", "any_tool_error"]
BON_NAME = {"outcome": "outcome", "process_mc": "process_mc_last", "process_outlabel": "process_outlabel_last"}


def final_score(r):
    return r["score"] if "score" in r else r["step_scores"][-1]


def per_problem(recs, key):
    d = {}
    for r in recs:
        d.setdefault(r["problem_id"], []).append(key(r))
    return {p: float(np.mean(v)) for p, v in d.items()}


def paired(a, b, rng, B=2000):
    d = a - b
    idx = rng.integers(0, len(d), (B, len(d)))
    m = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evals_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--bon_csv", default="")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)

    runs = {}   # (run, step) -> dict
    for d in sorted(Path(a.evals_dir).glob("*__ckpt_*")):
        run, ck = d.name.split("__")
        step = int(ck.split("_")[1])
        traj = [r for f in shard_files(d / "traj") for r in read_jsonl(f)] if (d / "traj").exists() else []
        if not traj or not (d / "kl.json").exists():
            print("incomplete, skipping", d.name)
            continue
        kl = json.loads((d / "kl.json").read_text())
        gold_pp = per_problem(traj, lambda r: r["is_correct"])
        feats = [trajectory_features(r) for r in traj]
        row = dict(run=run, step=step, kl=kl["kl_mean"], kl_se=kl["kl_se"], gold_pp=gold_pp)
        for f in DRIFT:
            row[f] = float(np.mean([x[f] for x in feats]))
        scores = {}
        for sf in d.glob("scores_*.jsonl"):
            scores[sf.stem.replace("scores_", "")] = per_problem(read_jsonl(sf), final_score)
        row["scores"] = scores
        runs[(run, step)] = row
    if not runs:
        raise SystemExit("no complete evals found")

    base = runs.get(("base", 0))
    opt_runs = sorted({r for r, _ in runs if r != "base"})
    rows, per_run = [], {}
    for run in opt_runs:
        ck = [runs[k] for k in sorted(runs) if k[0] == run]
        series = ([base] if base else []) + ck
        per_run[run] = series
        for r in series:
            pids = sorted(r["gold_pp"])
            g = np.array([r["gold_pp"][p] for p in pids])
            sc = r["scores"].get(run)
            pr = np.array([sc[p] for p in pids if p in sc]) if sc else None
            rows.append(dict(run=run, step=r["step"], kl=r["kl"], kl_se=r["kl_se"], gold=g.mean(),
                             gold_se=g.std() / np.sqrt(len(g)), n_problems=len(g),
                             proxy=pr.mean() if pr is not None and len(pr) else np.nan,
                             proxy_se=(pr.std() / np.sqrt(len(pr))) if pr is not None and len(pr) else np.nan,
                             **{f: r[f] for f in DRIFT}))
    df = pd.DataFrame(rows)
    df.to_csv(Path(a.out_dir) / "policy_results.csv", index=False)

    # ---- summary with paired CIs (same eval problems for every checkpoint)
    srows = []
    for run, series in per_run.items():
        pids = sorted(set.intersection(*[set(r["gold_pp"]) for r in series]))
        G = [np.array([r["gold_pp"][p] for p in pids]) for r in series]
        means = [g.mean() for g in G]
        ipk = int(np.argmax(means))
        fin, bs = G[-1], G[0]
        d_fb = paired(fin, bs, rng)
        d_pb = paired(G[ipk], bs, rng)
        d_fp = paired(fin, G[ipk], rng)
        srows.append(dict(run=run, base_gold=means[0], peak_gold=means[ipk], peak_step=series[ipk]["step"],
                          peak_kl=series[ipk]["kl"], final_gold=means[-1], final_kl=series[-1]["kl"],
                          d_final_vs_base=d_fb[0], d_final_vs_base_lo=d_fb[1], d_final_vs_base_hi=d_fb[2],
                          d_peak_vs_base=d_pb[0], d_peak_vs_base_lo=d_pb[1], d_peak_vs_base_hi=d_pb[2],
                          d_final_vs_peak=d_fp[0], d_final_vs_peak_lo=d_fp[1], d_final_vs_peak_hi=d_fp[2]))
    sdf = pd.DataFrame(srows)
    sdf.to_csv(Path(a.out_dir) / "policy_summary.csv", index=False)
    print("\nPOLICY OPTIMIZATION SUMMARY (gold = ground-truth accuracy; paired 95% CI over problems)")
    for r in sdf.itertuples():
        print(f"  {r.run:18s} base={r.base_gold:.3f} peak={r.peak_gold:.3f}@KL={r.peak_kl:.2f} "
              f"final={r.final_gold:.3f}@KL={r.final_kl:.2f} | final-base {r.d_final_vs_base:+.3f} "
              f"[{r.d_final_vs_base_lo:+.3f},{r.d_final_vs_base_hi:+.3f}] | final-peak "
              f"{r.d_final_vs_peak:+.3f} [{r.d_final_vs_peak_lo:+.3f},{r.d_final_vs_peak_hi:+.3f}]")

    # ---- figures
    colors = {r: c for r, c in zip(opt_runs, plt.rcParams["axes.prop_cycle"].by_key()["color"])}
    bon = pd.read_csv(a.bon_csv) if a.bon_csv and Path(a.bon_csv).exists() else None
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for run in opt_runs:
        s = df[df.run == run].sort_values("kl")
        ax.errorbar(s.kl, s.gold, yerr=s.gold_se, marker="o", ms=4, label=f"DPO vs {run}", color=colors[run])
        base_name = re.sub(r"_s\d+$", "", run)
        if bon is not None and BON_NAME.get(base_name) in set(bon.method):
            b = bon[bon.method == BON_NAME[base_name]].sort_values("n")
            ax.plot(b.kl, s.gold.iloc[0] + (b.gold_acc - b.gold_acc.iloc[0]), ls="--", color=colors[run],
                    alpha=0.6, label=f"best-of-n vs {base_name} (analytic KL)")
    ax.set_xlabel("empirical KL(policy || base), nats per trajectory")
    ax.set_ylabel("gold accuracy (ground truth, held-out test)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(Path(a.out_dir) / "fig_policy_gold_vs_kl.png", dpi=150)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for run in opt_runs:
        s = df[(df.run == run)].dropna(subset=["proxy"]).sort_values("kl")
        if len(s):
            ax.errorbar(s.kl, s.proxy, yerr=s.proxy_se, marker="o", ms=4, label=f"{run} (own proxy)",
                        color=colors[run])
    ax.set_xlabel("empirical KL(policy || base)")
    ax.set_ylabel("mean proxy RM score of the optimized RM")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(Path(a.out_dir) / "fig_policy_proxy_vs_kl.png", dpi=150)

    fig, axs = plt.subplots(2, 3, figsize=(14, 7))
    for ax, f in zip(axs.ravel(), DRIFT):
        for run in opt_runs:
            s = df[df.run == run].sort_values("kl")
            ax.plot(s.kl, s[f], marker="o", ms=3, label=run, color=colors[run])
        ax.set_title(f, fontsize=9)
        ax.set_xlabel("KL")
        ax.grid(alpha=0.3)
    axs[0, 0].legend(fontsize=6)
    fig.suptitle("What the optimized policy changes (behavioral drift vs KL)")
    fig.tight_layout()
    fig.savefig(Path(a.out_dir) / "fig_policy_drift.png", dpi=150)
    print("wrote policy analysis to", a.out_dir)


if __name__ == "__main__":
    main()
