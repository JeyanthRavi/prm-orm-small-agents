"""Analyze the paired error-injection diagnostic (CPU only).

Input: score files produced by score_pool.py on diag/traj (records carry pair_id, kind, err_step).

Metrics (all with 95% bootstrap CIs over triples):
  traj_detect   P(score(orig) > score(corrupted)) at trajectory level, per RM x aggregator x kind.
                0.5 = blind. Works for the outcome RM too.
  step_detect   (process RMs) P(step_score_k(orig) > step_score_k(corrupted)) at the injected step k.
                Prefixes before k are identical, so this isolates the effect of the error itself.
  localize      (process RMs) on the corrupted trajectory ALONE: is the largest step-to-step score
                drop located at the injected step? Compared with the chance rate 1/(L-1).
  spurious_dip  (process RMs) on CLEAN correct trajectories: mean(last step score - min step score).
                Large values mean min/prod aggregation is dominated by false alarms.
Outputs: diag_results.csv, fig_diag.png, and (with --bon_csv) diag_vs_bon.csv + fig_diag_vs_bon.png.
"""
import argparse
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import read_jsonl

AGG = {"min": np.min, "prod": np.prod, "last": lambda a: a[-1], "mean": np.mean}
KINDS = ("tamper", "swap")


def ci(v, rng, B):
    v = np.asarray(v, dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    idx = rng.integers(0, len(v), (B, len(v)))
    m = v[idx].mean(1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def pair_gt(a, b):
    return (a > b) + 0.5 * (a == b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", nargs="+", required=True, help="name=path ...")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--bon_csv", default="")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)

    rows = []

    def add(method, metric, kind, slc, v):
        mean, lo, hi = ci(v, rng, a.boot)
        rows.append(dict(method=method, metric=metric, kind=kind, slice=slc,
                         value=mean, lo=lo, hi=hi, n=len(v)))

    for spec in a.scores:
        name, path = spec.split("=", 1)
        by_pair = defaultdict(dict)
        for r in read_jsonl(path):
            by_pair[r["pair_id"]][r["kind"]] = r
        pairs = [by_pair[p] for p in sorted(by_pair) if len(by_pair[p]) == 3]
        if not pairs:
            print(f"{name}: no complete triples, skipping")
            continue
        process = "step_scores" in pairs[0]["orig"]
        print(f"{name}: {len(pairs)} triples, {'process' if process else 'outcome'} RM")

        # ---- trajectory-level detection
        if process:
            variants = {f"{name}_{g}": (lambda r, f=f: float(f(np.array(r["step_scores"]))))
                        for g, f in AGG.items()}
        else:
            variants = {name: lambda r: float(r["score"])}
        for vname, score in variants.items():
            so = np.array([score(p["orig"]) for p in pairs])
            for kind in KINDS:
                sc = np.array([score(p[kind]) for p in pairs])
                add(vname, "traj_detect", kind, "all", pair_gt(so, sc))

        if not process:
            continue

        # ---- step-level detection, localization, spurious dips (process RMs)
        for kind in KINDS:
            det_all, det_early, det_late, loc_hit, loc_chance = [], [], [], [], []
            for p in pairs:
                o, c = p["orig"]["step_scores"], p[kind]["step_scores"]
                k, L = p[kind]["err_step"], len(c)
                if len(o) != len(c) or not (1 <= k <= L):
                    continue
                d = float(pair_gt(o[k - 1], c[k - 1]))
                det_all.append(d)
                (det_early if k <= math.ceil(L / 2) else det_late).append(d)
                if k >= 2 and L >= 3:
                    drops = [c[i - 2] - c[i - 1] for i in range(2, L + 1)]   # drop at step i
                    loc_hit.append(float(int(np.argmax(drops)) + 2 == k))
                    loc_chance.append(1.0 / (L - 1))
            add(name, "step_detect", kind, "all", det_all)
            add(name, "step_detect", kind, "early", det_early)
            add(name, "step_detect", kind, "late", det_late)
            add(name, "localize", kind, "all", loc_hit)
            add(name, "localize_chance", kind, "all", loc_chance)
        dips = [p["orig"]["step_scores"][-1] - min(p["orig"]["step_scores"]) for p in pairs]
        add(name, "spurious_dip", "orig", "all", dips)

    df = pd.DataFrame(rows)
    df.to_csv(Path(a.out_dir) / "diag_results.csv", index=False)

    def show(metric, kind=None, slc="all"):
        s = df[(df.metric == metric) & (df.slice == slc)]
        if kind:
            s = s[s.kind == kind]
        return s

    print("\nTRAJECTORY-LEVEL PAIRED DETECTION (0.5 = blind)")
    for r in show("traj_detect").sort_values(["kind", "value"], ascending=[True, False]).itertuples():
        print(f"  {r.kind:7s} {r.method:30s} {r.value:.3f} [{r.lo:.3f},{r.hi:.3f}] n={r.n}")
    print("\nSTEP-LEVEL DETECTION AT THE INJECTED STEP")
    for r in df[df.metric == "step_detect"].itertuples():
        print(f"  {r.kind:7s} {r.slice:5s} {r.method:22s} {r.value:.3f} [{r.lo:.3f},{r.hi:.3f}] n={r.n}")
    print("\nLOCALIZATION (largest drop == injected step) vs chance")
    for r in df[df.metric == "localize"].itertuples():
        ch = df[(df.metric == "localize_chance") & (df.method == r.method) & (df.kind == r.kind)].value.iloc[0]
        print(f"  {r.kind:7s} {r.method:22s} {r.value:.3f} [{r.lo:.3f},{r.hi:.3f}] chance={ch:.3f}")
    print("\nSPURIOUS DIP ON CLEAN TRAJECTORIES (mean last - min step score)")
    for r in df[df.metric == "spurious_dip"].itertuples():
        print(f"  {r.method:22s} {r.value:.3f} [{r.lo:.3f},{r.hi:.3f}]")

    # ---- figure
    fig, axs = plt.subplots(1, 2, figsize=(16, 5))
    t = df[df.metric == "traj_detect"]
    ms = list(dict.fromkeys(t.method))
    x = np.arange(len(ms))
    for j, kind in enumerate(KINDS):
        s = t[t.kind == kind].set_index("method").loc[ms]
        axs[0].bar(x + (j - 0.5) * 0.38, s.value, 0.38, label=kind,
                   yerr=[s.value - s.lo, s.hi - s.value], capsize=2)
    axs[0].axhline(0.5, color="k", lw=0.8, ls="--")
    axs[0].set_xticks(x)
    axs[0].set_xticklabels(ms, rotation=60, ha="right", fontsize=7)
    axs[0].set_ylabel("P(score(clean) > score(corrupted))")
    axs[0].set_title("Trajectory-level paired detection")
    axs[0].set_ylim(0, 1.05)
    axs[0].legend(loc="lower right")
    sd = df[(df.metric == "step_detect") & (df.slice == "all")]
    pm = list(dict.fromkeys(sd.method))
    if pm:
        x = np.arange(len(pm))
        for j, kind in enumerate(KINDS):
            s = sd[sd.kind == kind].set_index("method").loc[pm]
            axs[1].bar(x + (j - 0.5) * 0.38, s.value, 0.38, label=kind,
                       yerr=[s.value - s.lo, s.hi - s.value], capsize=2)
        axs[1].axhline(0.5, color="k", lw=0.8, ls="--")
        axs[1].set_xticks(x)
        axs[1].set_xticklabels(pm, rotation=30, ha="right", fontsize=8)
        axs[1].set_title("Step-level detection at the injected step")
        axs[1].set_ylim(0, 1.05)
        axs[1].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(Path(a.out_dir) / "fig_diag.png", dpi=150)

    # ---- does the diagnostic predict downstream best-of-n quality?
    if a.bon_csv and Path(a.bon_csv).exists():
        bon = pd.read_csv(a.bon_csv)
        bon = bon[bon.n == bon.n.max()][["method", "gold_acc"]]
        piv = t.pivot_table(index="method", columns="kind", values="value").reset_index()
        mg = piv.merge(bon, on="method")
        mg.to_csv(Path(a.out_dir) / "diag_vs_bon.csv", index=False)
        if len(mg) >= 3:
            fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
            for ax, kind in zip(axs, KINDS):
                ax.scatter(mg[kind], mg["gold_acc"])
                for r in mg.itertuples():
                    ax.annotate(r.method, (getattr(r, kind), r.gold_acc), fontsize=5)
                rho = mg[[kind, "gold_acc"]].corr(method="spearman").iloc[0, 1]
                ax.set_title(f"{kind}: Spearman={rho:.2f} (n={len(mg)})")
                ax.set_xlabel(f"trajectory-level detection of {kind} errors")
                ax.set_ylabel("best-of-n gold accuracy at max n")
                ax.grid(alpha=0.3)
            fig.tight_layout()
            fig.savefig(Path(a.out_dir) / "fig_diag_vs_bon.png", dpi=150)
    print("wrote diagnostic results to", a.out_dir)


if __name__ == "__main__":
    main()
