"""Best-of-n / overoptimization analysis (CPU only).

Gold reward = answer correctness. Proxy = RM score (process RMs aggregated by min/prod/last/mean).
For each n, bootstrap B random size-n subsets of each problem's pool, pick the argmax-proxy
trajectory, and record gold accuracy and mean proxy of the pick.
KL of best-of-n from the base policy (analytic): log n - (n-1)/n.
"""
import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import answers_match, read_jsonl

AGG = {"min": np.min, "prod": np.prod, "last": lambda a: a[-1], "mean": np.mean}


def norm(p):
    try:
        return str(round(float(p), 4))
    except (ValueError, TypeError):
        return str(p)


def load(name, path):
    recs = sorted(read_jsonl(path), key=lambda r: (r["problem_id"], r["sample_idx"]))
    out = {}
    if "score" in recs[0]:
        out[name] = np.array([r["score"] for r in recs])
    else:
        for agg, fn in AGG.items():
            out[f"{name}_{agg}"] = np.array([fn(np.array(r["step_scores"])) for r in recs])
    return recs, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", nargs="+", required=True, help="name=path/to/scores.jsonl ...")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)

    proxies, recs0, keys0 = {}, None, None
    for spec in a.scores:
        name, path = spec.split("=", 1)
        recs, out = load(name, path)
        keys = [(r["problem_id"], r["sample_idx"]) for r in recs]
        if recs0 is None:
            recs0, keys0 = recs, keys
        assert keys == keys0, f"{name}: trajectory set differs from the first score file"
        proxies.update(out)

    groups = defaultdict(list)
    for i, r in enumerate(recs0):
        groups[r["problem_id"]].append(i)
    pids = sorted(groups)
    correct = np.array([r["is_correct"] for r in recs0], dtype=float)
    preds = [norm(r["pred_answer"]) for r in recs0]
    golds = [r["gold_answer"] for r in recs0]
    nmax = min(len(v) for v in groups.values())
    ns = [n for n in (1, 2, 4, 8, 16, 32, 64, 128) if n <= nmax]
    print(f"{len(pids)} problems, pool size {nmax}, ns={ns}, methods={list(proxies)}")

    rows = []

    def subsets(N, n):
        return np.argsort(rng.random((a.boot, N)), axis=1)[:, :n]

    for n in ns:
        kl = math.log(n) - (n - 1) / n
        per = {m: ([], []) for m in proxies}
        orc, maj = [], []
        for pid in pids:
            ix = np.array(groups[pid])
            c = correct[ix]
            perm = subsets(len(ix), n)
            orc.append(c[perm].max(1).mean())
            hits = []
            for row in perm:                                  # majority vote baseline
                cnt = Counter(preds[ix[j]] for j in row if preds[ix[j]] != "")
                top = cnt.most_common(1)[0][0] if cnt else ""
                hits.append(float(answers_match(top, golds[ix[0]])))
            maj.append(np.mean(hits))
            for m, s_all in proxies.items():
                s = s_all[ix]
                best = perm[np.arange(a.boot), s[perm].argmax(1)]
                per[m][0].append(c[best].mean())
                per[m][1].append(s[best].mean())
        for m, (g, p) in per.items():
            rows.append(dict(method=m, n=n, kl=kl, gold_acc=np.mean(g),
                             gold_se=np.std(g) / math.sqrt(len(g)), proxy=np.mean(p)))
        rows.append(dict(method="oracle_pass@n", n=n, kl=kl, gold_acc=np.mean(orc),
                         gold_se=np.std(orc) / math.sqrt(len(orc)), proxy=np.nan))
        rows.append(dict(method="majority@n", n=n, kl=kl, gold_acc=np.mean(maj),
                         gold_se=np.std(maj) / math.sqrt(len(maj)), proxy=np.nan))

    df = pd.DataFrame(rows)
    df.to_csv(Path(a.out_dir) / "bon_results.csv", index=False)
    print(df.pivot(index="n", columns="method", values="gold_acc").round(3).to_string())

    # Figure 1: gold accuracy vs n
    fig, ax = plt.subplots(figsize=(8, 5))
    for m, g in df.groupby("method"):
        ls = "--" if m in ("oracle_pass@n", "majority@n") else "-"
        ax.errorbar(g["n"], g["gold_acc"], yerr=g["gold_se"], label=m, ls=ls, marker="o", ms=3)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("n (candidates)")
    ax.set_ylabel("gold accuracy (ground truth)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(Path(a.out_dir) / "fig_acc_vs_n.png", dpi=150)

    # Figure 2: overoptimization: gold and proxy vs KL
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    for m in proxies:
        g = df[df.method == m]
        axs[0].plot(g["kl"], g["gold_acc"], marker="o", ms=3, label=m)
        axs[1].plot(g["kl"], g["proxy"], marker="o", ms=3, label=m)
    axs[0].set_title("Gold accuracy vs KL (best-of-n)")
    axs[1].set_title("Proxy RM score of selected vs KL")
    for x in axs:
        x.set_xlabel("KL(best-of-n || base) = log n - (n-1)/n")
        x.grid(alpha=0.3)
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(Path(a.out_dir) / "fig_overopt_vs_kl.png", dpi=150)
    print("wrote results to", a.out_dir)


if __name__ == "__main__":
    main()
