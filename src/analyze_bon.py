"""Best-of-n / overoptimization analysis with PAIRED statistics (CPU only).

Gold reward = answer correctness. Proxy = RM score (process RMs aggregated by min/prod/last/mean).
For each n, B random size-n subsets of each problem's pool are drawn ONCE and shared by all
methods; the argmax-proxy trajectory is picked per method. Per-problem results are kept so that
differences between methods are tested with a paired bootstrap over problems (much tighter than
comparing unpaired standard errors).
KL of best-of-n from the base policy (analytic): log n - (n-1)/n.

Outputs: bon_results.csv, paired_contrasts.csv, overopt_delta.csv,
         fig_acc_vs_n.png, fig_overopt_vs_kl.png, fig_contrasts.png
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

# (A, B, description): tests mean(gold_A - gold_B) at several n
DEFAULT_CONTRASTS = [
    ("process_mc_last", "outcome", "TOTAL PRM effect: process(MC,last) vs outcome RM"),
    ("process_outlabel_last", "outcome", "DATA effect: prefix training w/ outcome labels vs outcome RM"),
    ("process_mc_last", "process_outlabel_last", "LABEL effect: MC labels vs outcome labels (same inputs)"),
    ("process_mc_matched_last", "outcome", "MC labels at matched #sequences vs outcome RM"),
    ("process_mc_min", "process_mc_last", "AGGREGATION: min vs last (MC)"),
    ("process_mc_prod", "process_mc_last", "AGGREGATION: prod vs last (MC)"),
    ("process_judge_last", "process_mc_last", "RQ3: judge labels vs MC labels (last)"),
    ("process_judge_prod", "random", "judge-prod vs random selection"),
    ("process_mc_last", "majority@n", "process(MC,last) vs majority vote"),
    ("outcome", "majority@n", "outcome RM vs majority vote"),
]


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


def paired(d, rng, B):
    idx = rng.integers(0, len(d), (B, len(d)))
    means = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", nargs="+", required=True, help="name=path/to/scores.jsonl ...")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--boot", type=int, default=200, help="subsets per problem and n")
    ap.add_argument("--problem_boot", type=int, default=2000, help="resamples over problems")
    ap.add_argument("--ref_n", type=int, default=16, help="n used as 'before' in overopt deltas")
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
    P = len(pids)
    correct = np.array([r["is_correct"] for r in recs0], dtype=float)
    preds = [norm(r["pred_answer"]) for r in recs0]
    golds = [r["gold_answer"] for r in recs0]
    nmax = min(len(v) for v in groups.values())
    ns = [n for n in (1, 2, 4, 8, 16, 32, 64, 128) if n <= nmax]
    methods = list(proxies)
    print(f"{P} problems, pool size {nmax}, ns={ns}\nmethods={methods}")

    gold_pp = {m: {n: np.zeros(P) for n in ns} for m in methods + ["oracle_pass@n", "majority@n", "random"]}
    proxy_pp = {m: {n: np.zeros(P) for n in ns} for m in methods}

    for n in ns:
        for pi, pid in enumerate(pids):
            ix = np.array(groups[pid])
            c = correct[ix]
            perm = np.argsort(rng.random((a.boot, len(ix))), axis=1)[:, :n]   # shared by all methods
            gold_pp["oracle_pass@n"][n][pi] = c[perm].max(1).mean()
            gold_pp["random"][n][pi] = c.mean()
            hits = []
            for row in perm:
                cnt = Counter(preds[ix[j]] for j in row if preds[ix[j]] != "")
                top = cnt.most_common(1)[0][0] if cnt else ""
                hits.append(float(answers_match(top, golds[ix[0]])))
            gold_pp["majority@n"][n][pi] = np.mean(hits)
            for m in methods:
                s = proxies[m][ix]
                best = perm[np.arange(a.boot), s[perm].argmax(1)]
                gold_pp[m][n][pi] = c[best].mean()
                proxy_pp[m][n][pi] = s[best].mean()

    rows = []
    for m in gold_pp:
        for n in ns:
            g = gold_pp[m][n]
            rows.append(dict(method=m, n=n, kl=math.log(n) - (n - 1) / n, gold_acc=g.mean(),
                             gold_se=g.std() / math.sqrt(P),
                             proxy=proxy_pp[m][n].mean() if m in proxy_pp else np.nan))
    df = pd.DataFrame(rows)
    df.to_csv(Path(a.out_dir) / "bon_results.csv", index=False)
    print(df.pivot(index="n", columns="method", values="gold_acc").round(3).to_string())

    # ---- paired contrasts
    n_cmp = sorted({n for n in (a.ref_n, ns[-1]) if n in ns})
    crow = []
    for A_, B_, desc in DEFAULT_CONTRASTS:
        if A_ not in gold_pp or B_ not in gold_pp:
            continue
        for n in n_cmp:
            d = gold_pp[A_][n] - gold_pp[B_][n]
            mean, lo, hi = paired(d, rng, a.problem_boot)
            crow.append(dict(contrast=desc, A=A_, B=B_, n=n, diff=mean, lo=lo, hi=hi,
                             significant=bool(lo > 0 or hi < 0)))
    cdf = pd.DataFrame(crow)
    cdf.to_csv(Path(a.out_dir) / "paired_contrasts.csv", index=False)
    if len(cdf):
        print("\nPAIRED CONTRASTS (A - B, 95% CI over problems)")
        for r in cdf.itertuples():
            flag = "*" if r.significant else " "
            print(f"{flag} n={r.n:<3} {r.diff:+.3f} [{r.lo:+.3f},{r.hi:+.3f}]  {r.contrast}")

    # ---- overoptimization deltas: gold/proxy at nmax vs at ref_n
    orow = []
    if a.ref_n in ns and ns[-1] > a.ref_n:
        for m in methods:
            dg = gold_pp[m][ns[-1]] - gold_pp[m][a.ref_n]
            dp = proxy_pp[m][ns[-1]] - proxy_pp[m][a.ref_n]
            g_mean, g_lo, g_hi = paired(dg, rng, a.problem_boot)
            p_mean, p_lo, p_hi = paired(dp, rng, a.problem_boot)
            orow.append(dict(method=m, n_from=a.ref_n, n_to=ns[-1], d_gold=g_mean, d_gold_lo=g_lo,
                             d_gold_hi=g_hi, d_proxy=p_mean, d_proxy_lo=p_lo, d_proxy_hi=p_hi,
                             gold_peak_n=int(df[df.method == m].sort_values("gold_acc").iloc[-1].n)))
        odf = pd.DataFrame(orow)
        odf.to_csv(Path(a.out_dir) / "overopt_delta.csv", index=False)
        print(f"\nOVEROPTIMIZATION: change from n={a.ref_n} to n={ns[-1]} (95% CI)")
        for r in odf.itertuples():
            print(f"  {r.method:28s} d_gold={r.d_gold:+.3f} [{r.d_gold_lo:+.3f},{r.d_gold_hi:+.3f}] "
                  f"d_proxy={r.d_proxy:+.3f} peak_n={r.gold_peak_n}")

    # ---- figures
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for m, g in df.groupby("method"):
        ls = "--" if m in ("oracle_pass@n", "majority@n", "random") else "-"
        ax.errorbar(g["n"], g["gold_acc"], yerr=g["gold_se"], label=m, ls=ls, marker="o", ms=3)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("n (candidates)")
    ax.set_ylabel("gold accuracy")
    ax.legend(fontsize=6, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(Path(a.out_dir) / "fig_acc_vs_n.png", dpi=150)

    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    for m in methods:
        g = df[df.method == m]
        axs[0].plot(g["kl"], g["gold_acc"], marker="o", ms=3, label=m)
        axs[1].plot(g["kl"], g["proxy"], marker="o", ms=3, label=m)
    axs[0].set_title("Gold accuracy vs KL (best-of-n)")
    axs[1].set_title("Proxy RM score of selected vs KL")
    for x in axs:
        x.set_xlabel("KL(best-of-n || base) = log n - (n-1)/n")
        x.grid(alpha=0.3)
    axs[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(Path(a.out_dir) / "fig_overopt_vs_kl.png", dpi=150)

    if len(cdf):
        sub = cdf[cdf.n == n_cmp[-1]].reset_index(drop=True)
        fig, ax = plt.subplots(figsize=(9, 0.55 * len(sub) + 1.5))
        y = np.arange(len(sub))[::-1]
        ax.errorbar(sub["diff"], y, xerr=[sub["diff"] - sub["lo"], sub["hi"] - sub["diff"]],
                    fmt="o", capsize=3)
        ax.axvline(0, color="k", lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(sub["contrast"], fontsize=7)
        ax.set_xlabel(f"gold accuracy difference at n={n_cmp[-1]} (A - B), paired 95% CI")
        fig.tight_layout()
        fig.savefig(Path(a.out_dir) / "fig_contrasts.png", dpi=150)
    print("wrote results to", a.out_dir)


if __name__ == "__main__":
    main()
