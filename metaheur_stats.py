"""Summarize nature-inspired algorithm comparison (results5_seed*.json).
Usage: python3 -I metaheur_stats.py <dir>
"""
import sys, json, glob
import numpy as np
from collections import Counter
from scipy.stats import wilcoxon, friedmanchisquare

runs = [json.load(open(f)) for f in sorted(glob.glob(f"{sys.argv[1]}/results5_seed*.json"))]
names = list(runs[0]["results"]["GA"]["lr_ba"])
methods = ["GA", "GA-LASSO", "PSO", "GWO", "WOA", "HHO", "LASSO", "CLASSIC", "RANDOM"]
print(f"{len(runs)} seeds; diseases {names}\n")
W, A = {}, {}
print(f"{'method':<9} {'n':>4} " + " ".join(f"{n:>6}" for n in names) + "  worstBA  meanStackAUC  Jaccard  secs")
for m in methods:
    rs = [r["results"][m] for r in runs]
    W[m] = np.array([min(x["lr_ba"][n] for n in names) for x in rs])
    A[m] = np.array([np.mean(list(x["stack_auc"].values())) for x in rs]) if "stack_auc" in rs[0] else None
    sets = [set(x["genes"]) for x in rs]
    jac = np.mean([len(a & b) / len(a | b) for i, a in enumerate(sets) for b in sets[i+1:]]) if sets[0] else float("nan")
    print(f"{m:<9} {np.mean([x['n'] for x in rs]):4.1f} " + " ".join(f"{np.mean([x['lr_ba'][n] for x in rs]):6.3f}" for n in names) +
          f"   {W[m].mean():.3f}     {A[m].mean() if A[m] is not None else float('nan'):.3f}      {jac:.3f}  {np.mean([x.get('secs', 0) for x in rs]):5.0f}")
algs = ["GA", "GA-LASSO", "PSO", "GWO", "WOA", "HHO", "LASSO", "CLASSIC"]
print("\nFriedman test across", algs, "(worst-disease BA): p = %.4f" % friedmanchisquare(*[W[m] for m in algs]).pvalue)
ranks = np.mean([np.argsort(np.argsort(-np.array([W[m][i] for m in algs]))) + 1 for i in range(len(runs))], axis=0)
print("mean rank (1=best):", ", ".join(f"{m} {r:.1f}" for m, r in sorted(zip(algs, ranks), key=lambda x: x[1])))
print("\nPaired Wilcoxon (worst-disease BA / mean stacking AUC):")
for a in ("GA-LASSO", "GA", "GWO", "HHO"):
    for b in ("LASSO", "CLASSIC", "RANDOM"):
        x, y = W[a], W[b]; p = wilcoxon(x, y).pvalue if np.any(x != y) else 1.0
        line = f"  {a:<8} vs {b:<7}: BA diff={np.mean(x-y):+.3f} wins {(x>y).sum()}/{len(x)} p={p:.3f}"
        if A[b] is not None:
            x2, y2 = A[a], A[b]; p2 = wilcoxon(x2, y2).pvalue if np.any(x2 != y2) else 1.0
            line += f" | AUC diff={np.mean(x2-y2):+.3f} wins {(x2>y2).sum()}/{len(x2)} p={p2:.3f}"
        print(line)
print("\nMost frequent genes:")
for m in ("GA-LASSO", "LASSO", "GWO", "HHO"):
    c = Counter(g for r in runs for g in r["results"][m]["genes"])
    print(f"  {m}: " + ", ".join(f"{g}({k})" for g, k in c.most_common(10)))
