"""Compare SMTGP (results6) with metaheuristics/LASSO/CLASSIC/RANDOM (results5) on the same 10 splits.
Usage: python3 -I smtgp_stats.py     (run in the folder that holds results5_*.json, results6_*.json and studies.pkl)
"""
import json, glob, pickle, itertools
import numpy as np
from scipy import stats

seeds = range(1, 11)
R5 = {s: json.load(open(f"results5_seed{s}.json"))["results"] for s in seeds}
R6 = {s: json.load(open(f"results6_seed{s}.json"))["results"] for s in seeds}
names = ["ALS", "RA", "SLE"]
M5 = ["LASSO", "CLASSIC", "GA-LASSO", "GA", "PSO", "GWO", "HHO", "WOA", "RANDOM"]
M6 = ["SMTGP", "SMTGP-noCell", "SMTGP-noNSGA", "SMTGP-PERM"]
get = lambda s, m: (R6[s] if m in R6[s] else R5[s])[m]
worst = {m: np.array([min(get(s, m)["lr_ba"][n] for n in names) for s in seeds]) for m in M6 + M5}
per = {m: {n: np.array([get(s, m)["lr_ba"][n] for s in seeds]) for n in names} for m in M6 + M5}
auc = {m: {n: np.array([get(s, m)["stack_auc"][n] for s in seeds]) for n in names} for m in M6 + M5 if "stack_auc" in get(1, m)}
size = {m: np.mean([len(get(s, m)["genes"]) for s in seeds]) for m in M6 + M5 if m != "RANDOM"}

def jac(m):
    P = [set(get(s, m)["genes"]) for s in seeds]
    return np.mean([len(a & b) / len(a | b) for a, b in itertools.combinations(P, 2)])

# module-level stability: genes merged into co-expression modules (|r|>0.6 in pooled ALS+RA+SLE control-referenced data)
st = pickle.load(open("studies.pkl", "rb"))
allg = sorted({g for m in M6 + M5 if m != "RANDOM" for s in seeds for g in get(s, m)["genes"]})
gi = {g: i for i, g in enumerate(st["GSE61635"][0].index)}
Xs = []
for gse, (df, y, t) in st.items():
    if t in names:
        X = df.T.values[:, [gi[g] for g in allg]]; c = X[y == 0]; Xs.append((X - c.mean(0)) / np.maximum(c.std(0), 0.1))
C = np.corrcoef(np.concatenate(Xs).T)
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
D = 1 - np.abs(np.nan_to_num(C)); np.fill_diagonal(D, 0)
lab = dict(zip(allg, fcluster(linkage(squareform(D, checks=False), "average"), 0.4, "distance")))
def jac_mod(m):
    P = [{lab[g] for g in get(s, m)["genes"]} for s in seeds]
    return np.mean([len(a & b) / len(a | b) for a, b in itertools.combinations(P, 2)])

print("method         worstBA  ALS    RA     SLE    | stackAUC ALS RA SLE | genes  Jaccard  ModuleJac")
for m in M6 + M5:
    a = " ".join(f"{auc[m][n].mean():.3f}" for n in names) if m in auc else "   -    -    -"
    j = f"{jac(m):.2f}     {jac_mod(m):.2f}" if m != "RANDOM" else "  -       -"
    print(f"{m:<14} {worst[m].mean():.3f}   " + " ".join(f"{per[m][n].mean():.3f}" for n in names) + f"  | {a} | {size.get(m, 10):4.1f}   {j}")

core = ["SMTGP"] + M5[:-1] + ["RANDOM"]
F = stats.friedmanchisquare(*[worst[m] for m in core])
ranks = np.mean([stats.rankdata(-np.array([worst[m][i] for m in core])) for i in range(10)], 0)
print(f"\nFriedman over {len(core)} methods (worst-disease BA): chi2={F.statistic:.2f} p={F.pvalue:.2g}")
print("mean ranks:", ", ".join(f"{m} {r:.1f}" for m, r in sorted(zip(core, ranks), key=lambda x: x[1])))
print("\nWilcoxon SMTGP vs others (worst-disease BA; mean difference):")
for m in M6[1:] + M5:
    d = worst["SMTGP"] - worst[m]
    p = stats.wilcoxon(worst["SMTGP"], worst[m]).pvalue if np.any(d != 0) else 1
    w = sum(d > 0); l = sum(d < 0)
    print(f"  vs {m:<13} diff={d.mean():+.3f}  win/loss {w}/{l}  p={p:.3f}")
print("\nPanel reproducibility inside training (5 subsample groups, SMTGP):", np.round([get(s, "SMTGP")["panel_reproducibility"] for s in seeds], 2))
print("\nSide checks for SMTGP panel (5-fold CV BA, panel vs mean of 20 random panels of equal size):")
for t in ("SLE_PBMC", "AD", "PD"):
    p = np.array([R6[s]["SMTGP"]["side"][t]["panel"] for s in seeds]); r = np.array([R6[s]["SMTGP"]["side"][t]["random"] for s in seeds])
    print(f"  {t:<9} panel {p.mean():.3f}  random {r.mean():.3f}  Wilcoxon p={stats.wilcoxon(p, r).pvalue:.3f}")
from collections import Counter
cnt = Counter(g for s in seeds for g in get(s, "SMTGP")["genes"])
print("\nSMTGP gene frequency over 10 seeds:", cnt.most_common(15))
cntL = Counter(g for s in seeds for g in get(s, "LASSO")["genes"])
print("LASSO gene frequency:", cntL.most_common(10))
print("SMTGP top genes also frequent in LASSO:", [g for g, c in cnt.most_common(15) if cntL.get(g, 0) >= 3])
