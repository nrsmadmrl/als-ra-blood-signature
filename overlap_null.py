"""Is the number of shared ALS+RA+SLE genes more than chance?
Usage: python3 -I overlap_null.py <studies.pkl> <n_perm>

Shared gene definition is identical to network_pathways.py:
  control-referenced z-score per study -> Welch t per disease -> BH q<0.05 -> same sign in all three.

Null 1 (label permutation): shuffle case/control labels inside every study, recompute everything.
  Answers: "could 1,673 shared genes appear even if no disease had any real effect?"
Null 2 (gene-set independence): keep each disease's real up/down gene lists but shuffle which genes they are,
  independently per disease. Answers: "given that each disease changes many genes, is the three-way overlap
  bigger than if the diseases were unrelated?"
Null 3 (direction agreement): among genes significant in all three diseases, what fraction agree in direction,
  vs 25% expected if directions were independent (2 of 8 sign combinations).
"""
import sys, pickle
import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests

studies = pickle.load(open(sys.argv[1], "rb"))
n_perm = int(sys.argv[2])
rng = np.random.default_rng(0)
TASKS = ("ALS", "RA", "SLE")
data = {t: [] for t in TASKS}
for gse, (df, y, task) in studies.items():
    if task in TASKS:
        data[task].append((df.T.values.astype(float), y.copy()))

def disease_stats(task, perm=False):
    zs, ys = [], []
    for X, y in data[task]:
        yy = rng.permutation(y) if perm else y
        c = X[yy == 0]
        zs.append((X - c.mean(0)) / np.maximum(c.std(0), 0.1)); ys.append(yy)
    X, y = np.concatenate(zs), np.concatenate(ys)
    t, p = stats.ttest_ind(X[y == 1], X[y == 0], equal_var=False)
    q = multipletests(np.nan_to_num(p, nan=1), method="fdr_bh")[1]
    return np.nan_to_num(t), q

def count_shared(res):
    up = np.all([(q < .05) & (t > 0) for t, q in res], axis=0)
    dn = np.all([(q < .05) & (t < 0) for t, q in res], axis=0)
    return up.sum(), dn.sum()

real = [disease_stats(t) for t in TASKS]
ru, rd = count_shared(real)
print(f"REAL shared: {ru+rd} (up {ru}, down {rd})")
for t, (tt, q) in zip(TASKS, real):
    print(f"  {t}: significant {np.sum(q<.05)} (up {np.sum((q<.05)&(tt>0))}, down {np.sum((q<.05)&(tt<0))}) of {len(q)}")

# Null 1
null1 = []
for i in range(n_perm):
    u, d = count_shared([disease_stats(t, perm=True) for t in TASKS])
    null1.append(u + d)
null1 = np.array(null1)
print(f"\nNULL 1 label permutation ({n_perm}x): mean {null1.mean():.1f}, max {null1.max()}, "
      f"p = {(np.sum(null1 >= ru+rd)+1)/(n_perm+1):.4f}")

# Null 2
sig = [(q < .05) * np.sign(t) for t, q in real]  # +1 / -1 / 0 per gene
null2 = []
for i in range(10000):
    s = [rng.permutation(v) for v in sig]
    null2.append(np.sum((s[0] == s[1]) & (s[1] == s[2]) & (s[0] != 0)))
null2 = np.array(null2)
print(f"NULL 2 gene-set independence (10000x): expected {null2.mean():.1f} "
      f"(95% range {np.percentile(null2,2.5):.0f}-{np.percentile(null2,97.5):.0f}), observed {ru+rd}, "
      f"ratio {(ru+rd)/null2.mean():.2f}x, p = {(np.sum(null2 >= ru+rd)+1)/10001:.4f}")

# Null 3
allsig = np.all([q < .05 for _, q in real], axis=0)
agree = (ru + rd) / allsig.sum()
b = stats.binomtest(int(ru + rd), int(allsig.sum()), 0.25, alternative="greater")
print(f"NULL 3 direction agreement: {ru+rd}/{allsig.sum()} = {agree:.1%} agree (chance 25%), binomial p = {b.pvalue:.2e}")

# pairwise: correlation of t-statistics across all genes (does whole-genome pattern agree?)
print("\nPairwise Spearman correlation of t-statistics over all genes:")
for i in range(3):
    for j in range(i+1, 3):
        r, p = stats.spearmanr(real[i][0], real[j][0])
        print(f"  {TASKS[i]}-{TASKS[j]}: rho = {r:.3f}")
pickle.dump({"real": (ru, rd), "null1": null1, "null2": null2, "sig": sig, "t": [r[0] for r in real]},
            open("out/overlap_null.pkl", "wb"))
