"""Robustness: RA (GSE93272) has repeated samples per person (232 case samples from 66 people, 43 control
samples from 35 people). Re-run the key ALS-RA results with ONE sample per person (first listed sample).
Usage: python3 -I dedup_check.py <data_dir> <studies.pkl> <meta.pkl>
"""
import os, sys, pickle
import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests

DD, PKL, META = sys.argv[1:4]
M = pickle.load(open(META, "rb"))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = ["validate_als_ra.py", DD, PKL]
src = open(os.path.join(HERE, "validate_als_ra.py")).read().split("out = {}")[0]
g = {"__name__": "lib"}; exec(src, g)
S, common, nm, prep, tstat, Xv, yv = g["S"], g["common"], g["nm"], g["prep"], g["tstat"], g["Xv"], g["yv"]

df, y, _ = S["GSE93272"]
ids = [M["GSE93272"][c]["individual id"] for c in df.columns]
seen, keep = set(), []
for i, pid in enumerate(ids):
    if pid not in seen: seen.add(pid); keep.append(i)
keep = np.array(keep)
print(f"RA dedup: {np.sum(y[keep]==1)} patients, {np.sum(y[keep]==0)} controls (from {np.sum(y==1)}/{np.sum(y==0)} samples)")

def ra_t(dedup, correct):
    X = df.loc[common].T.values.astype(float); yy = y
    if dedup: X, yy = X[keep], y[keep]
    return tstat(prep(X, yy, correct, common), yy), prep(X, yy, correct, common), yy

def als_t(correct):
    zs, ys = [], []
    for gse in ("GSE112676", "GSE112680"):
        d, yy, _ = S[gse]; zs.append(prep(d.loc[common].T.values.astype(float), yy, correct, common)); ys.append(yy)
    return tstat(np.concatenate(zs), np.concatenate(ys))

for correct in (False, True):
    tag = "cell-corrected" if correct else "raw"
    ta = als_t(correct)
    for dedup in (False, True):
        tr, Zr, yr = ra_t(dedup, correct)
        r_disc = stats.spearmanr(ta[nm], tr[nm])[0]
        tv = tstat(prep(Xv, yv, correct, common), yv)
        r_ind = stats.spearmanr(tv[nm], tr[nm])[0]
        rng = np.random.default_rng(0); null = []
        for _ in range(1000):
            yp = rng.permutation(yv); null.append(stats.spearmanr(tstat(prep(Xv, yp, correct, common), yp)[nm], tr[nm])[0])
        p = (1 + np.sum(np.array(null) >= r_ind)) / 1001
        q = multipletests(np.nan_to_num(stats.ttest_ind(Zr[yr == 1], Zr[yr == 0], equal_var=False)[1], nan=1), method="fdr_bh")[1]
        print(f"{tag:<15} RA {'one-per-person' if dedup else 'all samples   '}: RA sig genes {np.sum(q<.05):>5} | "
              f"rho(ALS-disc,RA) {r_disc:.3f} | rho(ALS-indep,RA) {r_ind:.3f}, perm p {p:.4f}")
