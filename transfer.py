"""Cross-disease transfer score (exploratory; did not replicate in the independent cohort).
Train a classifier ONLY on source diseases (e.g. RA + SLE), then score samples of an unseen target disease
(e.g. ALS) and ask: do target patients get a higher score than target controls? (AUC > 0.5)
No target labels are used for normalization, gene selection or training:
  - each study standardized with its own ALL-sample mean/sd (label-free)
  - optional cell-composition adjustment: neutrophil/lymphocyte/monocyte marker scores regressed out per study (label-free)
  - genes: top-N by consistent-direction Welch t in every source study
Null 1: 200 random gene sets of the same size, same training -> empirical p.
Null 2: bootstrap 95% CI of the AUC.
Also a model-free signature score: mean z(source-up genes) - mean z(source-down genes).
Usage: python3 -I transfer.py studies.pkl
"""
import sys, pickle, json
import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

studies = pickle.load(open(sys.argv[1], "rb"))
genes = np.array(next(iter(studies.values()))[0].index); gidx = {g: i for i, g in enumerate(genes)}
MARKERS = {"neut": ["FCGR3B", "CSF3R", "CXCR2", "FPR1", "S100A12", "CMTM2", "MME", "FFAR2"],
           "lymph": ["CD3E", "CD3D", "CD2", "CD247", "LCK", "CD79A", "MS4A1", "CD19", "CD8A", "IL7R"],
           "mono": ["CD14", "LYZ", "CSF1R", "FCN1", "VCAN"]}
MK = {k: [gidx[g] for g in v if g in gidx] for k, v in MARKERS.items()}
markers = np.array(sorted({i for v in MK.values() for i in v}))
nonmarker = np.setdiff1d(np.arange(len(genes)), markers)
rng = np.random.default_rng(0)

def prep(adjust):
    D = {}
    for gse, (df, y, t) in studies.items():
        X = df.T.values.astype(float)
        Z = (X - X.mean(0)) / np.maximum(X.std(0), 0.1)
        if adjust:
            S = np.column_stack([np.ones(len(Z))] + [Z[:, MK[k]].mean(1) for k in MK])
            R = Z - S @ np.linalg.lstsq(S, Z, rcond=None)[0]
            Z = R / np.maximum(R.std(0), 0.1)
        D[gse] = (Z, y, t)
    return D

def source_genes(D, src, N):
    ts = []
    for gse in src:
        Z, y, _ = D[gse]
        ts.append(np.nan_to_num(stats.ttest_ind(Z[y == 1], Z[y == 0], equal_var=False)[0]))
    ts = np.array(ts)
    same = np.all(np.sign(ts) == np.sign(ts[0]), 0)
    s = np.where(same, np.abs(ts).min(0), 0); s[markers] = 0
    top = np.argsort(-s)[:N]
    return top, np.sign(ts[0][top])

def train(D, src, cols):
    X = np.concatenate([D[g][0][:, cols] for g in src]); y = np.concatenate([D[g][1] for g in src])
    return LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000).fit(X, y)

def boot_ci(y, s, B=1000):
    a = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2: a.append(roc_auc_score(y[i], s[i]))
    return np.percentile(a, [2.5, 97.5])

DIRS = {
    "AUTOIMMUNE->NEURO (train on RA+SLE)": (["GSE93272", "GSE61635"], ["GSE112676", "GSE112680", "GSE63060", "GSE63061", "GSE99039"]),
    "NEURO->AUTOIMMUNE (train on ALS)": (["GSE112676", "GSE112680"], ["GSE93272", "GSE61635", "GSE50772", "GSE113469", "GSE63060", "GSE63061", "GSE99039"]),
}
NULL = 200
out = {}
for adjust in (False, True):
    D = prep(adjust); tag = "cell-adjusted" if adjust else "raw"
    for dname, (src, tgts) in DIRS.items():
        for N in (50, 200):
            cols, sign = source_genes(D, src, N)
            m = train(D, src, cols)
            rcols = [np.random.default_rng(1000 + j).choice(nonmarker, N, replace=False) for j in range(NULL)]
            nulls = [train(D, src, c) for c in rcols]
            key = f"{tag} | {dname} | N={N}"; out[key] = {}
            print(f"\n=== {key}")
            print(f"  {'target':<10}{'disease':<9}{'n':>8}  AUC   95%CI        random-gene AUC  p_emp   signature AUC")
            for g in tgts:
                Z, y, t = D[g]
                s = m.decision_function(Z[:, cols]); auc = roc_auc_score(y, s)
                rand = np.array([roc_auc_score(y, nulls[j].decision_function(Z[:, rcols[j]])) for j in range(NULL)]); p = (1 + np.sum(rand >= auc)) / (NULL + 1)
                sig = Z[:, cols[sign > 0]].mean(1) - Z[:, cols[sign < 0]].mean(1); sauc = roc_auc_score(y, sig)
                lo, hi = boot_ci(y, s)
                out[key][g] = {"task": t, "n_case": int(y.sum()), "n_ctrl": int((1 - y).sum()), "auc": auc, "ci": [lo, hi],
                               "rand_mean": float(rand.mean()), "p_emp": float(p), "sig_auc": sauc}
                print(f"  {g:<10}{t:<9}{int(y.sum()):>4}/{int((1-y).sum()):<4} {auc:.3f} [{lo:.2f}-{hi:.2f}]   {rand.mean():.3f}          {p:.3f}   {sauc:.3f}")
json.dump(out, open("transfer_results.json", "w"), indent=1, default=float)
