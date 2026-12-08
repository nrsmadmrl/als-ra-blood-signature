"""How similar is each disease's whole-genome blood change to every other disease's?
If ALS resembles RA/SLE but NOT AD/PD, the shared signal is specific; if ALS resembles everything,
it is a generic "sick person's blood" signal.
Usage: python3 -I similarity_specificity.py <studies.pkl>
Similarity = Spearman correlation of per-gene Welch t-statistics (control-referenced z-scores).
Done twice: raw, and after removing blood cell-composition scores (same markers as smtgp.py / transfer.py),
regression fitted within each study on all samples (label-free).
Null: 1000 rotations of gene labels are not valid (genes correlated), so we report a simple
bootstrap-over-samples 95% CI for each rho instead.
"""
import sys, pickle
import numpy as np
from scipy import stats

studies = pickle.load(open(sys.argv[1], "rb"))
genes = np.array(next(iter(studies.values()))[0].index)
MARK = {
    "neut": ["FCGR3B", "CSF3R", "CXCR2", "FPR1", "S100A12", "CMTM2", "MME", "FFAR2"],
    "lymph": ["CD3E", "CD3D", "CD2", "CD247", "LCK", "CD79A", "MS4A1", "CD19", "CD8A", "IL7R"],
    "mono": ["CD14", "LYZ", "CSF1R", "FCN1", "VCAN"],
}
allmark = set(sum(MARK.values(), []))
keep = np.array([g not in allmark for g in genes])
gi = {g: i for i, g in enumerate(genes)}

def prep(X, y, correct):
    c = X[y == 0]
    Z = (X - c.mean(0)) / np.maximum(c.std(0), 0.1)
    if correct:
        S = (X - X.mean(0)) / np.maximum(X.std(0), 1e-6)
        sc = np.column_stack([S[:, [gi[g] for g in m if g in gi]].mean(1) for m in MARK.values()])
        A = np.column_stack([np.ones(len(X)), sc])
        beta, *_ = np.linalg.lstsq(A, Z, rcond=None)
        Z = Z - A[:, 1:] @ beta[1:]
    return Z

ORDER = ["ALS", "RA", "SLE", "SLE_PBMC", "AD", "PD"]
def tstats(correct, boot=None):
    by = {}
    for gse, (df, y, task) in studies.items():
        if task not in ORDER: continue
        X = df.T.values.astype(float)
        if boot is not None:
            idx = np.concatenate([boot.choice(np.where(y == k)[0], np.sum(y == k)) for k in (0, 1)])
            X, yy = X[idx], y[idx]
        else:
            yy = y
        by.setdefault(task, []).append((prep(X, yy, correct), yy))
    T = {}
    for task, parts in by.items():
        Z = np.concatenate([p[0] for p in parts]); yy = np.concatenate([p[1] for p in parts])
        T[task] = np.nan_to_num(stats.ttest_ind(Z[yy == 1], Z[yy == 0], equal_var=False)[0])[keep]
    return T

rng = np.random.default_rng(1)
for correct in (False, True):
    T = tstats(correct)
    B = [tstats(correct, rng) for _ in range(30)]
    print(f"\n=== {'cell-corrected' if correct else 'raw'}: Spearman rho of t-statistics (95% bootstrap CI, 30x) ===")
    print(" " * 9 + "".join(f"{t:>20}" for t in ORDER))
    for a in ORDER:
        row = f"{a:<9}"
        for b in ORDER:
            if a == b: row += f"{'-':>20}"; continue
            r = stats.spearmanr(T[a], T[b])[0]
            bs = [stats.spearmanr(x[a], x[b])[0] for x in B]
            row += f"{r:>7.2f} [{np.percentile(bs,2.5):.2f},{np.percentile(bs,97.5):.2f}]"
        print(row)
    pickle.dump(T, open(f"out/tstats_{'corr' if correct else 'raw'}.pkl", "wb"))
