"""PRE-REGISTERED test (criteria fixed in writing before the data were analysed): does the ALS-RA blood similarity replicate in an
independent ALS cohort (GSE234297, Australia, whole-blood RNA-seq, 96 sALS / 48 controls)?
Usage: python3 -I validate_als_ra.py <data_dir> <studies.pkl>
Validation preprocessing identical to validate_234297.py; similarity identical to similarity_specificity.py.
"""
import sys, gzip, pickle
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

DD, PKL = sys.argv[1:3]
S = pickle.load(open(PKL, "rb"))
genes = np.array(next(iter(S.values()))[0].index)
MARK = {"neut": ["FCGR3B", "CSF3R", "CXCR2", "FPR1", "S100A12", "CMTM2", "MME", "FFAR2"],
        "lymph": ["CD3E", "CD3D", "CD2", "CD247", "LCK", "CD79A", "MS4A1", "CD19", "CD8A", "IL7R"],
        "mono": ["CD14", "LYZ", "CSF1R", "FCN1", "VCAN"]}
allmark = set(sum(MARK.values(), []))

# ---- load validation cohort (same as validate_234297.py)
emap = {}
for gpl in ("GPL570", "GPL6947", "GPL10558"):
    with gzip.open(f"{DD}/{gpl}.annot.gz", "rt", errors="ignore") as f:
        lines = [l for l in f if not l.startswith(("!", "#", "^"))]
    hdr = lines[0].rstrip("\n").split("\t"); si, gi = hdr.index("Gene symbol"), hdr.index("Gene ID")
    for l in lines[1:]:
        p = l.rstrip("\n").split("\t")
        if len(p) > max(si, gi) and p[gi] and "///" not in p[gi] and p[si] and "///" not in p[si]:
            emap.setdefault(p[gi], p[si])
C = pd.read_csv(f"{DD}/val/GSE234297_gene_raw_counts.txt.gz", sep="\t", index_col=0); C.index = C.index.astype(str)
with gzip.open(f"{DD}/val/GSE234297_series_matrix.txt.gz", "rt") as f:
    lines = f.readlines()
titles = [x.strip('"\n').split("_")[-1] for x in next(l for l in lines if l.startswith("!Sample_title")).split("\t")[1:]]
chars = [l.rstrip("\n").split("\t")[1:] for l in lines if l.startswith("!Sample_characteristics_ch1")]
state = [x.strip('"') for x in next(c for c in chars if "disease state" in c[0])]
lab = dict(zip(titles, [1 if "sALS" in s else 0 for s in state]))
C = C[[c for c in C.columns if c in lab]]; yv = np.array([lab[c] for c in C.columns])
lib = C.sum(0)
keep = (C.div(lib, axis=1) * 1e6 > 1).sum(1) >= 0.2 * C.shape[1]
L = np.log2(C[keep].div(lib, axis=1) * 1e6 + 1)
L.index = [emap.get(i, "") for i in L.index]; L = L[L.index != ""]; L = L.groupby(level=0).mean()
common = [g for g in genes if g in L.index]
print(f"validation: ALS {yv.sum()} / CTL {(1-yv).sum()}; project genes present {len(common)}/{len(genes)}")
Xv = L.loc[common].T.values.astype(float)

# ---- same statistics as similarity_specificity.py
def prep(X, y, correct, gl):
    c = X[y == 0]; Z = (X - c.mean(0)) / np.maximum(c.std(0), 0.1)
    if correct:
        gi = {g: i for i, g in enumerate(gl)}
        St = (X - X.mean(0)) / np.maximum(X.std(0), 1e-6)
        sc = np.column_stack([St[:, [gi[g] for g in m if g in gi]].mean(1) for m in MARK.values()])
        A = np.column_stack([np.ones(len(X)), sc]); beta, *_ = np.linalg.lstsq(A, Z, rcond=None)
        Z = Z - A[:, 1:] @ beta[1:]
    return Z

def tstat(Z, y):
    return np.nan_to_num(stats.ttest_ind(Z[y == 1], Z[y == 0], equal_var=False)[0])

cg = np.array(common); nm = np.array([g not in allmark for g in cg])
def study_t(gse, correct):
    df, y, _ = S[gse]; X = df.loc[common].T.values.astype(float)
    return tstat(prep(X, y, correct, common), y)

out = {}
for correct in (False, True):
    tag = "cell-corrected" if correct else "raw"
    tv = tstat(prep(Xv, yv, correct, common), yv)
    ref = {k: study_t(g, correct) for k, g in [("RA", "GSE93272"), ("AD-1", "GSE63060"), ("AD-2", "GSE63061"), ("PD", "GSE99039"),
                                                 ("SLE", "GSE61635"), ("ALS-discovery-1", "GSE112676"), ("ALS-discovery-2", "GSE112680")]}
    rho = {k: stats.spearmanr(tv[nm], v[nm])[0] for k, v in ref.items()}
    rng = np.random.default_rng(0)
    null = []
    for _ in range(1000):
        yp = rng.permutation(yv)
        null.append(stats.spearmanr(tstat(prep(Xv, yp, correct, common), yp)[nm], ref["RA"][nm])[0])
    null = np.array(null); p = (1 + np.sum(null >= rho["RA"])) / 1001
    print(f"\n### {tag}")
    print(f"  [1/4] rho(ALS-independent, RA) = {rho['RA']:.3f}; permutation null mean {null.mean():.3f}, 95th pct {np.percentile(null,95):.3f}; p = {p:.4f}")
    if not correct:
        # criterion 2
        dfr, yr, _ = S["GSE93272"]; Zr = prep(dfr.loc[common].T.values.astype(float), yr, False, common)
        pr = stats.ttest_ind(Zr[yr == 1], Zr[yr == 0], equal_var=False)[1]; qr = multipletests(np.nan_to_num(pr, nan=1), method="fdr_bh")[1]
        Zv = prep(Xv, yv, False, common); pv = np.nan_to_num(stats.ttest_ind(Zv[yv == 1], Zv[yv == 0], equal_var=False)[1], nan=1)
        sel = nm & (qr < .05) & (pv < .05)
        same = int(np.sum(np.sign(ref["RA"][sel]) == np.sign(tv[sel]))); opp = int(sel.sum() - same)
        print(f"  [2] genes sig in RA (q<.05) & independent ALS (p<.05): {sel.sum()}; same direction {same}, opposite {opp}; "
              f"binomial p = {stats.binomtest(same, same+opp, .5, alternative='greater').pvalue:.2e}")
    print("  [3] rho with: " + ", ".join(f"{k} {v:+.3f}" for k, v in rho.items()))
    print(f"      specificity RA > AD-1, AD-2, PD: {all(rho['RA'] > rho[k] for k in ('AD-1','AD-2','PD'))}")
    out[tag] = {"rho": rho, "p": p, "null": null}
pickle.dump(out, open("out/validate_als_ra.pkl", "wb"))
