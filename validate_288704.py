"""PRE-REGISTERED test 2 (criteria fixed in writing before the data were downloaded): does the ALS-RA similarity replicate in a second
independent ALS cohort (GSE288704, Italy, PBMC RNA-seq, 47 sALS / 19 controls)?
Usage: python3 -I validate_288704.py <val2_dir> <studies.pkl> <shared_signature_genes.pkl> <out_dir>
Statistics identical to validate_als_ra.py (criteria 1,3,4) and comorbidity_score.py (criterion 2).
"""
import sys, gzip, pickle
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

VD, PKL, SIG, OUT = sys.argv[1:5]
S = pickle.load(open(PKL, "rb")); SG = pickle.load(open(SIG, "rb"))
genes = np.array(next(iter(S.values()))[0].index)
MARK = {"neut": ["FCGR3B", "CSF3R", "CXCR2", "FPR1", "S100A12", "CMTM2", "MME", "FFAR2"],
        "lymph": ["CD3E", "CD3D", "CD2", "CD247", "LCK", "CD79A", "MS4A1", "CD19", "CD8A", "IL7R"],
        "mono": ["CD14", "LYZ", "CSF1R", "FCN1", "VCAN"]}
allmark = set(sum(MARK.values(), []))
rng = np.random.default_rng(0)

# ---- Ensembl -> symbol (NCBI gene_info)
ens = {}
gi = pd.read_csv(f"{VD}/Homo_sapiens.gene_info.gz", sep="\t", usecols=["Symbol", "dbXrefs"])
for sym, x in zip(gi.Symbol, gi.dbXrefs):
    for t in str(x).split("|"):
        if t.startswith("Ensembl:"):
            ens.setdefault(t[8:], sym)

# ---- labels from GEO series matrix (only samples deposited in GEO)
with gzip.open(f"{VD}/GSE288704_series_matrix.txt.gz", "rt") as f:
    lines = f.readlines()
titles = [x.strip('"\n') for x in next(l for l in lines if l.startswith("!Sample_title")).split("\t")[1:]]
geno = [x.strip('"\n') for x in next(l for l in lines if l.startswith("!Sample_characteristics_ch1") and "genotype" in l).split("\t")[1:]]
lab = {t.split(",")[2]: (0 if "Healthy control" in g else 1) for t, g in zip(titles, geno)}
C = pd.read_csv(f"{VD}/GSE288704_All_norm_counts.tsv.gz", sep="\t", index_col=0, decimal=",")
C.columns = [c.replace("COUNTS_", "") for c in C.columns]
dropped = [c for c in C.columns if c not in lab]
C = C[[c for c in C.columns if c in lab]]; yv = np.array([lab[c] for c in C.columns])
print(f"GSE288704: ALS {yv.sum()} / CTL {(1-yv).sum()} (counts columns not in GEO, excluded: {dropped})")
keep = (C > 1).sum(1) >= 0.2 * C.shape[1]
L = np.log2(C[keep] + 1)
L.index = [ens.get(i.split(".")[0], "") for i in L.index]; L = L[L.index != ""]; L = L.groupby(level=0).mean()
common = [g for g in genes if g in L.index]
print(f"project genes present: {len(common)}/{len(genes)}")
Xv = L.loc[common].T.values.astype(float)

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
    Zv = prep(Xv, yv, correct, common); tv = tstat(Zv, yv)
    ref = {k: study_t(g, correct) for k, g in [("RA", "GSE93272"), ("AD-1", "GSE63060"), ("AD-2", "GSE63061"), ("PD", "GSE99039"),
                                                 ("SLE", "GSE61635"), ("SLE-PBMC", "GSE50772"), ("ALS-discovery-1", "GSE112676"),
                                                 ("ALS-discovery-2", "GSE112680")]}
    rho = {k: stats.spearmanr(tv[nm], v[nm])[0] for k, v in ref.items()}
    null = []
    for _ in range(1000):
        yp = rng.permutation(yv)
        null.append(stats.spearmanr(tstat(prep(Xv, yp, correct, common), yp)[nm], ref["RA"][nm])[0])
    null = np.array(null); p = (1 + np.sum(null >= rho["RA"])) / 1001
    print(f"\n### {tag}")
    print(f"  [1/4] rho(ALS-PBMC, RA) = {rho['RA']:.3f}; null mean {null.mean():.3f}, 95th pct {np.percentile(null,95):.3f}; p = {p:.4f}")
    print("  [3] rho with: " + ", ".join(f"{k} {v:+.3f}" for k, v in rho.items()))
    print(f"      specificity RA > AD-1, AD-2, PD: {all(rho['RA'] > rho[k] for k in ('AD-1','AD-2','PD'))}")
    # criterion 2: shared-signature score (genes fixed from discovery ALS + RA)
    gi_ = {g: i for i, g in enumerate(common)}
    up = [gi_[g] for g in SG["up"] if g in gi_]; dn = [gi_[g] for g in SG["down"] if g in gi_]
    sc = Zv[:, up].mean(1) - Zv[:, dn].mean(1); auc = roc_auc_score(yv, sc)
    cand = np.where(nm)[0]; nullA = []
    for _ in range(1000):
        ii = rng.choice(cand, len(up) + len(dn), replace=False)
        nullA.append(roc_auc_score(yv, Zv[:, ii[:len(up)]].mean(1) - Zv[:, ii[len(up):]].mean(1)))
    nullA = np.array(nullA); pA = (1 + np.sum(nullA >= auc)) / 1001
    print(f"  [2] shared score ({len(up)} up / {len(dn)} down genes present): AUC = {auc:.3f}; random-set 95th pct {np.percentile(nullA,95):.3f}; p = {pA:.4f}")
    out[tag] = {"rho": rho, "p": p, "auc": auc, "p_auc": pA}
pickle.dump(out, open(f"{OUT}/validate_288704.pkl", "wb"))
