"""PRE-REGISTERED validation in GSE234297 (Australia, whole-blood RNA-seq, 96 sALS / 48 controls)
of the LY96 and cross-disease transfer findings (exploratory analyses; criteria fixed before looking at the data):
 1 MAIN: LY96 higher in ALS (one-sided Mann-Whitney p<0.05, cell-adjusted)
 2 LY96 AUC vs 1000 random single genes: empirical p<0.05
 3 RA+SLE transfer model (N=200, C=0.1, unchanged) AUC>0.5 and random-gene null p<0.05
 4 secondary: TLR4-MD2-TRIF-TBK1 6-gene axis AUC>0.5
Usage: python3 -I validate_234297.py <data_dir> <studies.pkl> <path/to/transfer.py>"""
import sys, gzip, re, json, numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
DD, PKL, TPY = sys.argv[1:4]
# Entrez -> symbol from the three platform annotations used for the microarray data
emap = {}
for gpl in ("GPL570", "GPL6947", "GPL10558"):
    with gzip.open(f"{DD}/{gpl}.annot.gz", "rt", errors="ignore") as f:
        lines = [l for l in f if not l.startswith(("!", "#", "^"))]
    hdr = lines[0].rstrip("\n").split("\t"); si, gi = hdr.index("Gene symbol"), hdr.index("Gene ID")
    for l in lines[1:]:
        p = l.rstrip("\n").split("\t")
        if len(p) > max(si, gi) and p[gi] and "///" not in p[gi] and p[si] and "///" not in p[si]:
            emap.setdefault(p[gi], p[si])
C = pd.read_csv(f"{DD}/val/GSE234297_gene_raw_counts.txt.gz", sep="\t", index_col=0)
C.index = C.index.astype(str)
with gzip.open(f"{DD}/val/GSE234297_series_matrix.txt.gz", "rt") as f:
    meta = {l.split("\t")[0]: [x.strip('"\n') for x in l.split("\t")[1:]] for l in f if l.startswith("!Sample_")}
titles = [t.split("_")[-1] for t in meta["!Sample_title"]]
with gzip.open(f"{DD}/val/GSE234297_series_matrix.txt.gz", "rt") as f:
    chars = [l.rstrip("\n").split("\t")[1:] for l in f if l.startswith("!Sample_characteristics_ch1")]
state = [x.strip('"') for x in next(c for c in chars if "disease state" in c[0])]
lab = dict(zip(titles, [1 if "sALS" in s else 0 for s in state]))
C = C[[c for c in C.columns if c in lab]]
y = np.array([lab[c] for c in C.columns])
print("samples:", C.shape[1], "ALS", y.sum(), "CTL", (1 - y).sum())
lib = C.sum(0)
keep = (C.div(lib, axis=1) * 1e6 > 1).sum(1) >= 0.2 * C.shape[1]   # expressed in >=20% samples
L = np.log2(C[keep].div(lib, axis=1) * 1e6 + 1)
L.index = [emap.get(i, "") for i in L.index]
L = L[L.index != ""]; L = L.groupby(level=0).mean()
print("genes with symbol:", L.shape[0])

# reuse transfer.py machinery (same prep, markers, training) -> identical preprocessing
src_code = open(TPY).read().split("DIRS = {")[0]
sys.argv = ["transfer.py", PKL]; g = {"__name__": "x"}; exec(src_code, g)
genes = list(g["genes"]); gidx = g["gidx"]
X = np.full((len(y), len(genes)), np.nan)
common = [x for x in genes if x in L.index]
print("project genes present in validation:", len(common), "/", len(genes))
X[:, [gidx[x] for x in common]] = L.loc[common].T.values
miss = np.isnan(X).all(0)
def prep(X, adjust):
    Z = (X - np.nanmean(X, 0)) / np.maximum(np.nanstd(X, 0), 0.1); Z = np.nan_to_num(Z)
    if adjust:
        S = np.column_stack([np.ones(len(Z))] + [Z[:, [i for i in g["MK"][k] if not miss[i]]].mean(1) for k in g["MK"]])
        R = Z - S @ np.linalg.lstsq(S, Z, rcond=None)[0]; Z = R / np.maximum(R.std(0), 0.1); Z[:, miss] = 0
    return Z
res = {}
for adjust in (True, False):
    Z = prep(X, adjust); tag = "cell-adjusted" if adjust else "raw"; r = {}
    ly = Z[:, gidx["LY96"]]
    r["1_LY96_MWU_p_onesided"] = stats.mannwhitneyu(ly[y == 1], ly[y == 0], alternative="greater").pvalue
    r["LY96_AUC"] = roc_auc_score(y, ly)
    pool = [i for i in g["nonmarker"] if not miss[i]]
    rnd = np.random.default_rng(0).choice(pool, 1000, replace=False)
    nullA = np.array([roc_auc_score(y, Z[:, i]) for i in rnd]); r["2_LY96_emp_p"] = (1 + (nullA >= r["LY96_AUC"]).sum()) / 1001
    ax = [gidx[x] for x in ["TLR4", "LY96", "TICAM1", "TICAM2", "TBK1", "IRF3", "TRAF3"] if x in gidx and not miss[gidx[x]]]
    r["4_axis_AUC"] = roc_auc_score(y, Z[:, ax].mean(1)); r["axis_n"] = len(ax)
    # 3: transfer model trained on RA+SLE in the microarray data (same prep flag), applied unchanged
    D = g["prep"](adjust); src = ["GSE93272", "GSE61635"]
    cols, _ = g["source_genes"](D, src, 200); m = g["train"](D, src, cols)
    r["3_transfer_AUC"] = roc_auc_score(y, m.decision_function(Z[:, cols])); r["transfer_genes_missing"] = int(miss[cols].sum())
    rc = [np.random.default_rng(1000 + j).choice(g["nonmarker"], 200, replace=False) for j in range(200)]
    nt = np.array([roc_auc_score(y, g["train"](D, src, c).decision_function(Z[:, c])) for c in rc])
    r["3_transfer_emp_p"] = (1 + (nt >= r["3_transfer_AUC"]).sum()) / 201; r["transfer_random_mean"] = nt.mean()
    # descriptive: other genes of interest
    r["genes_t"] = {k: float(stats.ttest_ind(Z[y == 1, gidx[k]], Z[y == 0, gidx[k]], equal_var=False)[0]) for k in ["LY96", "TBK1", "BRI3", "C9orf72", "CASP1", "TLR4"] if k in gidx and not miss[gidx[k]]}
    res[tag] = r
    print(f"\n### {tag}"); [print(f"  {k}: {v if isinstance(v, (dict, int)) else round(v, 4)}") for k, v in r.items()]
json.dump(res, open("validate_234297.json", "w"), indent=1, default=float)
