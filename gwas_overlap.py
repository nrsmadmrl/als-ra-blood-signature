"""GWAS bridge: are genetic risk genes (GWAS Catalog) over-represented in the shared ALS-RA blood signature?
Usage: python3 -I gwas_overlap.py <studies.pkl> <GWAS_Catalog_2023.txt (Enrichr library)> <out_dir>

Gene-level statistics are the same as in the main analysis (control-referenced z, Welch t, BH-FDR).
Shared score s_g = min(|t_ALS|, |t_RA|) if signs agree, else 0.
Tests per GWAS trait (genes mapped by the GWAS Catalog, restricted to the 11,985 measured genes):
  1. Hypergeometric: GWAS genes among the top-500 shared genes.
  2. Mann-Whitney: shared score of GWAS genes vs. all other genes.
  3. Empirical null: the same statistic for every GWAS Catalog trait with >=15 measured genes
     (asks: is this disease more enriched than an arbitrary trait?).
"""
import sys, pickle, re
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

PKL, LIB, OUT = sys.argv[1:4]
S = pickle.load(open(PKL, "rb"))
genes = np.array(next(iter(S.values()))[0].index)
MARK = ["FCGR3B", "CSF3R", "CXCR2", "FPR1", "S100A12", "CMTM2", "MME", "FFAR2", "CD3E", "CD3D", "CD2", "CD247", "LCK",
        "CD79A", "MS4A1", "CD19", "CD8A", "IL7R", "CD14", "LYZ", "CSF1R", "FCN1", "VCAN"]

def disease_t(tasks):
    zs, ys = [], []
    for gse, (df, y, task) in S.items():
        if task not in tasks: continue
        X = df.T.values; c = X[y == 0]
        zs.append((X - c.mean(0)) / np.maximum(c.std(0), 0.1)); ys.append(y)
    X, y = np.concatenate(zs), np.concatenate(ys)
    t, p = stats.ttest_ind(X[y == 1], X[y == 0], equal_var=False)
    return np.nan_to_num(t), multipletests(np.nan_to_num(p, nan=1), method="fdr_bh")[1]

T = {d: disease_t({d}) for d in ("ALS", "RA", "SLE")}
tA, qA = T["ALS"]; tR, qR = T["RA"]; tS, qS = T["SLE"]
keep = ~np.isin(genes, MARK)
same = np.sign(tA) == np.sign(tR)
s = np.where(same, np.minimum(np.abs(tA), np.abs(tR)), 0.0)
s[~keep] = 0
sig_shared = same & (qA < .05) & (qR < .05) & keep
top = np.zeros(len(genes), bool); top[np.argsort(-s)[:500]] = True
print(f"genes {len(genes)}; ALS-RA shared (q<.05, same sign) {sig_shared.sum()}; top-500 cut-off s >= {np.sort(s)[-500]:.2f}")

# ---- GWAS Catalog gene sets
lib = {}
for line in open(LIB, encoding="utf-8"):
    p = line.rstrip("\n").split("\t")
    lib[p[0]] = {g.split(",")[0] for g in p[2:] if g}
gset = set(genes)
def union(regex):
    names = [k for k in lib if re.fullmatch(regex, k)]
    return names, set().union(*[lib[k] for k in names]) & gset

TRAITS = {
    "ALS": r"Amyotrophic Lateral Sclerosis( \(Sporadic\)| \(Age Of Onset\))?",
    "RA": r"Rheumatoid Arthritis( \(ACPA-positive\)| \(ACPA-negative\)| \(Rheumatoid Factor And/Or Anti-Cyclic Citrullinated Peptide Seropositive\))?",
    "SLE": r"Systemic Lupus Erythematosus",
    "AD": r"Alzheimer's Disease( \(Late Onset\))?|Late-onset Alzheimer's Disease",
    "PD": r"Parkinson's Disease",
}
sets = {}
for k, rx in TRAITS.items():
    names, gs = union(rx); sets[k] = gs
    print(f"GWAS {k}: {len(gs)} measured genes from {names}")
sets["ALS&RA (both)"] = sets["ALS"] & sets["RA"]
sets["ALS|RA (either)"] = sets["ALS"] | sets["RA"]
# Li et al. 2021 BMC Med: loci shared between ALS and autoimmune diseases (cross-trait GWAS)
sets["Li2021 ALS-autoimmune"] = {"GPX3", "C9orf72", "G2E3", "SCFD1", "GGNBP2", "TRIP11", "ATXN3", "SLC9A8", "DENND6B", "ANO5",
                                 "TNIP1", "MOB3B", "SARM1", "UNC13A", "ZNF184", "ATXN2"} & gset

def stat(gs):
    m = np.isin(genes, list(gs)) & keep
    k, n, K, N = int((m & top).sum()), int(m.sum()), int(top.sum()), int(keep.sum())
    fold = (k / n) / (K / N) if n else np.nan
    p_hyp = stats.hypergeom.sf(k - 1, N, K, n) if n else np.nan
    p_mw = stats.mannwhitneyu(s[m], s[keep & ~m], alternative="greater").pvalue if n > 2 else np.nan
    sig = int((m & sig_shared).sum())
    return dict(n=n, top500=k, expected=round(n * K / N, 1), fold=fold, p_hyper=p_hyp, shared_sig=sig,
                shared_frac=sig / n if n else np.nan, bg_frac=sig_shared.sum() / keep.sum(),
                median_s=np.median(s[m]) if n else np.nan, p_mw=p_mw, genes_top=sorted(genes[m & top]))

# empirical null over all GWAS Catalog traits with >=15 measured genes
allstats = {}
for k, gs in lib.items():
    gs = gs & gset
    if len(gs) >= 15:
        m = np.isin(genes, list(gs)) & keep
        allstats[k] = (np.median(s[m]), (m & top).sum() / m.sum())
null_med = np.array([v[0] for v in allstats.values()]); null_frac = np.array([v[1] for v in allstats.values()])
print(f"\nempirical null: {len(allstats)} GWAS Catalog traits with >=15 measured genes")

rows = []
for k, gs in sets.items():
    r = stat(gs)
    m = np.isin(genes, list(gs)) & keep
    r["emp_p_median"] = (1 + np.sum(null_med >= r["median_s"])) / (1 + len(null_med))
    r["emp_p_top"] = (1 + np.sum(null_frac >= (r["top500"] / max(r["n"], 1)))) / (1 + len(null_frac))
    rows.append({"set": k, **r})
R = pd.DataFrame(rows)
pd.set_option("display.width", 220)
print(R[["set", "n", "top500", "expected", "fold", "p_hyper", "shared_sig", "shared_frac", "bg_frac", "median_s", "p_mw", "emp_p_median", "emp_p_top"]]
      .to_string(float_format=lambda x: f"{x:.3g}"))
for r in rows:
    print(f"  {r['set']} genes in top-500: {', '.join(r['genes_top']) or '-'}")

# immune-related traits as a harder reference (immune GWAS genes are often immune-expressed)
imm = [k for k in allstats if re.search(r"lupus|rheumatoid|crohn|colitis|inflammatory bowel|psoria|multiple sclerosis|type 1 diabetes|celiac|"
                                      r"ankylosing|sj.gren|systemic sclerosis|autoimmune|thyroid", k, re.I)]
print(f"\nimmune-disease traits in null: {len(imm)}; their median s: median {np.median([allstats[k][0] for k in imm]):.3f}; "
      f"all traits median {np.median(null_med):.3f}")
for k in ("RA", "ALS", "SLE"):
    v = R.loc[R.set == k, "median_s"].item()
    print(f"  {k}: median s {v:.3f}; rank among immune traits: {1 + sum(allstats[i][0] > v for i in imm)}/{len(imm)}")

# per-gene table for ALS/RA GWAS genes that are significantly shared
print("\nGWAS genes (ALS or RA) significantly shared in blood (q<.05 both, same sign), strongest 25:")
m = np.isin(genes, list(sets["ALS|RA (either)"])) & sig_shared
for i in np.argsort(-s * m)[:min(25, m.sum())]:
    src = "+".join(k for k in ("ALS", "RA") if genes[i] in sets[k])
    print(f"  {genes[i]:10s} GWAS:{src:6s} t_ALS={tA[i]:+6.1f} t_RA={tR[i]:+6.1f} t_SLE={tS[i]:+6.1f}")
print("\nLi 2021 ALS-autoimmune shared-locus genes:")
for g in sorted(sets["Li2021 ALS-autoimmune"]):
    i = np.where(genes == g)[0][0]
    print(f"  {g:8s} t_ALS={tA[i]:+6.1f} (q={qA[i]:.2g}) t_RA={tR[i]:+6.1f} (q={qR[i]:.2g}) shared_sig={sig_shared[i]}")
R.drop(columns="genes_top").to_csv(f"{OUT}/gwas_overlap.csv", index=False)
pickle.dump({"R": R, "allstats": allstats, "s": s, "genes": genes}, open(f"{OUT}/gwas_overlap.pkl", "wb"))
