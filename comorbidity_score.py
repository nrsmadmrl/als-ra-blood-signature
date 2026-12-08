"""Shared ALS-RA signature score ("comorbidity-like" molecular score) per person.
Usage: python3 -I comorbidity_score.py <data_dir> <studies.pkl> <meta.pkl> <out_dir>

Pre-specified design (fixed before running):
  Signature  : 100 up + 100 down genes with the largest shared score s = min(|t_ALS|,|t_RA|) (same sign),
               cell-type marker genes excluded. Genes are always chosen WITHOUT the samples being scored:
               ALS-1 scored with genes from ALS-2 + RA, ALS-2 with ALS-1 + RA, RA by 2-fold split of PEOPLE,
               all other cohorts with genes from all ALS + all RA.
  Score      : mean z(up genes) - mean z(down genes); z = relative to the controls of the same study.
  Part A     : patients vs. controls in every cohort (AUC, Cohen d, % patients above the controls' 95th pct),
               null = 1000 random 200-gene sets (empirical p).
  Part B     : grading within patients (no labels used to choose genes):
               B1 RA disease activity (DAS28-CRP, CDAI): first sample per person + within-person change.
               B2 ALS survival (Cox, adjusted for age at onset, sex, site of onset); also an RA-only signature
                  (genes chosen from RA data alone, so ALS data are never used to build it).
  Sensitivity: cell-composition adjusted z (marker-score regression, as in the main analysis).
"""
import sys, gzip, pickle, warnings
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from lifelines import CoxPHFitter
warnings.filterwarnings("ignore")

DD, PKL, META, OUT = sys.argv[1:5]
S = pickle.load(open(PKL, "rb")); M = pickle.load(open(META, "rb"))
genes = np.array(next(iter(S.values()))[0].index)
MARK = {"neut": ["FCGR3B", "CSF3R", "CXCR2", "FPR1", "S100A12", "CMTM2", "MME", "FFAR2"],
        "lymph": ["CD3E", "CD3D", "CD2", "CD247", "LCK", "CD79A", "MS4A1", "CD19", "CD8A", "IL7R"],
        "mono": ["CD14", "LYZ", "CSF1R", "FCN1", "VCAN"]}
allmark = set(sum(MARK.values(), []))
NUP = NDN = 100
rng = np.random.default_rng(0)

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

# ---- independent cohort (identical preprocessing to validate_als_ra.py)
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
lib = C.sum(0); keepg = (C.div(lib, axis=1) * 1e6 > 1).sum(1) >= 0.2 * C.shape[1]
L = np.log2(C[keepg].div(lib, axis=1) * 1e6 + 1)
L.index = [emap.get(i, "") for i in L.index]; L = L[L.index != ""]; L = L.groupby(level=0).mean()
val_genes = [g for g in genes if g in L.index]
print(f"independent ALS cohort: {yv.sum()} ALS / {(1-yv).sum()} controls; {len(val_genes)} genes")

def signature(t_als, t_ra, gl):
    gl = np.asarray(gl); ok = ~np.isin(gl, list(allmark))
    up = np.where(ok & (t_als > 0) & (t_ra > 0), np.minimum(t_als, t_ra), 0)
    dn = np.where(ok & (t_als < 0) & (t_ra < 0), np.minimum(-t_als, -t_ra), 0)
    return gl[np.argsort(-up)[:NUP]], gl[np.argsort(-dn)[:NDN]]

def single(t, gl):
    gl = np.asarray(gl); ok = ~np.isin(gl, list(allmark))
    return gl[np.argsort(-np.where(ok, t, -np.inf))[:NUP]], gl[np.argsort(np.where(ok, t, np.inf))[:NDN]]

def score(Z, gl, up, dn):
    gi = {g: i for i, g in enumerate(gl)}
    return Z[:, [gi[g] for g in up if g in gi]].mean(1) - Z[:, [gi[g] for g in dn if g in gi]].mean(1)

def cohort(gse, gl, correct):
    df, y, _ = S[gse]; X = df.loc[gl].T.values.astype(float)
    return prep(X, y, correct, list(gl)), y

def summarize(sc, y, Z, gl, nnull=1000):
    auc = roc_auc_score(y, sc)
    d = (sc[y == 1].mean() - sc[y == 0].mean()) / np.sqrt((sc[y == 1].var(ddof=1) + sc[y == 0].var(ddof=1)) / 2)
    hi = np.mean(sc[y == 1] > np.percentile(sc[y == 0], 95))
    p_mw = stats.mannwhitneyu(sc[y == 1], sc[y == 0], alternative="greater").pvalue
    gl = np.asarray(gl); cand = np.where(~np.isin(gl, list(allmark)))[0]
    null = []
    for _ in range(nnull):
        idx = rng.choice(cand, NUP + NDN, replace=False)
        null.append(roc_auc_score(y, Z[:, idx[:NUP]].mean(1) - Z[:, idx[NUP:]].mean(1)))
    null = np.array(null)
    return dict(n=f"{y.sum()}/{(y==0).sum()}", AUC=auc, d=d, hi95=hi, p_mw=p_mw,
                null_AUC95=np.percentile(null, 95), p_null=(1 + np.sum(null >= auc)) / (1 + nnull))

RA_ids = np.array([M["GSE93272"][g]["individual id"] for g in S["GSE93272"][0].columns])
results = {}
for correct in (False, True):
    tag = "cell-adjusted" if correct else "raw"
    print(f"\n######## {tag}")
    Zs = {g: cohort(g, genes, correct) for g in S}
    T = {g: tstat(*Zs[g]) for g in S}
    def t_pool(gses, masks=None):
        Zl, yl = [], []
        for i, g in enumerate(gses):
            Z, y = Zs[g]
            if masks is not None: Z, y = Z[masks[i]], y[masks[i]]
            Zl.append(Z); yl.append(y)
        return tstat(np.concatenate(Zl), np.concatenate(yl))
    tALS = t_pool(["GSE112676", "GSE112680"]); tRA = T["GSE93272"]
    rows, scores = [], {}
    # ALS discovery cohorts, cross-fitted
    for g, other in (("GSE112676", "GSE112680"), ("GSE112680", "GSE112676")):
        up, dn = signature(T[other], tRA, genes); Z, y = Zs[g]
        sc = score(Z, genes, up, dn); scores[g] = sc
        rows.append({"cohort": f"ALS discovery {g} (genes: {other}+RA)", **summarize(sc, y, Z, genes)})
    # RA, 2-fold split by person
    ZR, yR = Zs["GSE93272"]; people = np.unique(RA_ids); prng = np.random.default_rng(1)
    fold = dict(zip(people, prng.permutation(np.arange(len(people)) % 2)))
    f = np.array([fold[p] for p in RA_ids]); scR = np.zeros(len(yR))
    for k in (0, 1):
        tr = f != k
        tRAk = tstat(ZR[tr], yR[tr]); up, dn = signature(tALS, tRAk, genes)
        scR[~tr] = score(ZR[~tr], genes, up, dn)
    scores["GSE93272"] = scR
    rows.append({"cohort": "RA GSE93272 (2-fold by person)", **summarize(scR, yR, ZR, genes)})
    # all other cohorts: genes from all ALS + all RA
    UP, DN = signature(tALS, tRA, genes)
    if not correct:
        print("signature up:", ", ".join(UP[:30]), "..."); print("signature down:", ", ".join(DN[:30]), "...")
        pickle.dump({"up": list(UP), "down": list(DN)}, open(f"{OUT}/shared_signature_genes.pkl", "wb"))
    for g, name in (("GSE61635", "SLE whole blood"), ("GSE50772", "SLE PBMC"), ("GSE113469", "Celiac PBMC"),
                    ("GSE63060", "AD-1"), ("GSE63061", "AD-2"), ("GSE99039", "PD")):
        Z, y = Zs[g]; sc = score(Z, genes, UP, DN); scores[g] = sc
        rows.append({"cohort": f"{name} {g}", **summarize(sc, y, Z, genes)})
    Xv = L.loc[val_genes].T.values.astype(float); Zv = prep(Xv, yv, correct, val_genes)
    scv = score(Zv, val_genes, UP, DN); scores["GSE234297"] = scv
    rows.append({"cohort": "ALS independent GSE234297", **summarize(scv, yv, Zv, val_genes)})
    R = pd.DataFrame(rows); pd.set_option("display.width", 200)
    print(R.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    up_in = sum(g in val_genes for g in UP); dn_in = sum(g in val_genes for g in DN)
    print(f"(independent cohort uses {up_in}/{NUP} up and {dn_in}/{NDN} down genes)")

    # ---- B1: RA disease activity
    md = pd.DataFrame([M["GSE93272"][g] for g in S["GSE93272"][0].columns])
    md["score"] = scR; md["y"] = yR
    md["score_full"] = score(ZR, genes, UP, DN)
    upA, dnA = single(tALS, genes); md["score_ALSonly"] = score(ZR, genes, upA, dnA)
    for c in ("crp.das28", "cdai", "crp"):
        md[c] = pd.to_numeric(md[c], errors="coerce")
    pat = md[md.y == 1].copy()
    pat["visit"] = pat.groupby("individual id").cumcount()
    first = pat[pat.visit == 0]
    print(f"\nB1 RA disease activity (patients: {len(pat)} samples, {pat['individual id'].nunique()} people)")
    b1 = {}
    for sc_col, label in (("score", "shared (cross-fitted)"), ("score_ALSonly", "ALS-only signature")):
        for c in ("crp.das28", "cdai"):
            d = first[[sc_col, c]].dropna(); r, p = stats.spearmanr(d[sc_col], d[c])
            # within-person change between consecutive visits
            dd = pat[["individual id", sc_col, c]].dropna().copy()
            dd["ds"] = dd.groupby("individual id")[sc_col].diff(); dd["dc"] = dd.groupby("individual id")[c].diff()
            dd = dd.dropna(); r2, p2 = stats.spearmanr(dd["ds"], dd["dc"])
            print(f"  {label:22s} vs {c:9s}: first visit rho={r:+.3f} p={p:.3g} (n={len(d)}); "
                  f"within-person change rho={r2:+.3f} p={p2:.3g} (n={len(dd)} visit pairs)")
            b1[(label, c)] = (r, p, len(d), r2, p2, len(dd))
    # random-gene null for the first-visit DAS28 correlation of the shared score
    d = first[["crp.das28"]].copy(); idx_first = first.index.values; Zf = ZR[idx_first]
    ok = d["crp.das28"].notna().values; cand = np.where(~np.isin(genes, list(allmark)))[0]
    null = []
    for _ in range(1000):
        ii = rng.choice(cand, NUP + NDN, replace=False)
        s0 = Zf[:, ii[:NUP]].mean(1) - Zf[:, ii[NUP:]].mean(1)
        null.append(stats.spearmanr(s0[ok], d["crp.das28"].values[ok])[0])
    null = np.array(null); r_obs = b1[("shared (cross-fitted)", "crp.das28")][0]
    p_null_das = (1 + np.sum(np.abs(null) >= abs(r_obs))) / 1001
    print(f"  random-gene null for first-visit DAS28 rho: 95th pct |rho| {np.percentile(np.abs(null),95):.3f}; p_null={p_null_das:.3f}")

    # ---- B2: ALS survival
    print("\nB2 ALS survival (Cox; per SD of score; adjusted for age at onset, sex, site of onset)")
    surv = []
    upRA, dnRA = single(tRA, genes)
    for g in ("GSE112676", "GSE112680"):
        Z, y = Zs[g]; cols = S[g][0].columns
        m = pd.DataFrame([M[g][c] for c in cols]); m["shared"] = scores[g]; m["RAonly"] = score(Z, genes, upRA, dnRA)
        m["y"] = y; m["cohort"] = g; surv.append(m[m.y == 1])
    sv = pd.concat(surv)
    sv["T"] = pd.to_numeric(sv["survival_yr"], errors="coerce"); sv["E"] = 1 - pd.to_numeric(sv["censored"], errors="coerce")
    sv["age"] = pd.to_numeric(sv["age_onset"], errors="coerce"); sv["male"] = (sv["sex"].str.lower() == "m").astype(int)
    sv["bulbar"] = (sv["site_onset"].str.lower() == "b").astype(int)
    sv = sv.dropna(subset=["T", "E", "age"]); sv = sv[sv["T"] > 0]
    print(f"  {len(sv)} ALS patients with survival; {int(sv.E.sum())} deaths; site values {sv.site_onset.value_counts().to_dict()}")
    b2 = {}
    for col in ("shared", "RAonly"):
        for scope in ("GSE112676", "GSE112680", "pooled"):
            d = sv if scope == "pooled" else sv[sv.cohort == scope]
            d = d.assign(z=(d[col] - d[col].mean()) / d[col].std())
            covs = ["z", "age", "male", "bulbar"] + (["cohort"] if scope == "pooled" else [])
            cph = CoxPHFitter()
            if scope == "pooled":
                cph.fit(d[covs + ["T", "E"]], "T", "E", strata=["cohort"])
            else:
                cph.fit(d[covs + ["T", "E"]], "T", "E")
            hr = cph.hazard_ratios_["z"]; ci = np.exp(cph.confidence_intervals_.loc["z"].values); p = cph.summary.loc["z", "p"]
            print(f"  {col:7s} {scope:10s}: HR={hr:.2f} ({ci[0]:.2f}-{ci[1]:.2f}) p={p:.3g} n={len(d)}")
            b2[(col, scope)] = (hr, ci[0], ci[1], p, len(d))
    # random-gene null for the pooled shared-score HR
    nullhr = []
    Zall = {g: Zs[g][0][Zs[g][1] == 1] for g in ("GSE112676", "GSE112680")}
    keepidx = {g: np.isin(S[g][0].columns[Zs[g][1] == 1], sv.index if False else S[g][0].columns) for g in Zall}
    sv_order = []
    for _ in range(200):
        ii = rng.choice(cand, NUP + NDN, replace=False); vals = []
        for g in ("GSE112676", "GSE112680"):
            vals.append(Zall[g][:, ii[:NUP]].mean(1) - Zall[g][:, ii[NUP:]].mean(1))
        allv = pd.concat([pd.Series(v) for v in vals], ignore_index=True)
        full = pd.concat(surv, ignore_index=True).assign(r=allv.values)
        full["T"] = pd.to_numeric(full["survival_yr"], errors="coerce"); full["E"] = 1 - pd.to_numeric(full["censored"], errors="coerce")
        full["age"] = pd.to_numeric(full["age_onset"], errors="coerce"); full["male"] = (full["sex"].str.lower() == "m").astype(int)
        full["bulbar"] = (full["site_onset"].str.lower() == "b").astype(int)
        full = full.dropna(subset=["T", "E", "age"]); full = full[full["T"] > 0]
        full["z"] = (full.r - full.r.mean()) / full.r.std()
        c = CoxPHFitter().fit(full[["z", "age", "male", "bulbar", "cohort", "T", "E"]], "T", "E", strata=["cohort"])
        nullhr.append(np.log(c.hazard_ratios_["z"]))
    nullhr = np.array(nullhr); obs = np.log(b2[("shared", "pooled")][0])
    p_null_hr = (1 + np.sum(np.abs(nullhr) >= abs(obs))) / 201
    print(f"  random-gene null (pooled, 200 sets): 95th pct |logHR| {np.percentile(np.abs(nullhr),95):.3f}; observed {obs:+.3f}; p_null={p_null_hr:.3f}")
    results[tag] = {"A": R, "B1": b1, "p_null_das": p_null_das, "B2": b2, "p_null_hr": p_null_hr, "scores": scores}
pickle.dump(results, open(f"{OUT}/comorbidity_score.pkl", "wb"))
