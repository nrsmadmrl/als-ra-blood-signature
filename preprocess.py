"""Load GEO series matrices, label samples, map probes to genes, keep common genes.
Usage: python3 -I preprocess.py <data_dir> <out_dir>
Output: studies.pkl {gse: (X genes x samples DataFrame, y labels, task)}
        meta.pkl    {gse: {gsm: {characteristic: value}}}  (age/sex etc. for covariate checks)
"""
import sys, gzip, io, pickle, re
import numpy as np
import pandas as pd

data_dir, out_dir = sys.argv[1], sys.argv[2]

STUDIES = {
    # study: (platform, task, characteristic key, case value regex, control value regex)
    "GSE63060": ("GPL6947", "AD", "status", r"^AD$", r"^CTL$"),
    "GSE63061": ("GPL10558", "AD", "status", r"^AD$", r"^CTL$"),
    "GSE99039": ("GPL570", "PD", "disease label", r"^IPD$", r"^CONTROL$"),
    "GSE112676": ("GPL6947", "ALS", "diagnosis", r"^ALS$", r"^CON$"),
    "GSE112680": ("GPL10558", "ALS", "diagnosis", r"^ALS$", r"^CON$"),
    "GSE93272": ("GPL570", "RA", "disease state", r"^RA$|rheumatoid", r"healthy"),
    "GSE61635": ("GPL570", "SLE", "diagnosis", r"systemic lupus", r"healthy"),
    "GSE50772": ("GPL570", "SLE_PBMC", "disease status", r"^SLE$", r"^Control$"),
    "GSE113469": ("GPL10558", "CeD", "disease state", r"celiac", r"healthy"),
}

def read_series(path):
    meta, rows, in_table = {}, [], False
    with gzip.open(path, "rt", errors="replace") as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                in_table = True; continue
            if line.startswith("!series_matrix_table_end"):
                break
            if in_table:
                rows.append(line)
            elif line.startswith("!Sample_characteristics_ch1") or line.startswith("!Sample_geo_accession"):
                key = line.split("\t")[0]
                vals = [v.strip().strip('"') for v in line.rstrip("\n").split("\t")[1:]]
                meta.setdefault(key, []).append(vals)
    df = pd.read_csv(io.StringIO("".join(rows)), sep="\t", index_col=0)
    df.index = df.index.astype(str).str.strip('"')
    gsm = meta["!Sample_geo_accession"][0]
    chars = {}
    for vals in meta.get("!Sample_characteristics_ch1", []):
        for i, v in enumerate(vals):
            if ":" in v:
                k, val = v.split(":", 1)
                chars.setdefault(gsm[i], {})[k.strip().lower()] = val.strip()
    return df, chars

def read_annot(path):
    with gzip.open(path, "rt", errors="replace") as f:
        lines = f.readlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("!platform_table_begin")) + 1
    end = next(i for i, l in enumerate(lines) if l.startswith("!platform_table_end"))
    ann = pd.read_csv(io.StringIO("".join(lines[start:end])), sep="\t", dtype=str)
    ann = ann[["ID", "Gene symbol"]].dropna()
    ann = ann[~ann["Gene symbol"].str.contains("///")]
    return dict(zip(ann["ID"].astype(str), ann["Gene symbol"]))

annots, out, metas = {}, {}, {}
for gse, (gpl, task, key, case_re, ctrl_re) in STUDIES.items():
    df, chars = read_series(f"{data_dir}/{gse}_series_matrix.txt.gz")
    df = df.apply(pd.to_numeric, errors="coerce")
    if np.nanmax(df.values) > 100:  # not log-scale
        df = np.log2(df.clip(lower=1))
    labels = {}
    for gsm in df.columns:
        v = chars.get(gsm, {}).get(key, "")
        if re.search(case_re, v, re.I): labels[gsm] = 1
        elif re.search(ctrl_re, v, re.I): labels[gsm] = 0
    df = df[list(labels)]
    if gpl not in annots:
        annots[gpl] = read_annot(f"{data_dir}/{gpl}.annot.gz")
    sym = df.index.map(lambda p: annots[gpl].get(p))
    df = df[sym.notna()]
    df.index = sym[sym.notna()]
    df = df.assign(_m=df.mean(axis=1)).sort_values("_m", ascending=False)
    df = df[~df.index.duplicated()].drop(columns="_m").dropna()
    y = np.array([labels[c] for c in df.columns])
    print(f"{gse} {task}: cases={y.sum()} controls={(y==0).sum()} genes={df.shape[0]}")
    out[gse] = (df, y, task)
    metas[gse] = {g: chars.get(g, {}) for g in df.columns}

common = sorted(set.intersection(*[set(d.index) for d, _, _ in out.values()]))
print("common genes:", len(common))
out = {k: (d.loc[common], y, t) for k, (d, y, t) in out.items()}
pickle.dump(out, open(f"{out_dir}/studies.pkl", "wb"))
pickle.dump(metas, open(f"{out_dir}/meta.pkl", "wb"))
