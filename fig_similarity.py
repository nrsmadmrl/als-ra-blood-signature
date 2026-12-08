"""Figure 1: disease-by-disease similarity (Spearman rho of per-gene Welch t-statistics, raw, control-referenced),
on the 9,095 genes shared with the independent ALS cohort, marker genes excluded.
Usage: python3 -I fig_similarity.py <data_dir> <studies.pkl> <out.pdf>
"""
import os, sys, pickle, runpy
import numpy as np
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

DD, PKL, OUT = sys.argv[1:4]
# reuse the validation loader (defines Xv, yv, common, nm, prep, tstat, S)
sys.argv = ["validate_als_ra.py", DD, PKL]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "validate_als_ra.py")).read().split("out = {}")[0]
g = {"__name__": "lib"}; exec(src, g)
S, common, nm, prep, tstat = g["S"], g["common"], g["nm"], g["prep"], g["tstat"]

def tt(gse_list):
    zs, ys = [], []
    for gse in gse_list:
        df, y, _ = S[gse]; X = df.loc[common].T.values.astype(float)
        zs.append(prep(X, y, False, common)); ys.append(y)
    return tstat(np.concatenate(zs), np.concatenate(ys))

T = {
    "ALS (disc.)": tt(["GSE112676", "GSE112680"]),
    "ALS (indep.)": tstat(prep(g["Xv"], g["yv"], False, common), g["yv"]),
    "RA": tt(["GSE93272"]),
    "SLE": tt(["GSE61635"]),
    "SLE (PBMC)": tt(["GSE50772"]),
    "AD": tt(["GSE63060", "GSE63061"]),
    "PD": tt(["GSE99039"]),
}
names = list(T)
R = np.array([[stats.spearmanr(T[a][nm], T[b][nm])[0] for b in names] for a in names])
np.fill_diagonal(R, np.nan)
print(np.round(R, 2))

cmap = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#e34948"])
cmap.set_bad("#ffffff")
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(figsize=(3.5, 3.1))
im = ax.imshow(R, cmap=cmap, vmin=-0.6, vmax=0.6)
for i in range(len(names)):
    for j in range(len(names)):
        if i != j:
            ax.text(j, i, f"{R[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="#ffffff" if abs(R[i, j]) > 0.4 else "#1f1f1e")
ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
ax.set_yticks(range(len(names)), names)
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0)
ax.set_xticks(np.arange(-.5, len(names)), minor=True); ax.set_yticks(np.arange(-.5, len(names)), minor=True)
ax.grid(which="minor", color="#ffffff", linewidth=2); ax.tick_params(which="minor", length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.outline.set_visible(False)
cb.set_label("Spearman ρ of disease t-statistics", fontsize=7); cb.ax.tick_params(labelsize=6.5, length=0)
plt.tight_layout(); plt.savefig(OUT, bbox_inches="tight"); plt.savefig(OUT.replace(".pdf", ".png"), dpi=200, bbox_inches="tight")
pickle.dump({"names": names, "R": R}, open("out/fig_similarity.pkl", "wb"))
