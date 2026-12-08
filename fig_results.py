"""Paper figures: shared-signature score by cohort + RA activity (fig_score.pdf),
panel benchmark + GWAS overlap (fig_bench_gwas.pdf).
Usage: python3 -I fig_results.py <data_dir> <studies.pkl> <meta.pkl> <comorbidity_score.pkl> <gwas_overlap.csv> <out_dir>
Benchmark numbers are the means of metaheur.py / smtgp.py over 10 seeds (see metaheur_stats.py; not recomputed here).
"""
import os, sys, pickle
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

DD, PKL, META, CS, GW, OUT = sys.argv[1:7]
S = pickle.load(open(PKL, "rb")); M = pickle.load(open(META, "rb")); R = pickle.load(open(CS, "rb"))["raw"]
sc = R["scores"]
# independent-cohort labels: same loader as validate_als_ra.py
sys.argv = ["validate_als_ra.py", DD, PKL]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "validate_als_ra.py")).read().split("out = {}")[0]
g = {"__name__": "lib"}; exec(src, g); yv = g["yv"]

BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})

cohorts = [("ALS-1", "GSE112676"), ("ALS-2", "GSE112680"), ("RA", "GSE93272"),
           ("SLE", "GSE61635"), ("SLE\nPBMC", "GSE50772"), ("ALS\nindep.", "GSE234297"),
           ("AD-1", "GSE63060"), ("AD-2", "GSE63061"), ("PD", "GSE99039"), ("Coeliac", "GSE113469")]
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.16, 2.6), gridspec_kw={"width_ratios": [3.1, 1]})
rng = np.random.default_rng(0)
for i, (name, gse) in enumerate(cohorts):
    y = yv if gse == "GSE234297" else S[gse][1]
    s = np.asarray(sc[gse])
    for k, col, off in ((0, BLUE, -0.19), (1, ORANGE, 0.19)):
        v = s[y == k]
        bp = ax.boxplot(v, positions=[i + off], widths=0.3, showfliers=False, patch_artist=True,
                        medianprops=dict(color=INK, lw=1.2), whiskerprops=dict(color=INK2, lw=0.8),
                        capprops=dict(color=INK2, lw=0.8), boxprops=dict(facecolor=col + "40", edgecolor=col, lw=1))
        ax.scatter(i + off + rng.uniform(-0.1, 0.1, len(v)), v, s=2, color=col, alpha=0.35, lw=0, zorder=3)
    auc = roc_auc_score(y, s)
    ax.text(i, 1.02, f"{auc:.2f}", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7, color=INK)
ax.text(-0.95, 1.02, "AUC:", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7, color=INK2)
ax.axvline(5.5, color=INK2, lw=0.6, ls=":"); ax.axhline(0, color=GRID, lw=0.8, zorder=0)
ax.text(2.5, 0.93, "discovery / replication", transform=ax.get_xaxis_transform(), ha="center", fontsize=7, color=INK2)
ax.text(7.5, 0.93, "specificity controls", transform=ax.get_xaxis_transform(), ha="center", fontsize=7, color=INK2)
ax.set_xticks(range(len(cohorts)), [c[0] for c in cohorts], fontsize=6.5)
ax.set_ylabel("Shared ALS–RA score\n(z, relative to own controls)"); ax.set_xlim(-1.2, len(cohorts) - 0.5)
lo, hi = np.percentile(np.concatenate([np.asarray(sc[c[1]]) for c in cohorts]), [0.5, 99.5]); ax.set_ylim(lo, hi * 1.25)
ax.scatter([], [], color=BLUE, s=12, label="controls"); ax.scatter([], [], color=ORANGE, s=12, label="patients")
ax.legend(loc="lower left", frameon=False, fontsize=7, ncol=2, handletextpad=0.2)
ax.set_title("(a) Score by cohort", loc="left", fontsize=8, color=INK, pad=16)

# (b) RA activity, first sample per person (GEO order), patients only
cols = S["GSE93272"][0].columns; yR = S["GSE93272"][1]
md = pd.DataFrame([M["GSE93272"][c] for c in cols]); md["score"] = np.asarray(sc["GSE93272"]); md["y"] = yR
md["das"] = pd.to_numeric(md["crp.das28"], errors="coerce")
pat = md[md.y == 1].copy(); first = pat.groupby("individual id").head(1).dropna(subset=["das"])
r, p = stats.spearmanr(first.score, first.das)
bx.scatter(first.das, first.score, s=10, color=ORANGE, edgecolor="white", lw=0.4, zorder=3)
b1, b0 = np.polyfit(first.das, first.score, 1); xx = np.linspace(first.das.min(), first.das.max(), 10)
bx.plot(xx, b0 + b1 * xx, color=INK2, lw=1)
bx.set_xlabel("DAS28-CRP (RA activity)"); bx.set_ylabel("Shared score")
bx.text(0.03, 0.97, f"ρ = {r:.2f}\np = {p:.0e}\nn = {len(first)} people", transform=bx.transAxes, va="top", fontsize=7, color=INK)
bx.set_title("(b) RA disease activity", loc="left", fontsize=8, color=INK, pad=16)
plt.tight_layout(w_pad=1.5); plt.savefig(f"{OUT}/fig_score.pdf", bbox_inches="tight"); plt.savefig(f"{OUT}/fig_score.png", dpi=200, bbox_inches="tight")
print(f"RA first-visit rho={r:.3f} p={p:.2g} n={len(first)}")

# ---- benchmark + GWAS
bench = [("LASSO", .779), ("SMTGP (ours)", .764), ("Classic", .763), ("GA-LASSO", .756), ("GA", .753), ("PSO", .753),
         ("GWO", .746), ("HHO", .731), ("WOA", .717), ("Random", .702)]
gw = pd.read_csv(GW)
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.16, 2.3))
names = [b[0] for b in bench][::-1]; vals = [b[1] for b in bench][::-1]
colors = [BLUE if n == "LASSO" else ("#9c9c9c" if n == "Random" else "#84b9f3") for n in names]
ax.barh(names, vals, color=colors, height=0.6)
for i, v in enumerate(vals): ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=6.5, color=INK)
ax.set_xlim(0.68, 0.80); ax.set_xlabel("Worst-case balanced accuracy (held-out, mean of 10)")
ax.axvline(.779, color=BLUE, lw=0.8, ls=":")
ax.set_title("(a) Panel selection: no method beats LASSO", loc="left", fontsize=8, color=INK)
lab = {"ALS": "ALS", "RA": "RA", "SLE": "SLE", "AD": "AD", "PD": "PD", "Li2021 ALS-autoimmune": "ALS–auto-\nimmune loci"}
G = gw[gw.set.isin(lab)].copy(); G["name"] = [f"{lab[a]}\n(n={n})" for a, n in zip(G.set, G.n)]
bx.bar(G.name, G.shared_frac * 100, color=[ORANGE if "loci" in n else "#84b9f3" for n in G.name], width=0.6)
bg = G.bg_frac.iloc[0] * 100; bx.axhline(bg, color=INK2, lw=0.8, ls="--")
bx.text(-0.45, 52, f"dashed line: all genes ({bg:.0f}%)", ha="left", fontsize=6.5, color=INK2)
for i, v in enumerate(G.shared_frac * 100): bx.text(i, max(v, bg) + 1.5, f"{v:.0f}%", ha="center", fontsize=6.5, color=INK)
bx.set_ylim(0, 58); bx.set_ylabel("% of GWAS genes in shared\nALS–RA signature"); bx.tick_params(axis="x", labelsize=6)
bx.set_title("(b) GWAS risk genes are not enriched", loc="left", fontsize=8, color=INK)
plt.tight_layout(w_pad=2); plt.savefig(f"{OUT}/fig_bench_gwas.pdf", bbox_inches="tight"); plt.savefig(f"{OUT}/fig_bench_gwas.png", dpi=200, bbox_inches="tight")
