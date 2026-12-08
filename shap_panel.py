"""SHAP for the final model: stable LASSO panel genes + stacking (LR + RF + XGB -> LR), one model per disease.
Usage: python3 -I shap_panel.py <studies.pkl> <out_prefix>

Panel = the 8 genes chosen in >=4 of 10 LASSO repeats (metaheur.py runs).
Same protocol as before: control-referenced z-score using TRAIN controls only, 70/30 stratified split, 10 seeds.
SHAP = how much each gene pushes one person's predicted "patient" probability up or down.
We report mean |SHAP| per gene per disease (averaged over 10 seeds) and how often each gene ranks top-3.
"""
import sys, pickle, warnings
import numpy as np
import shap
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

S = pickle.load(open(sys.argv[1], "rb")); out = sys.argv[2]
PANEL = ["GLG1", "SFT2D1", "FRAT1", "NPRL3", "MOB4", "ZNF652", "SLC25A51", "EIF4G1"]
TASKS = ("ALS", "RA", "SLE")

def model(seed):
    return StackingClassifier(
        estimators=[("lr", LogisticRegression(max_iter=2000, class_weight="balanced")),
                    ("rf", RandomForestClassifier(300, class_weight="balanced", random_state=seed, n_jobs=-1)),
                    ("xgb", XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.1, random_state=seed,
                                          eval_metric="logloss", n_jobs=4))],
        final_estimator=LogisticRegression(max_iter=2000), cv=5, n_jobs=1)

res = {t: {"auc": [], "shap": [], "top3": np.zeros(len(PANEL))} for t in TASKS}
keep_for_plot = {}
for seed in range(10):
    for task in TASKS:
        Xtr, Xte, ytr, yte = [], [], [], []
        for g, (df, y, t) in S.items():
            if t != task: continue
            X = df.loc[PANEL].T.values.astype(float)
            a, b, ya, yb = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
            c = a[ya == 0]; mu, sd = c.mean(0), np.maximum(c.std(0), 0.1)
            Xtr.append((a - mu) / sd); Xte.append((b - mu) / sd); ytr.append(ya); yte.append(yb)
        Xtr, Xte, ytr, yte = map(np.concatenate, (Xtr, Xte, ytr, yte))
        m = model(seed).fit(Xtr, ytr)
        res[task]["auc"].append(roc_auc_score(yte, m.predict_proba(Xte)[:, 1]))
        rng = np.random.default_rng(seed)
        bg = Xtr[rng.choice(len(Xtr), min(100, len(Xtr)), replace=False)]
        ev = Xte[rng.choice(len(Xte), min(150, len(Xte)), replace=False)]
        expl = shap.PermutationExplainer(lambda Z: m.predict_proba(Z)[:, 1], bg)
        sv = expl(ev, max_evals=2 * len(PANEL) + 1, silent=True)
        imp = np.abs(sv.values).mean(0)
        res[task]["shap"].append(imp); res[task]["top3"][np.argsort(-imp)[:3]] += 1
        if seed == 0: keep_for_plot[task] = sv
    print(f"seed {seed} done", flush=True)

print("\nStacking AUC on 8-gene panel (mean ± sd over 10 seeds):")
for t in TASKS:
    print(f"  {t}: {np.mean(res[t]['auc']):.3f} ± {np.std(res[t]['auc']):.3f}")
print("\nMean |SHAP| per gene (higher = more important); in brackets: times in top-3 of 10 seeds")
print(f"{'gene':<10}" + "".join(f"{t:>18}" for t in TASKS))
order = np.argsort(-np.mean([np.mean(res[t]['shap'], 0) for t in TASKS], 0))
for i in order:
    print(f"{PANEL[i]:<10}" + "".join(f"{np.mean(res[t]['shap'],0)[i]:>12.3f} [{int(res[t]['top3'][i]):>2}]" for t in TASKS))
# direction: correlation between gene value and its SHAP value (seed 0) -> + means higher expression pushes to "patient"
print("\nDirection (seed 0): sign of corr(gene value, SHAP value); + = higher expression -> more likely patient")
for t in TASKS:
    sv = keep_for_plot[t]
    d = [np.sign(np.corrcoef(sv.data[:, i], sv.values[:, i])[0, 1]) for i in range(len(PANEL))]
    print(f"  {t}: " + ", ".join(f"{PANEL[i]}{'+' if d[i] > 0 else '-'}" for i in order))

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, t in zip(axes, TASKS):
    plt.sca(ax)
    sv = keep_for_plot[t]; sv.feature_names = PANEL
    shap.plots.beeswarm(sv, show=False, plot_size=None, color_bar=(t == "SLE"))
    ax.set_title(f"{t} (AUC {np.mean(res[t]['auc']):.2f})")
plt.tight_layout(); plt.savefig(f"{out}_shap_beeswarm.png", dpi=150)
pickle.dump(res, open(f"{out}_shap.pkl", "wb"))
