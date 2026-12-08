"""SMTGP - Stable Multi-Task Gene Panel for ALS + RA + SLE whole blood.
Same train/test splits as metaheur.py (results5_*), so results are directly comparable.
Steps (all fitted on TRAIN only):
 1. control-referenced z-scores per study
 2. cell-composition adjustment: neutrophil / lymphocyte / monocyte marker scores regressed out of every gene (per study)
 3. shared-DEG candidate pool (same rule as metaheur.py) on adjusted data
 4. multi-task group-lasso logistic regression (L2,1 penalty, FISTA): a gene is used for all 3 diseases or none
 5. stability selection: B half-subsamples x lambda path -> selection frequency per gene
 6. NSGA-II (pymoo) over 3 hyper-parameters (lambda, frequency threshold pi, max genes) with 3 objectives:
    inner-CV accuracy (max), panel size (min), panel reproducibility across subsample groups (max)
 7. stacking classifier (LR + RF + XGB -> LR) on the chosen panel; evaluation on held-out TEST
Variants: SMTGP (full), SMTGP-noCell (no step 2), SMTGP-noNSGA (fixed defaults), SMTGP-PERM (permuted train labels).
Usage: python3 -I smtgp.py <studies.pkl> <seed>      (paper: seeds 1..10)
"""
import sys, pickle, json, time
import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, train_test_split, cross_val_score
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from statsmodels.stats.multitest import multipletests
from xgboost import XGBClassifier
from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize

studies = pickle.load(open(sys.argv[1], "rb"))
SEED = int(sys.argv[2])
USE, NEURO, AUTO = ("ALS", "RA", "SLE"), ("ALS",), ("RA", "SLE")
POOL, KMAX, B, NLAM = 500, 10, 50, 12
genes = np.array(next(iter(studies.values()))[0].index)
gidx = {g: i for i, g in enumerate(genes)}
MARKERS = {
    "neut": ["FCGR3B", "CSF3R", "CXCR2", "FPR1", "S100A12", "CMTM2", "MME", "FFAR2"],
    "lymph": ["CD3E", "CD3D", "CD2", "CD247", "LCK", "CD79A", "MS4A1", "CD19", "CD8A", "IL7R"],
    "mono": ["CD14", "LYZ", "CSF1R", "FCN1", "VCAN", "CD68"],
}
MK = {k: [gidx[g] for g in v if g in gidx] for k, v in MARKERS.items()}
marker_cols = np.array(sorted({i for v in MK.values() for i in v}))

def build(adjust, use=USE):
    tasks = {}
    for gse, (df, y, task) in studies.items():
        if task not in use: continue
        X = df.T.values
        tr, te = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=SEED)
        c = X[tr][y[tr] == 0]
        Z = (X - c.mean(0)) / np.maximum(c.std(0), 0.1)
        if adjust:
            S = np.column_stack([np.ones(len(Z))] + [Z[:, MK[k]].mean(1) for k in MK])
            beta, *_ = np.linalg.lstsq(S[tr], Z[tr], rcond=None)
            R = Z - S @ beta
            Z = R / np.maximum(R[tr].std(0), 0.1)
        d = tasks.setdefault(task, {"Xtr": [], "ytr": [], "Xte": [], "yte": []})
        d["Xtr"].append(Z[tr]); d["ytr"].append(y[tr]); d["Xte"].append(Z[te]); d["yte"].append(y[te])
    for t in tasks.values():
        for k in list(t): t[k] = np.concatenate(t[k])
    return tasks

def shared_pool(tasks, names, size):
    T, Q = {}, {}
    for n in names:
        d = tasks[n]
        t, p = stats.ttest_ind(d["Xtr"][d["ytr"] == 1], d["Xtr"][d["ytr"] == 0], equal_var=False)
        T[n], Q[n] = np.nan_to_num(t), multipletests(np.nan_to_num(p, nan=1), method="fdr_bh")[1]
    def best(group, sign):
        return np.max([np.where((Q[n] < 0.05) & (np.sign(T[n]) == sign), np.abs(T[n]), 0) for n in group], axis=0)
    score = np.maximum(np.minimum(best(NEURO, 1), best(AUTO, 1)), np.minimum(best(NEURO, -1), best(AUTO, -1)))
    score[marker_cols] = 0  # cell-type markers are not candidate biomarkers
    pool = np.argsort(-score)[:size]
    return pool[score[pool] > 0], T

# ---------- multi-task group-lasso logistic regression (FISTA) ----------
class MTGL:
    def __init__(self, Xs, ys):
        self.Xs, self.ys = Xs, [2 * y - 1 for y in ys]
        self.ws = []
        for y in ys:  # balanced sample weights, normalized per task
            w = np.where(y == 1, 0.5 / max(y.sum(), 1), 0.5 / max((1 - y).sum(), 1)); self.ws.append(w)
        self.P, self.T = Xs[0].shape[1], len(Xs)
        L = max(0.25 * w.max() * np.linalg.norm(X, 2) ** 2 for X, w in zip(Xs, self.ws))
        self.step = 1.0 / (L * 1.05 + 1e-9)
    def grad(self, W, b):
        G, gb = np.zeros_like(W), np.zeros_like(b)
        for t, (X, y, w) in enumerate(zip(self.Xs, self.ys, self.ws)):
            m = y * (X @ W[:, t] + b[t]); s = -y * w / (1 + np.exp(np.clip(m, -30, 30)))
            G[:, t] = X.T @ s; gb[t] = s.sum()
        return G, gb
    def lam_max(self):
        G, _ = self.grad(np.zeros((self.P, self.T)), self._b0())
        return np.linalg.norm(G, axis=1).max()
    def _b0(self):
        return np.array([np.log(max(((y + 1) / 2 * w).sum(), 1e-9) / max(((1 - y) / 2 * w).sum(), 1e-9)) for y, w in zip(self.ys, self.ws)])
    def fit(self, lam, W0=None, b0=None, iters=300):
        W = np.zeros((self.P, self.T)) if W0 is None else W0.copy(); b = self._b0() if b0 is None else b0.copy()
        Yw, Yb, tk = W.copy(), b.copy(), 1.0
        for _ in range(iters):
            G, gb = self.grad(Yw, Yb)
            V = Yw - self.step * G
            nr = np.linalg.norm(V, axis=1, keepdims=True)
            Wn = V * np.maximum(0, 1 - self.step * lam / np.maximum(nr, 1e-12))
            bn = Yb - self.step * gb
            tn = (1 + np.sqrt(1 + 4 * tk * tk)) / 2
            Yw = Wn + (tk - 1) / tn * (Wn - W); Yb = bn + (tk - 1) / tn * (bn - b)
            if np.abs(Wn - W).max() < 1e-5: W, b = Wn, bn; break
            W, b, tk = Wn, bn, tn
        return W, b

def lr(): return LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000)

def run_variant(tasks, names, label_perm=False, nsga=True, rng=None):
    if label_perm:
        for n in names: tasks[n]["ytr"] = rng.permutation(tasks[n]["ytr"])
    pool, T = shared_pool(tasks, names, POOL)
    if len(pool) < 20:  # permuted labels may yield few significant genes: fall back to top by min |t|
        pool = np.argsort(-np.min([np.abs(T[n]) for n in names], 0))[:POOL]
    P = len(pool)
    Xs = [tasks[n]["Xtr"][:, pool] for n in names]; ys = [tasks[n]["ytr"] for n in names]
    lmax = MTGL(Xs, ys).lam_max(); lams = lmax * np.logspace(-0.05, -1.3, NLAM)
    # stability selection: B half-subsamples, full lambda path with warm starts
    sel = np.zeros((B, NLAM, P), bool); mag = np.zeros((NLAM, P))
    for bi in range(B):
        sub = [np.concatenate([rng.choice(np.flatnonzero(y == c), max(1, (y == c).sum() // 2), replace=False) for c in (0, 1)]) for y in ys]
        m = MTGL([X[s] for X, s in zip(Xs, sub)], [y[s] for y, s in zip(ys, sub)])
        W = b = None
        for li, lam in enumerate(lams):
            W, b = m.fit(lam, W, b)
            nr = np.linalg.norm(W, axis=1); sel[bi, li] = nr > 1e-6; mag[li] += nr
    freq = sel.mean(0)
    groups = np.array_split(np.arange(B), 5)
    gfreq = np.array([sel[g].mean(0) for g in groups])  # (5, NLAM, P)

    def panel(f, li, pi, k):
        cand = np.flatnonzero(f[li] >= pi)
        cand = cand[np.lexsort((-mag[li][cand], -f[li][cand]))]
        return cand[:k]
    folds = {n: list(RepeatedStratifiedKFold(n_splits=3, n_repeats=2, random_state=SEED).split(tasks[n]["Xtr"], tasks[n]["ytr"])) for n in names}
    def cv_scores(cols):
        return np.array([np.mean([balanced_accuracy_score(tasks[n]["ytr"][v], lr().fit(tasks[n]["Xtr"][a][:, cols], tasks[n]["ytr"][a]).predict(tasks[n]["Xtr"][v][:, cols]))
                                  for a, v in folds[n]]) for n in names])
    CEIL = np.array([cv_scores(np.argsort(-np.abs(T[n]))[:20])[i] for i, n in enumerate(names)])
    cache = {}
    def evaluate(x):
        li = int(round(x[0] * (NLAM - 1))); pi = 0.5 + 0.45 * x[1]; k = int(round(3 + x[2] * (KMAX - 3)))
        key = (li, round(pi, 2), k)
        if key not in cache:
            idx = panel(freq, li, pi, k)
            if len(idx) == 0: cache[key] = (0.0, KMAX + 1, 0.0, idx); return cache[key]
            acc = (cv_scores(pool[idx]) / CEIL).min()
            ps = [set(panel(g, li, pi, k)) for g in gfreq]
            jac = np.mean([len(a & b) / max(len(a | b), 1) for i, a in enumerate(ps) for b in ps[i + 1:]])
            cache[key] = (acc, len(idx), jac, idx)
        return cache[key]
    if nsga:
        class Prob(Problem):
            def __init__(s): super().__init__(n_var=3, n_obj=3, xl=0.0, xu=1.0)
            def _evaluate(s, X, out, *a, **k):
                out["F"] = np.array([[-r[0], r[1], -r[2]] for r in (evaluate(x) for x in X)])
        res = minimize(Prob(), NSGA2(pop_size=24), ("n_gen", 15), seed=SEED, verbose=False)
        front = [evaluate(x) for x in np.atleast_2d(res.X)]
        # decision rule on the Pareto front: same accuracy/size trade-off as the metaheuristic fitness, plus stability bonus
        util = [r[0] - 0.002 * r[1] + 0.05 * r[2] if r[1] > 0 else -1 for r in front]
        acc, n, jac, idx = front[int(np.argmax(util))]
        nfront = len(front)
    else:
        acc, n, jac, idx = evaluate(np.array([0.5, 0.2, 1.0])); nfront = 0
    return pool[idx], {"cv_acc": float(acc), "n": int(n), "panel_reproducibility": float(jac), "pareto_size": nfront,
                       "pool": int(P), "mean_freq": float(freq.max(0)[idx].mean()) if len(idx) else 0.0}

def models():
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced", random_state=SEED, n_jobs=1)
    xgb = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=1, verbosity=0)
    return StackingClassifier([("lr", lr()), ("rf", rf), ("xgb", xgb)], final_estimator=LogisticRegression(class_weight="balanced", max_iter=1000), cv=5, n_jobs=1)

def test_eval(tasks, names, cols):
    r = {"lr_ba": {}, "stack_ba": {}, "stack_auc": {}}
    for n in names:
        Xtr, ytr, Xte, yte = tasks[n]["Xtr"][:, cols], tasks[n]["ytr"], tasks[n]["Xte"][:, cols], tasks[n]["yte"]
        r["lr_ba"][n] = balanced_accuracy_score(yte, lr().fit(Xtr, ytr).predict(Xte))
        pr = models().fit(Xtr, ytr).predict_proba(Xte)[:, 1]
        r["stack_ba"][n] = balanced_accuracy_score(yte, (pr > 0.5).astype(int)); r["stack_auc"][n] = roc_auc_score(yte, pr)
    return r

def side_checks(cols, rng):
    """External PBMC SLE + specificity (AD, PD): 5-fold CV balanced accuracy of LR on the panel genes,
    versus 20 random 10-gene panels. Uses control-referenced z (no cell adjustment: different tissue)."""
    out = {}
    for task in ("SLE_PBMC", "AD", "PD"):
        Xs, ys = [], []
        for gse, (df, y, t) in studies.items():
            if t != task: continue
            X = df.T.values; c = X[y == 0]
            Xs.append((X - c.mean(0)) / np.maximum(c.std(0), 0.1)); ys.append(y)
        X, y = np.concatenate(Xs), np.concatenate(ys)
        cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
        f = lambda cc: cross_val_score(lr(), X[:, cc], y, cv=cv, scoring="balanced_accuracy").mean()
        out[task] = {"panel": float(f(cols)), "random": float(np.mean([f(rng.choice(len(genes), len(cols), replace=False)) for _ in range(20)]))}
    return out

results = {}
for name, adjust, kw in (("SMTGP", True, {}), ("SMTGP-noCell", False, {}), ("SMTGP-noNSGA", True, {"nsga": False}),
                         ("SMTGP-PERM", True, {"label_perm": True})):
    t0 = time.time(); rng = np.random.default_rng(SEED)
    tasks = build(adjust); names = list(tasks)
    if kw.pop("label_perm", False):  # PERM: whole pipeline trained on shuffled TRAIN labels, tested on TRUE test labels
        prng = np.random.default_rng(SEED + 1000)
        for n in names: tasks[n]["ytr"] = prng.permutation(tasks[n]["ytr"])
    cols, info = run_variant(tasks, names, rng=rng, **kw)
    r = test_eval(tasks, names, cols) if len(cols) else {"lr_ba": {n: 0.5 for n in names}}
    r.update(info); r["genes"] = genes[cols].tolist(); r["secs"] = round(time.time() - t0)
    if name == "SMTGP" and len(cols): r["side"] = side_checks(cols, rng)
    results[name] = r
    v = [r["lr_ba"][n] for n in names]
    print(f"seed {SEED} {name:<13} n={len(cols):2d} " + " ".join(f"{n}:{x:.3f}" for n, x in zip(names, v)) +
          f" worst={min(v):.3f} repro={info['panel_reproducibility']:.2f} {r['secs']}s {r['genes']}", flush=True)
json.dump({"seed": SEED, "results": results}, open(f"results6_seed{SEED}.json", "w"), indent=1, default=float)
