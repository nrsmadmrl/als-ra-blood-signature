"""Nature-inspired metaheuristic comparison for a shared ALS + RA + SLE blood gene panel (max 10 genes).
All algorithms: same candidate pool (300 shared genes), same fitness, same budget (pop 30 x 50 iterations),
same sparse initialization. Continuous algorithms decode a gene as selected when its position > 0.5.
  GA        genetic algorithm (evolution)            tournament, uniform crossover, bit-flip, elitism
  GA-LASSO  GA whose initial population is partly seeded from the LASSO panel (hybrid)
  PSO       particle swarm (bird flocks)
  GWO       grey wolf optimizer (wolf-pack hunting)
  WOA       whale optimization (humpback bubble-net feeding)
  HHO       Harris hawks optimization (cooperative hawk hunting)
Baselines: LASSO (L1 logistic regression), CLASSIC (shared-DEG ranking), RANDOM.
Fitness (maximize): min over diseases of (inner-CV balanced accuracy / that disease's ceiling) - 0.002*n_genes,
with a heavy penalty above 10 genes. Inner CV: 3-fold x 2 repeats on TRAIN data. Final: held-out TEST.
Usage: python3 -I metaheur.py <studies.pkl> <seed>      (paper: seeds 1..10)
"""
import sys, pickle, json, math
import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from statsmodels.stats.multitest import multipletests
from xgboost import XGBClassifier

studies = pickle.load(open(sys.argv[1], "rb"))
SEED = int(sys.argv[2])
USE, NEURO, AUTO = ("ALS", "RA", "SLE"), ("ALS",), ("RA", "SLE")
POOL, K, POP, ITERS = 300, 10, 30, 50
rng = np.random.default_rng(SEED)

tasks = {}
for gse, (df, y, task) in studies.items():
    if task not in USE: continue
    X = df.T.values
    tr, te = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=SEED)
    c = X[tr][y[tr] == 0]
    Z = (X - c.mean(0)) / np.maximum(c.std(0), 0.1)
    d = tasks.setdefault(task, {"Xtr": [], "ytr": [], "Xte": [], "yte": []})
    d["Xtr"].append(Z[tr]); d["ytr"].append(y[tr]); d["Xte"].append(Z[te]); d["yte"].append(y[te])
for t in tasks.values():
    for k in list(t): t[k] = np.concatenate(t[k])
genes = np.array(next(iter(studies.values()))[0].index)
names = list(tasks)

T, Q = {}, {}
for n in names:
    d = tasks[n]
    t, p = stats.ttest_ind(d["Xtr"][d["ytr"] == 1], d["Xtr"][d["ytr"] == 0], equal_var=False)
    T[n], Q[n] = np.nan_to_num(t), multipletests(np.nan_to_num(p, nan=1), method="fdr_bh")[1]
def best(group, sign):
    return np.max([np.where((Q[n] < 0.05) & (np.sign(T[n]) == sign), np.abs(T[n]), 0) for n in group], axis=0)
score = np.maximum(np.minimum(best(NEURO, 1), best(AUTO, 1)), np.minimum(best(NEURO, -1), best(AUTO, -1)))
pool = np.argsort(-score)[:POOL]; P = len(pool)

def lr(): return LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000)
folds = {n: list(RepeatedStratifiedKFold(n_splits=3, n_repeats=2, random_state=SEED).split(tasks[n]["Xtr"], tasks[n]["ytr"])) for n in names}
def cv_scores(cols):
    return np.array([np.mean([balanced_accuracy_score(tasks[n]["ytr"][v], lr().fit(tasks[n]["Xtr"][a][:, cols], tasks[n]["ytr"][a]).predict(tasks[n]["Xtr"][v][:, cols]))
                              for a, v in folds[n]]) for n in names])
CEIL = np.array([cv_scores(np.argsort(-np.abs(T[n]))[:20]).__getitem__(i) for i, n in enumerate(names)])

cache, n_evals = {}, [0]
def fitness(bits):
    idx = np.flatnonzero(bits)
    if len(idx) == 0: return 0.0
    key = tuple(idx)
    if key not in cache:
        n_evals[0] += 1
        v = (cv_scores(pool[idx]) / CEIL).min() - 0.002 * len(idx)
        if len(idx) > K: v -= 0.05 * (len(idx) - K)
        cache[key] = v
    return cache[key]

def sparse_bits(n):
    return rng.random((n, P)) < (8 / P)
def bits_to_pos(B):  # continuous position consistent with bits
    return np.where(B, rng.uniform(0.5, 1, B.shape), rng.uniform(0, 0.5, B.shape))
dec = lambda X: X > 0.5

# ---------- algorithms ----------
def run_ga(init_bits):
    popb = init_bits.copy()
    fit = np.array([fitness(b) for b in popb])
    for it in range(ITERS - 1):
        elite = popb[np.argsort(-fit)[:2]]
        kids = []
        while len(kids) < POP - 2:
            par = []
            for _ in range(2):
                c = rng.choice(POP, 3, replace=False); par.append(popb[c[np.argmax(fit[c])]])
            child = np.where(rng.random(P) < 0.5, par[0], par[1]) if rng.random() < 0.9 else par[0].copy()
            child ^= rng.random(P) < (1.5 / P)
            kids.append(child)
        popb = np.vstack([elite, kids]); fit = np.array([fitness(b) for b in popb])
    return popb[np.argmax(fit)]

def run_pso():
    X = bits_to_pos(sparse_bits(POP)); V = np.zeros_like(X)
    fit = np.array([fitness(dec(x)) for x in X]); pb, pbf = X.copy(), fit.copy(); g = X[np.argmax(fit)].copy(); gf = fit.max()
    for it in range(ITERS - 1):
        w = 0.9 - 0.5 * it / ITERS
        V = np.clip(w * V + 1.5 * rng.random(X.shape) * (pb - X) + 1.5 * rng.random(X.shape) * (g - X), -0.2, 0.2)
        X = np.clip(X + V, 0, 1)
        fit = np.array([fitness(dec(x)) for x in X])
        m = fit > pbf; pb[m], pbf[m] = X[m], fit[m]
        if fit.max() > gf: g, gf = X[np.argmax(fit)].copy(), fit.max()
    return dec(g)

def leaders(X, fit, k):
    o = np.argsort(-fit)[:k]; return [X[i].copy() for i in o], fit[o]

def run_gwo():
    X = bits_to_pos(sparse_bits(POP)); fit = np.array([fitness(dec(x)) for x in X])
    (al, be, de), lf = leaders(X, fit, 3); best_x, best_f = al.copy(), lf[0]
    for it in range(ITERS - 1):
        a = 2 - 2 * it / ITERS
        new = []
        for x in X:
            comps = []
            for L in (al, be, de):
                A = 2 * a * rng.random(P) - a; C = 2 * rng.random(P)
                comps.append(L - A * np.abs(C * L - x))
            new.append(np.clip(np.mean(comps, 0), 0, 1))
        X = np.array(new); fit = np.array([fitness(dec(x)) for x in X])
        allX = np.vstack([X, [al, be, de]]); allF = np.concatenate([fit, lf])
        (al, be, de), lf = leaders(allX, allF, 3)
        if lf[0] > best_f: best_x, best_f = al.copy(), lf[0]
    return dec(best_x)

def run_woa():
    X = bits_to_pos(sparse_bits(POP)); fit = np.array([fitness(dec(x)) for x in X])
    best_x, best_f = X[np.argmax(fit)].copy(), fit.max()
    for it in range(ITERS - 1):
        a = 2 - 2 * it / ITERS
        new = []
        for x in X:
            A = 2 * a * rng.random() - a; C = 2 * rng.random(); l = rng.uniform(-1, 1)
            if rng.random() < 0.5:
                ref = best_x if abs(A) < 1 else X[rng.integers(POP)]
                nx = ref - A * np.abs(C * ref - x)
            else:
                nx = np.abs(best_x - x) * math.exp(l) * math.cos(2 * math.pi * l) + best_x
            new.append(np.clip(nx, 0, 1))
        X = np.array(new); fit = np.array([fitness(dec(x)) for x in X])
        if fit.max() > best_f: best_x, best_f = X[np.argmax(fit)].copy(), fit.max()
    return dec(best_x)

def levy(d, beta=1.5):
    s = (math.gamma(1 + beta) * math.sin(math.pi * beta / 2) / (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    return 0.01 * rng.normal(0, s, d) / np.abs(rng.normal(0, 1, d)) ** (1 / beta)

def run_hho():
    X = bits_to_pos(sparse_bits(POP)); fit = np.array([fitness(dec(x)) for x in X])
    rab, rf = X[np.argmax(fit)].copy(), fit.max()
    for it in range(ITERS - 1):
        E1 = 2 * (1 - it / ITERS)
        new = []
        for x in X:
            E = E1 * (2 * rng.random() - 1); r = rng.random(); J = 2 * (1 - rng.random())
            if abs(E) >= 1:  # exploration
                if rng.random() >= 0.5:
                    xr = X[rng.integers(POP)]; nx = xr - rng.random() * np.abs(xr - 2 * rng.random() * x)
                else:
                    nx = (rab - X.mean(0)) - rng.random() * rng.random(P)
            elif r >= 0.5 and abs(E) >= 0.5:  # soft besiege
                nx = (rab - x) - E * np.abs(J * rab - x)
            elif r >= 0.5:  # hard besiege
                nx = rab - E * np.abs(rab - x)
            else:  # rapid dives with Levy flights
                base = rab - E * np.abs(J * rab - (x if abs(E) >= 0.5 else X.mean(0)))
                Y = np.clip(base, 0, 1); Zp = np.clip(Y + rng.random(P) * levy(P), 0, 1)
                fx = fitness(dec(x)); nx = Y if fitness(dec(Y)) > fx else (Zp if fitness(dec(Zp)) > fx else x)
            new.append(np.clip(nx, 0, 1))
        X = np.array(new); fit = np.array([fitness(dec(x)) for x in X])
        if fit.max() > rf: rab, rf = X[np.argmax(fit)].copy(), fit.max()
    return dec(rab)

# ---------- baselines ----------
coef = np.zeros(P)
for n in names:
    m = LogisticRegression(penalty="l1", solver="liblinear", C=0.05, class_weight="balanced").fit(tasks[n]["Xtr"][:, pool], tasks[n]["ytr"])
    coef += np.abs(m.coef_[0]) / (np.abs(m.coef_[0]).sum() + 1e-12)
lasso_rank = np.argsort(-coef)
lasso_bits = np.zeros(P, bool); lasso_bits[lasso_rank[:K]] = True

def seeded_init():
    B = sparse_bits(POP)
    for i in range(POP // 3):
        b = lasso_bits.copy()
        on, off = np.flatnonzero(b), np.flatnonzero(~b)
        for _ in range(rng.integers(0, 4)):
            b[rng.choice(on)] = False; b[rng.choice(off)] = True; on, off = np.flatnonzero(b), np.flatnonzero(~b)
        B[i] = b
    return B

import time
panels, info = {}, {}
for name, fn in (("GA", lambda: run_ga(sparse_bits(POP))), ("GA-LASSO", lambda: run_ga(seeded_init())),
                 ("PSO", run_pso), ("GWO", run_gwo), ("WOA", run_woa), ("HHO", run_hho)):
    t0, e0 = time.time(), n_evals[0]
    b = fn(); idx = np.flatnonzero(b)
    if len(idx) > K:  # safety: keep the K genes with the strongest shared score
        idx = idx[np.argsort(-score[pool[idx]])][:K]
    panels[name] = idx
    info[name] = {"cv_fitness": float(fitness(b)), "secs": round(time.time() - t0), "new_evals": n_evals[0] - e0}
panels["LASSO"] = lasso_rank[:K]
panels["CLASSIC"] = np.arange(K)

def models():
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced", random_state=SEED, n_jobs=1)
    xgb = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=1, verbosity=0)
    return StackingClassifier([("lr", lr()), ("rf", rf), ("xgb", xgb)], final_estimator=LogisticRegression(class_weight="balanced", max_iter=1000), cv=5, n_jobs=1)

results = {}
for name, idx in panels.items():
    cols = pool[idx]; r = {"n": int(len(idx)), "genes": genes[cols].tolist(), "lr_ba": {}, "stack_ba": {}, "stack_auc": {}}
    for n in names:
        Xtr, ytr, Xte, yte = tasks[n]["Xtr"][:, cols], tasks[n]["ytr"], tasks[n]["Xte"][:, cols], tasks[n]["yte"]
        r["lr_ba"][n] = balanced_accuracy_score(yte, lr().fit(Xtr, ytr).predict(Xte))
        pr = models().fit(Xtr, ytr).predict_proba(Xte)[:, 1]
        r["stack_ba"][n] = balanced_accuracy_score(yte, (pr > 0.5).astype(int)); r["stack_auc"][n] = roc_auc_score(yte, pr)
    r.update(info.get(name, {}))
    results[name] = r
rnd = [{n: balanced_accuracy_score(tasks[n]["yte"], lr().fit(tasks[n]["Xtr"][:, c], tasks[n]["ytr"]).predict(tasks[n]["Xte"][:, c])) for n in names}
       for c in (pool[rng.choice(P, K, replace=False)] for _ in range(20))]
results["RANDOM"] = {"n": K, "genes": [], "lr_ba": {n: float(np.mean([x[n] for x in rnd])) for n in names}}

print(f"seed {SEED}  ceilings {dict(zip(names, CEIL.round(3)))}")
print(f"{'method':<9}{'n':>3}  " + " ".join(f"{n:>5}" for n in names) + "  worstLR  meanStackAUC  cvfit  secs")
for k, r in results.items():
    v = [r["lr_ba"][n] for n in names]
    sa = np.mean(list(r["stack_auc"].values())) if "stack_auc" in r else float("nan")
    print(f"{k:<9}{r['n']:>3}  " + " ".join(f"{x:5.3f}" for x in v) + f"   {min(v):.3f}    {sa:.3f}   {r.get('cv_fitness', float('nan')):.3f}  {r.get('secs', '')}")
json.dump({"seed": SEED, "results": results}, open(f"results5_seed{SEED}.json", "w"), indent=1, default=float)
