"""Age / sex confounding check.
Usage: python3 -I covariates.py <studies.pkl> <meta.pkl>

Facts from metadata: RA patients are ~15 years older than RA controls (57 vs 42, p=8e-10);
ALS control ages are not provided in GEO; SLE has no age/sex at all.

1. Independent AGEING signature: healthy controls of the two AD studies (n=238, wide age range),
   gene ~ age + sex (+ study), t-statistic for age. No disease labels involved.
2. How much does each disease signature look like ageing? Spearman rho(disease t, ageing t).
3. RA re-estimated with gene ~ disease + age + sex; ALS with gene ~ disease + sex (age impossible).
4. Recompute ALS-RA similarity and the number of shared ALS+RA+SLE genes with the adjusted statistics.
5. Sensitivity: remove the ageing component from every disease t-vector (regress disease t on ageing t
   across genes) and recompute similarity / shared count.
"""
import sys, pickle
import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests

S = pickle.load(open(sys.argv[1], "rb")); M = pickle.load(open(sys.argv[2], "rb"))
genes = np.array(next(iter(S.values()))[0].index)

def num(x):
    try: return float(x)
    except Exception: return np.nan

def ols_t(Y, D, col):
    """Y samples x genes, D design (with intercept). Returns t for column `col` for every gene."""
    beta, *_ = np.linalg.lstsq(D, Y, rcond=None)
    res = Y - D @ beta
    dof = D.shape[0] - D.shape[1]
    s2 = (res ** 2).sum(0) / dof
    cov = np.linalg.inv(D.T @ D)[col, col]
    return beta[col] / np.sqrt(s2 * cov), dof

def zref(X, y):
    c = X[y == 0]
    return (X - c.mean(0)) / np.maximum(c.std(0), 0.1)

def sexcode(v):
    v = (v or "").lower()[:1]
    return 1.0 if v in ("f", "v") else (0.0 if v == "m" else np.nan)

# ---- 1. ageing signature from AD-study controls
Ys, Ds = [], []
for k, (g, agek, sexk) in enumerate([("GSE63060", "age", "gender"), ("GSE63061", "age", "gender")]):
    df, y, _ = S[g]; X = df.T.values.astype(float)[y == 0]; cols = df.columns[y == 0]
    age = np.array([num(M[g][c].get(agek)) for c in cols]); sex = np.array([sexcode(M[g][c].get(sexk)) for c in cols])
    X = (X - X.mean(0)) / np.maximum(X.std(0), 0.1)
    Ys.append(X); Ds.append(np.column_stack([age, sex, np.full(len(age), k)]))
Y = np.concatenate(Ys); D = np.concatenate(Ds)
D = np.column_stack([np.ones(len(D)), D])
age_t, dof = ols_t(Y, D, 1)
ages = D[:, 1]
print(f"Ageing signature: {len(Y)} healthy controls, age {ages.min():.0f}-{ages.max():.0f}; "
      f"genes with age q<0.05: {np.sum(multipletests(2*stats.t.sf(np.abs(age_t), dof), method='fdr_bh')[1] < .05)}")

# ---- 3. disease statistics, raw vs adjusted
def disease_t(task, adjust):
    Ys, Ds = [], []
    for k, (g, (df, y, t)) in enumerate([(g, v) for g, v in S.items() if v[2] == task]):
        X = zref(df.T.values.astype(float), y); cols = df.columns
        cov = [y.astype(float)]
        if adjust and task == "RA":
            cov += [np.array([num(M[g][c].get("age")) for c in cols]), np.array([sexcode(M[g][c].get("gender")) for c in cols])]
        if adjust and task == "ALS":
            cov += [np.array([sexcode(M[g][c].get("sex")) for c in cols])]
        Ys.append(X); Ds.append(np.column_stack(cov + [np.full(len(y), k)]))
    Y = np.concatenate(Ys); D = np.concatenate(Ds)
    if len(set(D[:, -1])) == 1: D = D[:, :-1]
    D = np.column_stack([np.ones(len(D)), D])
    ok = ~np.isnan(D).any(1)
    t, dof = ols_t(Y[ok], D[ok], 1)
    q = multipletests(2 * stats.t.sf(np.abs(t), dof), method="fdr_bh")[1]
    return t, q

R = {a: {t: disease_t(t, a) for t in ("ALS", "RA", "SLE")} for a in (False, True)}

def shared(res):
    up = np.all([(q < .05) & (t > 0) for t, q in res], axis=0)
    dn = np.all([(q < .05) & (t < 0) for t, q in res], axis=0)
    return int(up.sum()), int(dn.sum())

rho = lambda a, b: stats.spearmanr(a, b)[0]
print("\n--- 2. similarity to ageing signature (rho with age t) ---")
for adj in (False, True):
    print(f"  {'adjusted' if adj else 'raw     '}: " + ", ".join(f"{t} {rho(R[adj][t][0], age_t):+.2f}" for t in ("ALS", "RA", "SLE")))
for t, (g, k) in {"AD (cases vs ctrl)": ("GSE63060", 0), "PD": ("GSE99039", 0)}.items():
    df, y, _ = S[g]; X = zref(df.T.values.astype(float), y)
    tt = stats.ttest_ind(X[y == 1], X[y == 0], equal_var=False)[0]
    print(f"  reference {t}: {rho(np.nan_to_num(tt), age_t):+.2f}")

print("\n--- 3/4. effect of adjustment ---")
for adj in (False, True):
    r = R[adj]; u, d = shared([r[t] for t in ("ALS", "RA", "SLE")])
    print(f"  {'adjusted (RA: age+sex, ALS: sex)' if adj else 'raw':<34} ALS-RA rho {rho(r['ALS'][0], r['RA'][0]):.2f} | "
          f"ALS-SLE {rho(r['ALS'][0], r['SLE'][0]):.2f} | RA sig genes {np.sum(r['RA'][1]<.05)} | shared {u+d} (up {u}, down {d})")

print("\n--- 5. remove ageing component from each disease t-vector ---")
def resid(t):
    b = np.polyfit(age_t, t, 1); return t - np.polyval(b, age_t)
r = R[True]
ra, al, sl = resid(r["RA"][0]), resid(r["ALS"][0]), resid(r["SLE"][0])
print(f"  ALS-RA rho {rho(al, ra):.2f} | ALS-SLE {rho(al, sl):.2f} | RA-SLE {rho(ra, sl):.2f}")

# which shared genes survive adjustment
up0 = shared([R[False][t] for t in ("ALS", "RA", "SLE")])
pickle.dump({"age_t": age_t, "R": R, "genes": genes}, open("out/covariates.pkl", "wb"))
for gname in ["C9orf72", "LY96", "TBK1", "BRI3", "SARM1", "ATXN2", "GLG1", "SFT2D1", "FRAT1"]:
    i = np.where(genes == gname)[0]
    if len(i):
        i = i[0]
        print(f"  {gname:<8} age t {age_t[i]:+5.1f} | RA t raw {R[False]['RA'][0][i]:+5.1f} -> adj {R[True]['RA'][0][i]:+5.1f} | ALS t raw {R[False]['ALS'][0][i]:+5.1f} -> adj {R[True]['ALS'][0][i]:+5.1f}")
