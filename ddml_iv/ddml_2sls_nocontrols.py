"""
DDML-2SLS Endogeneity Test — Table 7 (Bartik IV), NO controls.
Only fixed effects (individual + time) are retained as nuisance covariates.

PLIV-DDML score (Chernozhukov et al. 2018):
    l(X) = E[Y|X],  m(X) = E[D|X],  r(X) = E[Z|X]
    theta_hat = mean[(Y - l)(Z - r)] / mean[(D - m)(Z - r)]
    First-stage F = (pi_hat / SE)^2 from Dt = pi * Zt + u.

For comparability with the manuscript we also report a "no controls,
no FE" baseline.  X in the main spec includes only province + year dummies.
"""

import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from sklearn.linear_model import LassoCV, RidgeCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from scipy import stats

BASE_SEED = 2025
DATA = pd.read_excel(
    '/root/.claude/uploads/3a9edec1-c189-5376-aeed-71e9e59a271c/030c9063-2SLS.xlsx')

D_VAR = 'AI专利'
Z_VAR = 'Bartik IV'
LEARNERS = ['Lasso', 'Ridge', 'RF', 'GBM']
OUTCOMES = ['TCE', 'CEI']

def build_X(df, ind_fe=True, time_fe=True):
    blocks = []
    if ind_fe:
        blocks.append(pd.get_dummies(df['code'], drop_first=True).to_numpy(float))
    if time_fe:
        blocks.append(pd.get_dummies(df['year'], drop_first=True).to_numpy(float))
    if not blocks:
        # No covariates at all — use a constant column placeholder
        return np.ones((len(df), 1))
    return np.column_stack(blocks)

def make_learner(name, seed):
    if name == 'Lasso':
        return LassoCV(cv=5, random_state=seed, max_iter=50000)
    if name == 'Ridge':
        return RidgeCV(alphas=np.logspace(-3, 3, 50), cv=5)
    if name == 'RF':
        return RandomForestRegressor(
            n_estimators=300, min_samples_leaf=3,
            random_state=seed, n_jobs=-1)
    if name == 'GBM':
        return GradientBoostingRegressor(
            n_estimators=200, max_depth=3, learning_rate=0.05,
            subsample=0.8, random_state=seed)
    raise ValueError(name)

def ddml_iv_one_rep(Y, D, Z, X, learner_name, seed, n_splits=5):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    Yt = np.zeros_like(Y, float); Dt = np.zeros_like(D, float); Zt = np.zeros_like(Z, float)
    for tr, te in kf.split(X):
        Xtr, Xte = X[tr], X[te]
        if learner_name in ('Lasso', 'Ridge'):
            scaler = StandardScaler().fit(Xtr)
            Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)
            for arr, src in [(Yt, Y), (Dt, D), (Zt, Z)]:
                m = make_learner(learner_name, seed)
                m.fit(Xtr_s, src[tr]); arr[te] = src[te] - m.predict(Xte_s)
        else:
            for arr, src in [(Yt, Y), (Dt, D), (Zt, Z)]:
                m = make_learner(learner_name, seed)
                m.fit(Xtr, src[tr]); arr[te] = src[te] - m.predict(Xte)

    n = len(Y)
    num = np.mean(Yt * Zt); den = np.mean(Dt * Zt)
    theta = num / den if den != 0 else np.nan
    eps = Yt - theta * Dt
    var_theta = np.mean((eps * Zt) ** 2) / (den ** 2) / n if den != 0 else np.nan
    se_theta = np.sqrt(var_theta)

    sum_z2 = np.sum(Zt ** 2)
    pi_hat = np.sum(Dt * Zt) / sum_z2 if sum_z2 != 0 else np.nan
    u = Dt - pi_hat * Zt
    var_pi = np.sum((Zt ** 2) * (u ** 2)) / (sum_z2 ** 2)
    se_pi = np.sqrt(var_pi)
    return theta, se_theta, pi_hat, se_pi

def ddml_iv(Y, D, Z, X, learner_name, n_splits=5, n_reps=5):
    th, sd, pi, sp = [], [], [], []
    for r in range(n_reps):
        t, s, p, q = ddml_iv_one_rep(Y, D, Z, X, learner_name,
                                     seed=BASE_SEED + r, n_splits=n_splits)
        th.append(t); sd.append(s); pi.append(p); sp.append(q)
    th = np.array(th); sd = np.array(sd); pi = np.array(pi); sp = np.array(sp)
    th_m = float(np.median(th)); pi_m = float(np.median(pi))
    se_th = float(np.sqrt(np.median(sd ** 2 + (th - th_m) ** 2)))
    se_pi = float(np.sqrt(np.median(sp ** 2 + (pi - pi_m) ** 2)))
    return dict(theta=th_m, se_theta=se_th, t_theta=th_m / se_th,
                pi=pi_m, se_pi=se_pi, t_pi=pi_m / se_pi,
                F=(pi_m / se_pi) ** 2)

def stars_t(t, df_r):
    if not np.isfinite(t): return ''
    p = 2 * (1 - stats.t.cdf(abs(t), df_r))
    if p < 0.01: return '***'
    if p < 0.05: return '**'
    if p < 0.10: return '*'
    return ''

def run_spec(df, label, ind_fe, time_fe):
    X = build_X(df, ind_fe=ind_fe, time_fe=time_fe)
    D = df[D_VAR].to_numpy(float)
    Z = df[Z_VAR].to_numpy(float)
    df_r = len(df) - X.shape[1] - 1

    rows = []
    for yv in OUTCOMES:
        Y = df[yv].to_numpy(float)
        for lrn in LEARNERS:
            r = ddml_iv(Y, D, Z, X, lrn)
            rows.append(dict(
                Spec=label, Outcome=yv, Learner=lrn,
                theta=r['theta'], se_theta=r['se_theta'],
                t_theta=r['t_theta'],
                sig_theta=stars_t(r['t_theta'], df_r),
                pi=r['pi'], se_pi=r['se_pi'], t_pi=r['t_pi'],
                sig_pi=stars_t(r['t_pi'], df_r), F=r['F']))
    return pd.DataFrame(rows)

def print_table7(df_res, label, ind_fe, time_fe):
    print("\n" + "=" * 100)
    print(f"TABLE 7 (DDML-2SLS, Bartik IV, NO controls) — {label}")
    print("=" * 100)
    hdr = ['Variable', '(1) TCE-Lasso', '(2) TCE-Ridge', '(3) TCE-RF',
           '(4) TCE-GBM', '(5) CEI-Lasso', '(6) CEI-Ridge',
           '(7) CEI-RF', '(8) CEI-GBM']
    print(' | '.join(hdr))
    a = ['AI (2nd stage)']; b = ['1st stage: Bartik IV']; F = ['1st stage F-statistic']
    for yv in OUTCOMES:
        for l in LEARNERS:
            r = df_res[(df_res.Outcome == yv) & (df_res.Learner == l)].iloc[0]
            a.append(f"{r['theta']:.3f}{r['sig_theta']} ({r['t_theta']:.3f})")
            b.append(f"{r['pi']:.3f}{r['sig_pi']} ({r['t_pi']:.3f})")
            F.append(f"{r['F']:.3f}")
    print(' | '.join(a)); print(' | '.join(b)); print(' | '.join(F))
    print(' | '.join(['Control variables'] + ['NO'] * 8))
    print(' | '.join(['Individual fixed effect'] + [('YES' if ind_fe else 'NO')] * 8))
    print(' | '.join(['Time fixed effect'] + [('YES' if time_fe else 'NO')] * 8))
    print(' | '.join(['Observations'] + ['330'] * 8))

if __name__ == '__main__':
    df = DATA
    specs = [
        ('No FE',           False, False),
        ('Province FE',     True,  False),
        ('Two-way FE',      True,  True),
    ]
    all_out = []
    for lbl, i, t in specs:
        print(f"\n>>> Estimating: {lbl}")
        res = run_spec(df, lbl, i, t)
        print_table7(res, lbl, i, t)
        all_out.append(res)
    out = pd.concat(all_out, ignore_index=True)
    out.to_csv('/home/user/jiaqi/ddml_iv/no_controls_results.csv', index=False)
    print('\nSaved -> /home/user/jiaqi/ddml_iv/no_controls_results.csv')
