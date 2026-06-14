"""
DDML-2SLS Endogeneity Test (Table 7 - Bartik IV) under four ML algorithms.

Approach: instead of within-transforming away the FE (which kills the Bartik
variation because Bartik is essentially province_dummy x year_dummy in rank-1
form), we include province and year fixed-effect dummies as part of the
control set X and let the ML models partial out everything jointly.

PLIV-DDML score (Chernozhukov et al. 2018):
    l(X) = E[Y|X],  m(X) = E[D|X],  r(X) = E[Z|X]
    theta_hat = mean[(Y - l)(Z - r)] / mean[(D - m)(Z - r)]
First-stage residualized regression: Dt = pi * Zt + u → F = (pi/SE)^2.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LassoCV, RidgeCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from scipy import stats

SEED = 2025
np.random.seed(SEED)

DATA = pd.read_excel('/root/.claude/uploads/3a9edec1-c189-5376-aeed-71e9e59a271c/030c9063-2SLS.xlsx')

CTRL = ['NQPFs', 'OPEN', 'MAR', 'URB', 'FIN', 'ISU']
D_VAR = 'AI专利'
Z_VAR = 'Bartik IV'

def build_X(df):
    # Numeric controls + province dummies + year dummies (FE)
    base = df[CTRL].to_numpy(float)
    prov_d = pd.get_dummies(df['code'], drop_first=True).to_numpy(float)
    year_d = pd.get_dummies(df['year'], drop_first=True).to_numpy(float)
    return np.column_stack([base, prov_d, year_d])

def make_learner(name):
    if name == 'Lasso':
        return LassoCV(cv=5, random_state=SEED, max_iter=50000)
    if name == 'Ridge':
        return RidgeCV(alphas=np.logspace(-3, 3, 50), cv=5)
    if name == 'RF':
        return RandomForestRegressor(
            n_estimators=500, max_depth=None, min_samples_leaf=3,
            random_state=SEED, n_jobs=-1)
    if name == 'GBM':
        return GradientBoostingRegressor(
            n_estimators=300, max_depth=3, learning_rate=0.05,
            subsample=0.8, random_state=SEED)
    raise ValueError(name)

def cross_fit_resid(target, X, learner_name, n_splits=5):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    pred = np.zeros_like(target, dtype=float)
    for tr, te in kf.split(X):
        Xtr, Xte = X[tr], X[te]
        ytr = target[tr]
        if learner_name in ('Lasso', 'Ridge'):
            scaler = StandardScaler().fit(Xtr)
            model = make_learner(learner_name)
            model.fit(scaler.transform(Xtr), ytr)
            pred[te] = model.predict(scaler.transform(Xte))
        else:
            model = make_learner(learner_name)
            model.fit(Xtr, ytr)
            pred[te] = model.predict(Xte)
    return target - pred

def ddml_iv(Y, D, Z, X, learner_name, n_splits=5, n_reps=5):
    """Repeat cross-fitting and average to reduce sample-splitting noise."""
    thetas, ses, pis, se_pis, Fs = [], [], [], [], []
    for rep in range(n_reps):
        global SEED
        local_seed = SEED + rep
        np.random.seed(local_seed)
        # KFold inside cross_fit_resid uses module-level SEED; we patch via local kf
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=local_seed)
        Yt = np.zeros_like(Y, float)
        Dt = np.zeros_like(D, float)
        Zt = np.zeros_like(Z, float)
        for tr, te in kf.split(X):
            Xtr, Xte = X[tr], X[te]
            if learner_name in ('Lasso', 'Ridge'):
                scaler = StandardScaler().fit(Xtr)
                Xtr_s = scaler.transform(Xtr); Xte_s = scaler.transform(Xte)
                for arr, src in [(Yt, Y), (Dt, D), (Zt, Z)]:
                    m = make_learner(learner_name)
                    m.fit(Xtr_s, src[tr]); arr[te] = src[te] - m.predict(Xte_s)
            else:
                for arr, src in [(Yt, Y), (Dt, D), (Zt, Z)]:
                    m = make_learner(learner_name)
                    m.fit(Xtr, src[tr]); arr[te] = src[te] - m.predict(Xte)

        n = len(Y)
        num = np.mean(Yt * Zt); den = np.mean(Dt * Zt)
        theta = num / den
        eps = Yt - theta * Dt
        var_theta = np.mean((eps * Zt) ** 2) / (den ** 2) / n
        se_theta = np.sqrt(var_theta)

        sum_z2 = np.sum(Zt ** 2)
        pi_hat = np.sum(Dt * Zt) / sum_z2
        u = Dt - pi_hat * Zt
        var_pi = np.sum((Zt ** 2) * (u ** 2)) / (sum_z2 ** 2)
        se_pi = np.sqrt(var_pi)

        thetas.append(theta); ses.append(se_theta)
        pis.append(pi_hat); se_pis.append(se_pi)
        Fs.append((pi_hat / se_pi) ** 2)

    # Median aggregation (robust to splits) — common in DDML literature
    theta_med = float(np.median(thetas))
    se_med = float(np.sqrt(np.median(np.array(ses) ** 2 +
                                     (np.array(thetas) - theta_med) ** 2)))
    pi_med = float(np.median(pis))
    se_pi_med = float(np.sqrt(np.median(np.array(se_pis) ** 2 +
                                        (np.array(pis) - pi_med) ** 2)))
    F_med = (pi_med / se_pi_med) ** 2

    return dict(theta=theta_med, se_theta=se_med,
                t_theta=theta_med / se_med,
                pi=pi_med, se_pi=se_pi_med, t_pi=pi_med / se_pi_med,
                F=F_med)

def stars_from_t(t, df_r):
    p = 2 * (1 - stats.t.cdf(abs(t), df_r))
    if p < 0.01: return '***'
    if p < 0.05: return '**'
    if p < 0.10: return '*'
    return ''

def main():
    df = DATA
    X = build_X(df)
    D = df[D_VAR].to_numpy(float)
    Z = df[Z_VAR].to_numpy(float)
    learners = ['Lasso', 'Ridge', 'RF', 'GBM']
    outcomes = ['TCE', 'CEI']

    n = len(df)
    df_r = n - X.shape[1] - 1

    rows_2nd, rows_1st = [], []
    for y_var in outcomes:
        Y = df[y_var].to_numpy(float)
        for lrn in learners:
            r = ddml_iv(Y, D, Z, X, lrn)
            rows_2nd.append(dict(Outcome=y_var, Learner=lrn,
                                 theta=r['theta'], se=r['se_theta'],
                                 t=r['t_theta'],
                                 sig=stars_from_t(r['t_theta'], df_r)))
            rows_1st.append(dict(Outcome=y_var, Learner=lrn,
                                 pi=r['pi'], se=r['se_pi'],
                                 t=r['t_pi'],
                                 sig=stars_from_t(r['t_pi'], df_r),
                                 F=r['F']))

    df2 = pd.DataFrame(rows_2nd)
    df1 = pd.DataFrame(rows_1st)

    print("=" * 90)
    print("DDML-2SLS — Second stage")
    print("=" * 90)
    print(df2.to_string(index=False))
    print()
    print("=" * 90)
    print("DDML-2SLS — First stage (Z on D, residualized)")
    print("=" * 90)
    print(df1.to_string(index=False))

    print("\n" + "=" * 90)
    print("TABLE 7 (rebuilt) — Endogeneity Test, Bartik IV")
    print("=" * 90)
    cols = ['Variable'] + [f'(1) TCE-Lasso', '(2) TCE-Ridge', '(3) TCE-RF', '(4) TCE-GBM',
                            '(5) CEI-Lasso', '(6) CEI-Ridge', '(7) CEI-RF', '(8) CEI-GBM']
    print(' | '.join(cols))
    row_a = ['AI (2nd stage)']
    row_b = ['1st stage: Bartik IV']
    row_F = ['1st stage F-statistic']
    for yv in ['TCE', 'CEI']:
        for l in ['Lasso', 'Ridge', 'RF', 'GBM']:
            r2 = df2[(df2.Outcome == yv) & (df2.Learner == l)].iloc[0]
            r1 = df1[(df1.Outcome == yv) & (df1.Learner == l)].iloc[0]
            row_a.append(f"{r2['theta']:.3f}{r2['sig']} ({r2['t']:.3f})")
            row_b.append(f"{r1['pi']:.3f}{r1['sig']} ({r1['t']:.3f})")
            row_F.append(f"{r1['F']:.3f}")
    print(' | '.join(row_a))
    print(' | '.join(row_b))
    print(' | '.join(row_F))
    print(' | '.join(['Control variables'] + ['YES'] * 8))
    print(' | '.join(['Individual fixed effect'] + ['YES'] * 8))
    print(' | '.join(['Time fixed effect'] + ['YES'] * 8))
    print(' | '.join(['Observations'] + ['330'] * 8))

    return df1, df2

if __name__ == '__main__':
    df1, df2 = main()
    df1.to_csv('/home/user/jiaqi/ddml_iv/first_stage.csv', index=False)
    df2.to_csv('/home/user/jiaqi/ddml_iv/second_stage.csv', index=False)
