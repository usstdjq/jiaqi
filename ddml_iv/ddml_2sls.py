"""
DDML-2SLS Endogeneity Test (Table 7 - Bartik IV) under four ML algorithms:
Lasso, Ridge, Random Forest, Gradient Boosting Machine.

Model: Partially Linear IV (PLIV, Chernozhukov et al. 2018)
    Y_it = theta * D_it + g(X_it) + alpha_i + lambda_t + eps_it
    D_it = m(X_it) + pi * Z_it + nu_it

Where:
    Y in {TCE, CEI}
    D = AI patents (endogenous)
    Z = Bartik IV (instrument)
    X = control variables (NQPFs, OPEN, MAR, URB, FIN, ISU)
    + Two-way fixed effects (province, year).

Procedure:
1. Two-way within transformation for FE (demean by province & year).
2. K-fold cross-fitting: ML predicts E[Y|X], E[D|X], E[Z|X] on out-of-fold data.
3. Residualize: Yt = Y - l_hat, Dt = D - m_hat, Zt = Z - r_hat.
4. 2nd-stage IV coefficient:
        theta_hat = sum(Yt * Zt) / sum(Dt * Zt)
5. First-stage coefficient on Z (residualized): pi_hat = sum(Dt * Zt) / sum(Zt^2)
   First-stage F-statistic = (pi_hat / SE(pi_hat))^2.
6. Standard errors via the influence-function/sandwich form for PLIV.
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

DATA_PATH = '/root/.claude/uploads/3a9edec1-c189-5376-aeed-71e9e59a271c/030c9063-2SLS.xlsx'
df = pd.read_excel(DATA_PATH)

# Variables
Y_VARS = ['CEI', 'TCE']
D_VAR = 'AI专利'
Z_VAR = 'Bartik IV'
CTRL = ['NQPFs', 'OPEN', 'MAR', 'URB', 'FIN', 'ISU']

# Two-way within transformation
def two_way_demean(s, panel_id, time_id):
    s = pd.Series(s).reset_index(drop=True)
    pi = pd.Series(panel_id).reset_index(drop=True)
    ti = pd.Series(time_id).reset_index(drop=True)
    grand = s.mean()
    panel_mean = s.groupby(pi).transform('mean')
    time_mean = s.groupby(ti).transform('mean')
    return (s - panel_mean - time_mean + grand).to_numpy()

def make_learner(name):
    if name == 'Lasso':
        return LassoCV(cv=5, random_state=SEED, max_iter=20000)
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

def cross_fitted_residuals(target, X, learner_name, n_splits=5):
    """Returns out-of-fold residuals e = target - E[target|X]."""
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

def ddml_iv(Y, D, Z, X, learner_name, n_splits=5):
    """Partially-linear IV via DDML cross-fitting."""
    Yt = cross_fitted_residuals(Y, X, learner_name, n_splits)
    Dt = cross_fitted_residuals(D, X, learner_name, n_splits)
    Zt = cross_fitted_residuals(Z, X, learner_name, n_splits)

    # Second-stage IV
    num = np.mean(Yt * Zt)
    den = np.mean(Dt * Zt)
    theta = num / den

    n = len(Y)
    eps = Yt - theta * Dt
    var_theta = np.mean((eps * Zt) ** 2) / (den ** 2) / n
    se_theta = np.sqrt(var_theta)
    t_theta = theta / se_theta

    # First-stage on residualized variables: Dt = pi * Zt + u
    pi_hat = np.sum(Dt * Zt) / np.sum(Zt ** 2)
    u = Dt - pi_hat * Zt
    n_eff = n
    # Heteroskedasticity-robust SE for pi
    sum_z2 = np.sum(Zt ** 2)
    var_pi = np.sum((Zt ** 2) * (u ** 2)) / (sum_z2 ** 2)
    se_pi = np.sqrt(var_pi)
    t_pi = pi_hat / se_pi
    F_stat = t_pi ** 2  # one endogenous regressor: F = t^2

    return {
        'theta': theta, 'se_theta': se_theta, 't_theta': t_theta,
        'pi': pi_hat, 'se_pi': se_pi, 't_pi': t_pi, 'F': F_stat,
    }

def stars(t, df_resid):
    p = 2 * (1 - stats.t.cdf(abs(t), df_resid))
    if p < 0.01: return '***'
    if p < 0.05: return '**'
    if p < 0.10: return '*'
    return ''

def run():
    panel_id = df['code'].to_numpy()
    time_id = df['year'].to_numpy()

    # Two-way demeaned versions
    D = two_way_demean(df[D_VAR].to_numpy(float), panel_id, time_id)
    Z = two_way_demean(df[Z_VAR].to_numpy(float), panel_id, time_id)
    X = np.column_stack([
        two_way_demean(df[c].to_numpy(float), panel_id, time_id) for c in CTRL
    ])
    Ys = {y: two_way_demean(df[y].to_numpy(float), panel_id, time_id) for y in Y_VARS}

    n = len(D)
    n_provinces = df['code'].nunique()
    n_years = df['year'].nunique()
    df_resid = n - n_provinces - n_years - len(CTRL) - 1

    learners = ['Lasso', 'Ridge', 'RF', 'GBM']
    rows_2nd = []
    rows_1st = []
    Fs = {}

    for y_var in Y_VARS:
        for lrn in learners:
            res = ddml_iv(Ys[y_var], D, Z, X, lrn)
            rows_2nd.append({
                'Outcome': y_var, 'Learner': lrn,
                'theta': res['theta'], 'se': res['se_theta'],
                't': res['t_theta'],
                'sig': stars(res['t_theta'], df_resid),
            })
            rows_1st.append({
                'Outcome': y_var, 'Learner': lrn,
                'pi': res['pi'], 'se': res['se_pi'],
                't': res['t_pi'],
                'sig': stars(res['t_pi'], df_resid),
                'F': res['F'],
            })
            Fs[(y_var, lrn)] = res['F']

    df2 = pd.DataFrame(rows_2nd)
    df1 = pd.DataFrame(rows_1st)
    return df1, df2

if __name__ == '__main__':
    df1, df2 = run()
    print("=" * 80)
    print("Second-stage: AI -> Y (DDML-IV, Bartik IV)")
    print("=" * 80)
    print(df2.to_string(index=False))
    print()
    print("=" * 80)
    print("First-stage on residualized variables (D ~ pi*Z)")
    print("=" * 80)
    print(df1.to_string(index=False))

    # Reproduce Table 7 layout
    print()
    print("=" * 80)
    print("TABLE 7 — Endogeneity Test (Bartik IV, 2SLS-DDML)")
    print("=" * 80)
    learners = ['Lasso', 'Ridge', 'RF', 'GBM']
    header = ['Variable'] + [f'TCE-{l}' for l in learners] + [f'CEI-{l}' for l in learners]
    print(' | '.join(header))

    def fmt_coef(row):
        return f"{row['theta']:.3f}{row['sig']} ({row['t']:.3f})"

    coef_row = ['AI (2nd stage)']
    for y_var in ['TCE', 'CEI']:
        for l in learners:
            r = df2[(df2.Outcome == y_var) & (df2.Learner == l)].iloc[0]
            coef_row.append(fmt_coef(r))
    print(' | '.join(coef_row))

    iv_row = ['1st stage: Bartik IV']
    f_row = ['1st stage F-statistic']
    for y_var in ['TCE', 'CEI']:
        for l in learners:
            r = df1[(df1.Outcome == y_var) & (df1.Learner == l)].iloc[0]
            iv_row.append(f"{r['pi']:.3f}{r['sig']} ({r['t']:.3f})")
            f_row.append(f"{r['F']:.3f}")
    print(' | '.join(iv_row))
    print(' | '.join(f_row))
