"""
Two-way Fixed Effects Model (双向固定效应模型)
Dependent variable: NQPFs
Independent variable: STF
Controls: ISU, OPEN, MAR, URB, SIZE
Fixed effects: province (entity) + year (time)
"""

import pandas as pd
import numpy as np
from linearmodels.panel import PanelOLS
import warnings
warnings.filterwarnings('ignore')

# === 1. Load data ===
df = pd.read_excel('/root/.claude/uploads/f1d8632d-6445-4d87-acd8-791d11073e45/72f3d50b-your_data.xlsx')

print("=" * 80)
print("数据概览 (Data Overview)")
print("=" * 80)
print(f"样本量 N = {df.shape[0]}")
print(f"省份数 = {df['province'].nunique()}")
print(f"年份范围 = {df['year'].min()} - {df['year'].max()}")
print()

# === 2. Descriptive statistics ===
vars_used = ['NQPFs', 'STF', 'ISU', 'OPEN', 'MAR', 'URB', 'SIZE']
print("=" * 80)
print("描述性统计 (Descriptive Statistics)")
print("=" * 80)
desc = df[vars_used].describe().T[['count', 'mean', 'std', 'min', 'max']]
desc.columns = ['N', 'Mean', 'S.D.', 'Min', 'Max']
print(desc.round(4).to_string())
print()

# === 3. Set panel index ===
df_panel = df.set_index(['province', 'year'])

# === 4. Build models progressively ===
y = df_panel['NQPFs']
controls = ['ISU', 'OPEN', 'MAR', 'URB', 'SIZE']

# Model 1: STF only, two-way FE
X1 = df_panel[['STF']]
m1 = PanelOLS(y, X1, entity_effects=True, time_effects=True).fit(cov_type='clustered', cluster_entity=True)

# Model 2: STF + controls, two-way FE
X2 = df_panel[['STF'] + controls]
m2 = PanelOLS(y, X2, entity_effects=True, time_effects=True).fit(cov_type='clustered', cluster_entity=True)

# === 5. Print full results for Model 2 ===
print("=" * 80)
print("主回归结果：双向固定效应模型 (Two-way Fixed Effects)")
print("被解释变量: NQPFs   核心解释变量: STF")
print("控制变量: ISU, OPEN, MAR, URB, SIZE")
print("聚类标准误: province层面")
print("=" * 80)
print(m2)
print()

# === 6. Side-by-side summary ===
def extract(model, varname):
    if varname in model.params.index:
        coef = model.params[varname]
        se = model.std_errors[varname]
        t = model.tstats[varname]
        p = model.pvalues[varname]
        star = '***' if p < 0.01 else ('**' if p < 0.05 else ('*' if p < 0.1 else ''))
        return f"{coef:>8.4f}{star:<3}", f"({se:>.4f})", f"[t={t:.3f}, p={p:.4f}]"
    return ('', '', '')

print("=" * 80)
print("回归结果对比 (Model 1: 无控制变量 | Model 2: 含控制变量)")
print("=" * 80)
header = f"{'变量':<10}{'Model (1)':<35}{'Model (2)':<35}"
print(header)
print("-" * 80)
for v in ['STF'] + controls:
    c1 = extract(m1, v)
    c2 = extract(m2, v)
    print(f"{v:<10}{c1[0]+' '+c1[1]:<35}{c2[0]+' '+c2[1]:<35}")
print("-" * 80)
print(f"{'省份FE':<10}{'YES':<35}{'YES':<35}")
print(f"{'年份FE':<10}{'YES':<35}{'YES':<35}")
print(f"{'N':<10}{int(m1.nobs):<35}{int(m2.nobs):<35}")
print(f"{'R² (within)':<10}{m1.rsquared_within:<35.4f}{m2.rsquared_within:<35.4f}")
print(f"{'R² (overall)':<10}{m1.rsquared_overall:<35.4f}{m2.rsquared_overall:<35.4f}")
print(f"{'F-stat':<10}{m1.f_statistic.stat:<35.4f}{m2.f_statistic.stat:<35.4f}")
print(f"{'F p-value':<10}{m1.f_statistic.pval:<35.4f}{m2.f_statistic.pval:<35.4f}")
print("-" * 80)
print("注: *** p<0.01, ** p<0.05, * p<0.1，括号内为聚类稳健标准误")
print()

# === 7. Correlation matrix ===
print("=" * 80)
print("相关系数矩阵 (Correlation Matrix)")
print("=" * 80)
print(df[vars_used].corr().round(3).to_string())
