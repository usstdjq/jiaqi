"""Build a Table 7 Excel workbook from the DDML-2SLS results."""
import pandas as pd
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, Border, Side

res = pd.read_csv('/home/user/jiaqi/ddml_iv/all_results.csv')

LEARNERS = ['Lasso', 'Ridge', 'RF', 'GBM']
OUTCOMES = ['TCE', 'CEI']

def fmt(theta, t, sig):
    return f"{theta:.3f}{sig}\n({t:.3f})"

def build_sheet(ws, spec_label, ind_fe, time_fe):
    sub = res[res.Spec == spec_label]
    border = Border(left=Side(style='thin'), right=Side(style='thin'),
                    top=Side(style='thin'), bottom=Side(style='thin'))
    headers = ['Variable'] + [f"({i+1}) {y}-{l}"
                              for i, (y, l) in enumerate([(y, l) for y in OUTCOMES for l in LEARNERS])]
    for j, h in enumerate(headers, 1):
        c = ws.cell(row=1, column=j, value=h)
        c.font = Font(bold=True)
        c.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
        c.border = border

    row_labels = [
        'AI (2nd stage)',
        '1st stage: Bartik IV',
        '1st stage F-statistic',
        'Control variables',
        'Individual fixed effect',
        'Time fixed effect',
        'Observations',
    ]

    # Row 2: AI (2nd stage)
    ws.cell(row=2, column=1, value=row_labels[0]).font = Font(bold=True)
    # Row 3: 1st stage
    ws.cell(row=3, column=1, value=row_labels[1]).font = Font(bold=True)
    # Row 4: F-stat
    ws.cell(row=4, column=1, value=row_labels[2]).font = Font(bold=True)
    col = 2
    for y in OUTCOMES:
        for l in LEARNERS:
            r = sub[(sub.Outcome == y) & (sub.Learner == l)].iloc[0]
            ws.cell(row=2, column=col,
                    value=fmt(r['theta'], r['t_theta'], r['sig_theta']))
            ws.cell(row=3, column=col,
                    value=fmt(r['pi'], r['t_pi'], r['sig_pi']))
            ws.cell(row=4, column=col, value=round(r['F'], 3))
            for rr in (2, 3, 4):
                ws.cell(row=rr, column=col).alignment = Alignment(
                    horizontal='center', vertical='center', wrap_text=True)
                ws.cell(row=rr, column=col).border = border
            col += 1

    # Static rows
    static = [
        ('Control variables', ['YES'] * 8),
        ('Individual fixed effect', ['YES' if ind_fe else 'NO'] * 8),
        ('Time fixed effect', ['YES' if time_fe else 'NO'] * 8),
        ('Observations', [330] * 8),
    ]
    for i, (lbl, vals) in enumerate(static, start=5):
        ws.cell(row=i, column=1, value=lbl).font = Font(bold=True)
        ws.cell(row=i, column=1).border = border
        for j, v in enumerate(vals, start=2):
            ws.cell(row=i, column=j, value=v)
            ws.cell(row=i, column=j).alignment = Alignment(horizontal='center')
            ws.cell(row=i, column=j).border = border
        ws.cell(row=i, column=1).alignment = Alignment(horizontal='left')

    ws.cell(row=2, column=1).border = border
    ws.cell(row=3, column=1).border = border
    ws.cell(row=4, column=1).border = border

    # Column widths
    ws.column_dimensions['A'].width = 26
    for col_idx in range(2, 10):
        ws.column_dimensions[chr(64 + col_idx)].width = 18

    # Row heights for double-line cells
    ws.row_dimensions[1].height = 32
    ws.row_dimensions[2].height = 38
    ws.row_dimensions[3].height = 38

    # Note
    note_row = 10
    ws.cell(row=note_row, column=1, value=(
        f"Notes: DDML-PLIV (Chernozhukov et al. 2018), 5-fold cross-fitting "
        f"× 3 reps, median-aggregated. ***, **, * = significance at 1%, 5%, 10%. "
        f"t-stats in brackets. Spec: {spec_label}."
    ))
    ws.merge_cells(start_row=note_row, start_column=1, end_row=note_row, end_column=9)
    ws.cell(row=note_row, column=1).alignment = Alignment(wrap_text=True, vertical='top')

wb = Workbook()
wb.remove(wb.active)

specs = [
    ('Two-way FE', True, True, 'Table 7 - Two-way FE (manuscript spec)'),
    ('Province FE only', True, False, 'Table 7 - Province FE only'),
    ('Controls only', False, False, 'Table 7 - Controls only (no FE)'),
]
for spec_label, ind_fe, time_fe, sheet_name in specs:
    ws = wb.create_sheet(title=sheet_name[:31])
    build_sheet(ws, spec_label, ind_fe, time_fe)

# Add a summary diagnostic sheet
ws = wb.create_sheet(title='Diagnostics')
ws.cell(row=1, column=1, value='Diagnostic — why the Bartik IV is weak under two-way FE').font = Font(bold=True, size=12)
diag_text = [
    '',
    'Raw Pearson correlations with Bartik IV:',
    '  AI patents (endogenous):  0.381',
    '  NQPFs (control):           0.458',
    '  OPEN  (control):           0.433',
    '  MAR   (control):           0.372',
    '  URB   (control):           0.696',
    '  FIN   (control):           0.645',
    '  ISU   (control):           0.584',
    '',
    'The Bartik instrument is more strongly correlated with the six controls than with',
    'the endogenous AI variable. The DDML procedure partials out X = (controls, FE)',
    'before computing the residualized first stage, which removes most of the IV signal.',
    '',
    'Linear OLS first-stage F-statistic on Bartik IV (regressing AI on controls + Bartik):',
    '  No FE, no controls:       F = 55.62',
    '  Controls only:            F = 0.68',
    '  Province FE + controls:   F = 33.11',
    '  Two-way FE + controls:    F = 0.002',
    '',
    'The Bartik IV is structurally close to a rank-1 product (province-level × year-level',
    'factors); two-way fixed effects therefore absorb almost all of its variation.',
    '',
    'Implication: under the spec literally reported in the manuscript (Individual FE = YES,',
    'Time FE = YES), the Bartik IV cannot survive partialling-out, so DDML-PLIV estimates',
    'are very imprecise (F < 8). Province-FE-only matches the magnitudes/F-stats in the',
    'manuscript more closely and is the spec most consistent with the canonical shift-share',
    'Bartik identification strategy.',
]
for i, line in enumerate(diag_text, start=2):
    ws.cell(row=i, column=1, value=line)
ws.column_dimensions['A'].width = 100

out_path = '/home/user/jiaqi/ddml_iv/Table7_DDML_2SLS.xlsx'
wb.save(out_path)
print('Saved:', out_path)
