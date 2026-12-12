"""analysis_r1c/*.json -> numbers_r1c.tex (rc... macros) and tables/table_r1c.tex (Supplementary Table S6).
Usage: python make_numbers_r1c.py <analysis_r1c_dir> <analysis_r1_dir> <out_dir>"""
import csv, json, sys
import numpy as np
S, S1, O = sys.argv[1:4]
R = json.load(open(f'{S}/controls.json')); mac = []
def M(n, v):
    assert n.isalpha(), n
    mac.append('\\newcommand{\\%s}{%s}' % (n, v))
def f(x, d):
    s = f'{x:.{d}f}'
    return s[1:] if s.startswith('-') and float(s) == 0 else s
# network of the main analysis, with and without the dobutamine states
rows = list(csv.DictReader(open(f'{S1}/delta_pop_base.csv')))
def net(sel, t, p):
    r = [x for x in rows if sel(x)]; a = np.array([x['animal'] for x in r])
    u, v = np.array([float(x[t]) for x in r]), np.array([float(x[p]) for x in r])
    rng = np.random.RandomState(0); ud = np.unique(a); w = {d: np.where(a == d)[0] for d in ud}; b = []
    for _ in range(2000):
        m = np.concatenate([w[d] for d in rng.choice(ud, len(ud))]); b.append(np.corrcoef(u[m], v[m])[0, 1])
    return np.corrcoef(u, v)[0, 1], np.percentile(b, 2.5), np.percentile(b, 97.5), len(r)
for lab, t, p in (('Sys', 'dsys_t', 'dsys_p'), ('Dp', 'ddp_pct_t', 'ddp_pct_p')):
    for s, sel in (('All', lambda x: True), ('NoDob', lambda x: x['interv'] not in ('dobutamine', 'lbbbdob'))):
        r, lo, hi, n = net(sel, t, p); M(f'rcNet{s}{lab}R', f(r, 2)); M(f'rcNet{s}{lab}Lo', f(lo, 2)); M(f'rcNet{s}{lab}Hi', f(hi, 2))
    M(f'rcNetN{lab}', n)
NM = {'all': 'Full', 'period': 'Per', 'noperiod': 'Amp'}; KN = {'ridge': 'R', 'gbr': 'G'}
SN = {'all_recs': 'All', 'no_dobutamine': 'NoDob'}; QN = {'sys': 'Sys', 'dp': 'Dp'}
for a, A in NM.items():
    for k, K in KN.items():
        for s, Sx in SN.items():
            for q, Q in QN.items():
                v = R[f'B_{a}_{k}_{s}_{q}']; n = f'rc{A}{K}{Sx}{Q}'
                M(n + 'R', f(v['r'], 2)); M(n + 'Lo', f(v['r_ci'][0], 2)); M(n + 'Hi', f(v['r_ci'][1], 2))
                M(n + 'D', f(v['dmae'], 1)); M(n + 'DLo', f(v['dmae_ci'][0], 1)); M(n + 'DHi', f(v['dmae_ci'][1], 1))
M('rcNAll', R['B_all_ridge_all_recs_sys']['n']); M('rcNNoDob', R['B_all_ridge_no_dobutamine_sys']['n'])
M('rcFracSys', f(100 * R['A_random']['frac_sys_above_null'], 0)); M('rcFracDp', f(100 * R['A_random']['frac_dp_above_null'], 0))
M('rcNMulti', R['A_dogs_multi_baseline'])
for k, n in (('sys_ccc', 'SysCcc'), ('sys_null', 'SysNull'), ('dp_ccc', 'DpCcc'), ('dp_null', 'DpNull'), ('r_sys', 'RSys'), ('r_dp', 'RDp')):
    v = R['A_random'][k]; M(f'rcAnch{n}', f(v['median'], 2)); M(f'rcAnch{n}Lo', f(v['p2'], 2)); M(f'rcAnch{n}Hi', f(v['p97'], 2))
# verdicts computed from the data (the text quotes these macros and makes no fixed claim)
M('rcNNoDobBetter', len([1 for a in NM for k in KN for q in QN if R[f'B_{a}_{k}_no_dobutamine_{q}']['dmae_ci'][1] < 0])); M('rcNNoDobTests', len(NM) * len(KN) * len(QN))
M('rcNNoDobWorse', len([1 for a in NM for k in KN for q in QN if R[f'B_{a}_{k}_no_dobutamine_{q}']['dmae_ci'][0] > 0])); M('rcNAllWorse', len([1 for a in NM for k in KN for q in QN if R[f'B_{a}_{k}_all_recs_{q}']['dmae_ci'][0] > 0]))
M('rcNAllBetter', len([1 for a in NM for k in KN for q in QN if R[f'B_{a}_{k}_all_recs_{q}']['dmae_ci'][1] < 0]))
nd = lambda a, k, q: R[f'B_{a}_{k}_no_dobutamine_{q}']
lab = {'all': 'All features', 'period': 'Cycle length only', 'noperiod': 'Without length and peak'}
L = ['\\resizebox{\\textwidth}{!}{\\begin{tabular}{llcccccc}', '\\toprule',
     ' & & \\multicolumn{3}{c}{\\textbf{Systolic LVP}} & \\multicolumn{3}{c}{\\textbf{dP/dt$_{max}$}}\\\\', '\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}',
     '\\textbf{Features, recordings} & \\textbf{Model} & $r$ (CI) & $p$ & MAE diff.\\ (mmHg) & $r$ (CI) & $p$ & MAE diff.\\ (pp)\\\\', '\\midrule']
for D, tag in ((R, ''),):
    for a in NM:
        for s, sl in (('all_recs', 'all'), ('no_dobutamine', 'no dob.')):
            for k in KN:
                c = []
                for q in ('sys', 'dp'):
                    v = D[f'B_{a}_{k}_{s}_{q}']; pv = v['perm_p']
                    c += ['%s (%s to %s)' % (f(v['r'], 2), f(v['r_ci'][0], 2), f(v['r_ci'][1], 2)), '$<$0.001' if pv < .001 else f(pv, 3),
                          '%s (%s to %s)' % (f(v['dmae'], 1), f(v['dmae_ci'][0], 1), f(v['dmae_ci'][1], 1))]
                L.append(f'{lab[a]}, {sl}{tag} & {"ridge" if k == "ridge" else "boost."} & ' + ' & '.join(c) + '\\\\')
    if not tag: L.append('\\midrule')
L += ['\\bottomrule', '\\end{tabular}}']
open(f'{O}/tables/table_r1c.tex', 'w', encoding='utf-8', newline='\n').write('\n'.join(L) + '\n')
A = R['A_random']
for k, n in [('sys_ccc', 'rcAnchSysCcc'), ('sys_null', 'rcAnchSysNull'), ('dp_ccc', 'rcAnchDpCcc'), ('dp_null', 'rcAnchDpNull')]:
    M(n, f(A[k]['median'], 3)); M(n + 'Lo', f(A[k]['p2'], 2)); M(n + 'Hi', f(A[k]['p97'], 2))
open(f'{O}/numbers_r2c.tex', 'w', encoding='utf-8', newline='\n').write('\n'.join(mac) + '\n')
print('numbers_r1c', len(mac)); print('\n'.join(m for m in mac if 'rcNet' in m))
