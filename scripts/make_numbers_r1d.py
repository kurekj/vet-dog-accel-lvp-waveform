r"""analysis_r1c/locked.json + rel_*.json -> numbers_r1d.tex (rd... macros), tables/table_r1d_{defs,wave,locked}.tex
Usage: python make_numbers_r1d.py <analysis_r1c_dir> <analysis_r1b_dir> <out_dir>.  No outcome is asserted here."""
import json, sys
C, B, O = sys.argv[1:4]
L = json.load(open(f'{C}/locked.json')); mac = []
def M(n, v):
    assert n.isalpha(), n
    mac.append('\\newcommand{\\%s}{%s}' % (n, v))
def f(x, d):
    s = f'{x:.{d}f}'
    return s[1:] if s.startswith('-') and float(s) == 0 else s
def ci(v, d): return f'{f(v[0], d)} to {f(v[1], d)}'
def out(name, rows): open(f'{O}/tables/{name}.tex', 'w', encoding='utf-8', newline='\n').write('\n'.join(rows) + '\n')
PR = {'nochange': 'Nul', 'ridge': 'Rid', 'ridge19': 'Rid', 'cycle': 'Cyc', 'network': 'Net', 'network_native': 'Nat'}
for k, v in L['n'].items(): M('rdN' + {'intervention': 'Int', 'repeat_baseline': 'Rep', 'intervention_nodob': 'NoDob'}[k], v)
for e in ('ridge19', 'cycle', 'network', 'network_native'):
    for s, sx in (('intervention', 'Int'), ('intervention_nodob', 'NoDob'), ('repeat_baseline', 'Rep')):
        for q, Q in (('sys', 'Sys'), ('dp', 'Dp')):
            v = L[f'{e}_{s}_{q}']; n = f'rd{PR[e]}{sx}{Q}'
            M(n + 'Mae', f(v['mae'], 1)); M(n + 'Null', f(v['mae_null'], 1)); M(n + 'D', f(v['dmae'], 1))
            M(n + 'DLo', f(v['dmae_ci'][0], 1)); M(n + 'DHi', f(v['dmae_ci'][1], 1)); M(n + 'Eq', f(v['dmae_eqdog'], 1))
            M(n + 'R', f(v['r'], 2)); M(n + 'RLo', f(v['r_ci'][0], 2)); M(n + 'RHi', f(v['r_ci'][1], 2)); M(n + 'Sl', f(v['slope'], 2))
for p, n in (('uwd', 'Old'), ('uwdx', 'New')):
    w = L['waveform'][p]
    for k, K, d in (('dog_mae', 'Mae', 2), ('dog_mae_sd', 'MaeSd', 2), ('dog_r', 'R', 3), ('dog_r_sd', 'RSd', 3), ('base_sys', 'BSys', 3),
                    ('base_dp', 'BDp', 3), ('rec_sys', 'RSys', 3), ('rec_dp', 'RDp', 3)): M(f'rd{n}{K}', f(w[k], d))
    for k, K in (('base_sys_ci', 'BSys'), ('base_dp_ci', 'BDp')): M(f'rd{n}{K}Lo', f(w[k][0], 2)); M(f'rd{n}{K}Hi', f(w[k][1], 2))
# waveform networks under both definitions of the change
R = ['\\begin{tabular}{lcccc}', '\\toprule', ' & \\multicolumn{2}{c}{$r$} & \\multicolumn{2}{c}{MAE minus no-change}\\\\',
     'Network, definition & Sys.\\ LVP & dP/dt$_{max}$ & Sys.\\ LVP (mmHg) & dP/dt$_{max}$ (pp)\\\\', '\\midrule']
for p, n in (('uwdr', 'Anchor-unit training'), ('uwda', 'Amplitude pathway'), ('uwdn', 'Batch normalisation')):
    d = json.load(open(f'{B}/rel_{p}.json'))
    for s, l in (('pp', 'estimated anchor'), ('p', 'measured anchor')):
        a, b = d[f'delta_dsys_{s}'], d[f'delta_ddp_{s}']
        R.append(f'{n}, {l} & {f(a["r"], 2)} & {f(b["r"], 2)} & {f(a["dmae"], 1)} ({ci(a["dmae_ci"], 1)}) & {f(b["dmae"], 1)} ({ci(b["dmae_ci"], 1)})\\\\')
out('table_r1d_defs', R + ['\\bottomrule', '\\end{tabular}'])
R = ['\\begin{tabular}{lcc}', '\\toprule', ' & Original fold models & Re-trained without MV19, MV20\\\\', '\\midrule',
     'Per-dog MAE (mmHg) & \\rdOldMae{} $\\pm$ \\rdOldMaeSd{} & \\rdNewMae{} $\\pm$ \\rdNewMaeSd{}\\\\',
     'Per-dog $r$ & \\rdOldR{} $\\pm$ \\rdOldRSd{} & \\rdNewR{} $\\pm$ \\rdNewRSd{}\\\\',
     'Re-calibrated per recording, beats after 2 s: CCC sys.\\ / dP/dt$_{max}$ & \\rdOldRSys{} / \\rdOldRDp{} & \\rdNewRSys{} / \\rdNewRDp{}\\\\',
     'Calibrated once per dog: CCC sys.\\ / dP/dt$_{max}$ & \\rdOldBSys{} / \\rdOldBDp{} & \\rdNewBSys{} / \\rdNewBDp{}\\\\', '\\bottomrule', '\\end{tabular}']
out('table_r1d_wave', R)
R = ['\\resizebox{\\textwidth}{!}{\\begin{tabular}{llcccccc}', '\\toprule', ' & & \\multicolumn{3}{c}{Systolic LVP (mmHg)} & \\multicolumn{3}{c}{dP/dt$_{max}$ (pp)}\\\\',
     '\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}', 'Recordings & Estimator & MAE minus no-change (CI) & equal-dog & $r$ (CI) / slope & MAE minus no-change (CI) & equal-dog & $r$ (CI) / slope\\\\', '\\midrule']
for s, l in (('intervention', 'Interventions'), ('intervention_nodob', 'without dobutamine'), ('repeat_baseline', 'Repeat baselines')):
    for e, n in (('ridge19', 'Ridge, 19 features'), ('cycle', 'Ridge, cycle length'), ('network', 'Network, measured anchor'), ('network_native', 'Network, estimated anchor')):
        c = []
        for q in ('sys', 'dp'):
            v = L[f'{e}_{s}_{q}']
            c += [f'{f(v["dmae"], 1)} ({ci(v["dmae_ci"], 1)})', f(v['dmae_eqdog'], 1), f'{f(v["r"], 2)} ({ci(v["r_ci"], 2)}) / {f(v["slope"], 2)}']
        R.append(f'{l} & {n} & ' + ' & '.join(c) + '\\\\')
    R.append('\\midrule')
R[-1] = '\\bottomrule'
out('table_r1d_locked', R + ['\\end{tabular}}'])
open(f'{O}/numbers_r1d.tex', 'w', encoding='utf-8', newline='\n').write('\n'.join(mac) + '\n'); print('numbers_r1d', len(mac))
