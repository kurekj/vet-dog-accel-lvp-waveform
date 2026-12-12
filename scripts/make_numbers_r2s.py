"""Macros of the width-1.5 sensitivity analysis (prefix rs...), from the same analysis script run with
the width-1.5 ensemble as estimator.  Usage: make_numbers_r2s.py <sens analysis_r1 dir> <manuscript dir>"""
import json, sys
SRC, OUT = sys.argv[1], sys.argv[2]
S = json.load(open(f'{SRC}/r1_summary.json')); T = S['tiers']; mac = []
def M(n, v):
    assert n.isalpha(), n
    mac.append('\\newcommand{\\%s}{%s}' % (n, v))
def f(x, d):
    s = f'{x:.{d}f}'
    return s[1:] if s.startswith('-') and float(s) == 0 else s
assert S['n_dogs'] == 17 and T['all_rec_meansd']['n_beats'] == S['n_eval_beats_all'] and T['na_base_meansd_full']['n_beats'] == S['n_eval_beats_nonanchor']
for k, n in (('all_none', 'Unc'), ('all_rec_meansd', 'Rec'), ('na_base_meansd_full', 'Base'), ('null_base_na', 'NullBase'), ('null_rec_all', 'NullRec')):
    t = T[k]
    if 'mae' in t: M(f'rs{n}Mae', f(t['mae'], 2)); M(f'rs{n}R', f(t['r'], 3))
    for q, Q in (('sys', 'Sys'), ('dpmax', 'Dp')):
        M(f'rs{n}{Q}Ccc', f(t[q]['ccc'], 3))
        if 'ccc_ci' in t[q]: M(f'rs{n}{Q}CccLo', f(t[q]['ccc_ci'][0], 2)); M(f'rs{n}{Q}CccHi', f(t[q]['ccc_ci'][1], 2))
M('rsNEvalBeats', S['n_eval_beats_all']); M('rsNEvalBeatsNa', S['n_eval_beats_nonanchor'])
d = S['delta']['pop_base']; M('rsDN', d['n_recs'])
for k, K in (('dsys', 'DSys'), ('ddp_pct', 'DDp')):
    a = d[k]; M(f'rs{K}R', f(a['r'], 2)); M(f'rs{K}RLo', f(a['r_ci'][0], 2)); M(f'rs{K}RHi', f(a['r_ci'][1], 2))
    M(f'rs{K}Mae', f(a['mae'], 1)); M(f'rs{K}Null', f(a['meas_absmean'], 1)); M(f'rs{K}Dmae', f(a['dmae'], 1)); M(f'rs{K}DmaeLo', f(a['dmae_ci'][0], 1)); M(f'rs{K}DmaeHi', f(a['dmae_ci'][1], 1))
m = S['main_table']['ens']; M('rsEnsDogMae', f(m['mae_dog_mean'], 2)) if 'mae_dog_mean' in m else None
RT = {e['label']: e for e in S['rt']}
for lab, L in (('uwdc_stream_L128', 'F'), ('uwdc_stream_L0', 'G'), ('uwdc_stream_L128_rt', 'H'), ('uwdc_stream_L0_rt', 'I')):
    e = RT[lab]; M(f'rsRt{L}Mae', f(e['rec']['mae'], 2)); M(f'rsRt{L}SysCcc', f(e['rec']['sys']['ccc'], 3)); M(f'rsRt{L}DpCcc', f(e['rec']['dpmax']['ccc'], 3))
    M(f'rsRt{L}BeatsPct', f(100 * e['rec']['n_beats'] / S['n_eval_beats_all'], 0))
# validation ranking of the design sweep on the 17-dog data (the selection record)
W = json.load(open(f'{SRC}/../winner.json')) if len(sys.argv) < 4 else json.load(open(sys.argv[3]))
assert min(W['stats'], key=W['stats'].get) == 'ue120' and W['stats']['unet'] - W['stats']['ue120'] > 0.3
M('rsValSel', f(W['stats']['ue120'], 2)); M('rsValWide', f(W['stats']['uwd'], 2)); M('rsValDefault', f(W['stats']['unet'], 2)); M('rsValNConf', len(W['stats']))
M('rsValSecond', f(sorted(W['stats'].values())[1], 2))
open(f'{OUT}/numbers_r2s.tex', 'w', encoding='utf-8', newline='\n').write('\n'.join(mac) + '\n'); print('numbers_r2s', len(mac))
