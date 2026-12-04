"""Turn analysis_r1b/*.json (exploratory baseline-referenced analyses) into LaTeX macros
(numbers_r1b.tex) and the two summary tables (tables/table_r1b.tex, tables/table_r1b_excl.tex).
Usage: python make_numbers_r1b.py <analysis_r1b_dir> <analysis_r1_dir> <out_dir>
Every number of the exploratory section is produced here from the JSON files, never typed by hand.
"""
import json, os, sys

SRC, SRC1, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
mac = []


def M(name, val):
    assert name.isalpha(), name
    mac.append('\\newcommand{\\%s}{%s}' % (name, val))


def f(x, d):
    s = ('%.' + str(d) + 'f') % x
    return s[1:] if s.startswith('-') and float(s) == 0 else s


def load(sfx):
    """one dict per approach with a common set of fields"""
    H = json.load(open(f'{SRC}/hybrid_uwd{sfx}.json'))
    F = json.load(open(f'{SRC}/delta_feat_summary{sfx}.json'))
    R = {}

    def from_h(h, est='_p'):
        d = dict(sysCcc=h['beat_sys']['ccc'], sysCi=h['beat_sys']['ccc_ci'], dpCcc=h['beat_dpmax']['ccc'], dpCi=h['beat_dpmax']['ccc_ci'],
                 sysBeatMae=h['beat_sys']['mae'], sysBeatDmae=h['beat_sys']['dmae'], sysBeatDmaeCi=h['beat_sys']['dmae_ci'],
                 dpBeatMae=h['beat_dpmax']['mae'], dpBeatDmae=h['beat_dpmax']['dmae'], dpBeatDmaeCi=h['beat_dpmax']['dmae_ci'],
                 sysDccCi=h['beat_sys']['dccc_ci'], dpDccCi=h['beat_dpmax']['dccc_ci'], wave=h.get('wave_mae'))
        for k, kk in (('dsys', 'dSys'), ('ddp', 'dDp')):
            a = h.get(f'delta_{k}') or h.get(f'delta_{k}_pp')
            d.update({kk + 'R': a['r'], kk + 'RCi': a['r_ci'], kk + 'Slope': a['slope'], kk + 'Conc': 100 * a['concordance'],
                      kk + 'Mae': a['mae'], kk + 'Null': a['mae_null'], kk + 'Dmae': a['dmae'], kk + 'DmaeCi': a['dmae_ci']})
        b = h['by_state'].get('dobutamine')
        if b:
            d.update(dobDpT=b['ddp_t'], dobDp=b.get('ddp_p', b.get('ddp_pp')), dobSysT=b['dsys_t'], dobSys=b.get('dsys_p', b.get('dsys_pp')),
                     dobN=b['n'], dobDogs=b['dogs'])
        return d

    for k, n in (('frozen', 'Froz'), ('ridge', 'HybR'), ('gbr', 'HybG'), ('oracle', 'Orac')):
        R[n] = from_h(H[k])
    for p, n in (('uwdr', 'NetR'), ('uwda', 'NetA'), ('uwdn', 'NetN')):
        R[n] = from_h(json.load(open(f'{SRC}/rel_{p}{sfx}.json')))
    for k, n in (('amp', 'FeatA'), ('ridge', 'FeatR'), ('gbr', 'FeatG')):
        s = F[k]; b = s['beat']
        d = dict(sysCcc=b['sys_ccc'], sysCi=b['sys_ccc_ci'], dpCcc=b['dp_ccc'], dpCi=b['dp_ccc_ci'],
                 sysBeatMae=b['sys_mae'], sysBeatDmae=b['sys_mae'] - b['sys_mae_null'], sysBeatDmaeCi=b['sys_dmae_ci'],
                 dpBeatMae=b['dp_mae'], dpBeatDmae=b['dp_mae'] - b['dp_mae_null'], dpBeatDmaeCi=b['dp_dmae_ci'],
                 sysDccCi=b['sys_dccc_ci'], dpDccCi=b['dp_dccc_ci'], wave=None)
        for kk0, kk in (('dsys', 'dSys'), ('ddp_pct', 'dDp')):
            a = s[kk0]
            d.update({kk + 'R': a['r'], kk + 'RCi': a['r_ci'], kk + 'Slope': a['slope'], kk + 'Conc': 100 * a['concordance'],
                      kk + 'Mae': a['mae'], kk + 'Null': a['mae_null'], kk + 'Dmae': a['dmae'], kk + 'DmaeCi': a['dmae_ci']})
        bs = s['by_state'].get('dobutamine')
        if bs:
            d.update(dobDpT=bs['dp_meas'], dobDp=bs['dp_est'], dobSysT=bs['sys_meas'], dobSys=bs['sys_est'], dobN=bs['n'])
        R[n] = d
    h = H['ridge']
    R['Null'] = dict(sysCcc=h['beat_sys']['ccc_null'], dpCcc=h['beat_dpmax']['ccc_null'], sysBeatMae=h['beat_sys']['mae_null'],
                     dpBeatMae=h['beat_dpmax']['mae_null'], dSysNull=h['delta_dsys']['mae_null'], dDpNull=h['delta_ddp']['mae_null'])
    meta = dict(n_recs=F['n_recs'], n_dogs=F['n_dogs'], n_feat=len(F['features']), hr_med=F['hr_abs_err_median'], hr5=F['hr_within5_pct'])
    return R, meta


DEC = dict(sysCcc=2, dpCcc=2, sysBeatMae=1, sysBeatDmae=1, dpBeatMae=0, dpBeatDmae=0, wave=2, dSysR=2, dDpR=2, dSysSlope=2, dDpSlope=2,
           dSysConc=0, dDpConc=0, dSysMae=1, dDpMae=1, dSysNull=1, dDpNull=1, dSysDmae=1, dDpDmae=1, dobDpT=0, dobDp=0, dobSysT=1, dobSys=1)
CI = dict(sysCi=2, dpCi=2, sysBeatDmaeCi=1, dpBeatDmaeCi=0, sysDccCi=2, dpDccCi=2, dSysRCi=2, dDpRCi=2, dSysDmaeCi=1, dDpDmaeCi=1)


def cap(s):
    return s[0].upper() + s[1:]


def emit(R, meta, tag):
    for n, d in R.items():
        for k, v in d.items():
            if v is None:
                continue
            if k in DEC:
                M(f'rx{tag}{n}{cap(k)}', f(v, DEC[k]))
            elif k in CI:
                M(f'rx{tag}{n}{cap(k)}Lo', f(v[0], CI[k])); M(f'rx{tag}{n}{cap(k)}Hi', f(v[1], CI[k]))
            elif k in ('dobN', 'dobDogs'):
                M(f'rx{tag}{n}{cap(k)}', v)
    M(f'rx{tag}NRecs', meta['n_recs']); M(f'rx{tag}NDogs', meta['n_dogs'])


def ci(v, d):
    return '%s to %s' % (f(v[0], d), f(v[1], d))


ROWS = [('\\multicolumn{7}{l}{\\emph{Networks (estimate of the whole waveform)}}', None),
        ('U-Net, anchor-unit training', 'NetR'),
        ('\\quad + amplitude pathway', 'NetA'),
        ('\\quad with batch normalisation', 'NetN'),
        ('\\multicolumn{7}{l}{\\emph{Shape from the main U-Net, scale relative to baseline}}', None),
        ('Baseline scale frozen', 'Froz'),
        ('Scale from features, ridge', 'HybR'),
        ('Scale from features, boosting', 'HybG'),
        ('\\multicolumn{7}{l}{\\emph{Accelerometer features only (one value per recording)}}', None),
        ('Amplitude ratio alone', 'FeatA'),
        ('All features, ridge', 'FeatR'),
        ('All features, boosting', 'FeatG')]


def table(R, path, w1='4.3cm', wc='1.25cm'):
    C = '>{\\centering\\arraybackslash}p{%s}' % wc
    L = ['\\begin{tabularx}{\\textwidth}{>{\\raggedright\\arraybackslash}p{%s}' % w1 + C * 4 + 'YY}', '\\toprule',
         ' & \\multicolumn{2}{c}{\\textbf{Beat-level CCC}} & \\multicolumn{2}{c}{\\textbf{$r$ of change from baseline}} & '
         '\\multicolumn{2}{c}{\\textbf{MAE of change minus no-change}}\\\\',
         '\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}',
         '\\textbf{Estimator} & \\textbf{Sys.\\ LVP} & \\textbf{dP/dt$_{max}$} & \\textbf{Sys.\\ LVP} & \\textbf{dP/dt$_{max}$} & '
         '\\textbf{Sys.\\ LVP (mmHg)} & \\textbf{dP/dt$_{max}$ (pp)}\\\\', '\\midrule',
         'Assume no change & %s & %s & -- & -- & 0 & 0\\\\' % (f(R['Null']['sysCcc'], 2), f(R['Null']['dpCcc'], 2))]
    for lab, n in ROWS:
        if n is None:
            L += ['\\midrule', lab + '\\\\']
            continue
        d = R[n]
        L.append('%s & %s & %s & %s & %s & %s (%s) & %s (%s)\\\\' % (
            lab, f(d['sysCcc'], 2), f(d['dpCcc'], 2), f(d['dSysR'], 2), f(d['dDpR'], 2),
            f(d['dSysDmae'], 1), ci(d['dSysDmaeCi'], 1), f(d['dDpDmae'], 1), ci(d['dDpDmaeCi'], 1)))
    L += ['\\bottomrule', '\\end{tabularx}']
    open(path, 'w', encoding='utf-8', newline='\n').write('\n'.join(L) + '\n')


R, meta = load('')
emit(R, meta, '')
M('rxNFeat', meta['n_feat']); M('rxHrMed', f(meta['hr_med'], 1)); M('rxHrFive', f(meta['hr5'], 0))
table(R, f'{OUT}/tables/table_r1b.tex')
RX, metax = load('_excl')
emit(RX, metax, 'X')
table(RX, f'{OUT}/tables/table_r1b_excl.tex', w1='3.4cm', wc='1.3cm')

# input-amplitude sensitivity of the trained networks (output SD at input gain 2 and 0.5, % change)
for p, n in (('uwd', 'Main'), ('uwdb', 'Anch'), ('uwdr', 'NetR'), ('uwdn', 'NetN')):
    s = json.load(open(f'{SRC}/amp_sens_{p}.json'))
    M(f'rxSens{n}Two', f(100 * (s['k2.00']['sd_ratio_median'] - 1), 1)); M(f'rxSens{n}Half', f(100 * (s['k0.50']['sd_ratio_median'] - 1), 1))
    M(f'rxSens{n}N', s['n_recs'])
M('rxNVariants', len([1 for _, n in ROWS if n]))
_iv = [(n, k) for _, n in ROWS if n for k in ('dSysDmaeCi', 'dDpDmaeCi')]
_fav = [(n, k) for n, k in _iv if R[n][k][1] < 0]
M('rxNInt', len(_iv)); M('rxNIntFav', len(_fav)); M('rxNIntAgainst', len([1 for n, k in _iv if R[n][k][0] > 0]))
assert _fav == [('Froz', 'dDpDmaeCi')], _fav          # the text says: the only interval excluding zero in favour
M('rxFrozDDpDmaeAbs', f(abs(R['Froz']['dDpDmae']), 1)); M('rxFeatRSysBeatDmaeAbs', f(abs(R['FeatR']['sysBeatDmae']), 1))
assert R['FeatR']['sysBeatDmaeCi'][1] < 0             # the text says: beat-level systolic MAE below the null
assert max(R[n]['dobDp'] for _, n in ROWS if n) == R['FeatG']['dobDp'] and max(R[n]['dobSys'] for _, n in ROWS if n) == R['FeatR']['dobSys']
assert max(R[n]['sysCcc'] for _, n in ROWS if n) == R['FeatR']['sysCcc'] and max(R[n]['dpCcc'] for _, n in ROWS if n) == R['FeatG']['dpCcc']
assert max(R[n]['dSysR'] for _, n in ROWS if n) == R['FeatR']['dSysR'] and max(R[n]['dDpR'] for _, n in ROWS if n) == R['FeatG']['dDpR']
M('rxNRuns', 3 * 95)

# consistency with the main R1 analysis: the no-change null must be the same quantity
S1 = json.load(open(f'{SRC1}/r1_summary.json'))
n1 = S1['tiers']['null_base_na']
assert abs(n1['sys']['ccc'] - R['Null']['sysCcc']) < 0.005 and abs(n1['dpmax']['ccc'] - R['Null']['dpCcc']) < 0.005, \
    (n1['sys']['ccc'], R['Null']['sysCcc'], n1['dpmax']['ccc'], R['Null']['dpCcc'])
open(f'{OUT}/numbers_r1b.tex', 'w', encoding='utf-8', newline='\n').write('\n'.join(mac) + '\n')
print('numbers_r1b.tex: %d macros' % len(mac))
