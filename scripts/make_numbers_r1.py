"""Turn analysis_r1/r1_summary.json into LaTeX macros (numbers_r1.tex) and the curated
real-time table (table_rt.tex).  Usage: python make_numbers_r1.py <analysis_r1_dir> <out_dir>
Every number quoted in the revised text is produced here from the JSON, never typed by hand.
"""
import json, os, sys

SRC, OUT = sys.argv[1], sys.argv[2]
S = json.load(open(f'{SRC}/r1_summary.json'))
T = S['tiers']
mac = []


def M(name, val):
    assert name.isalpha(), name
    mac.append('\\newcommand{\\%s}{%s}' % (name, val))


def f(x, d):
    s = ('%.' + str(d) + 'f') % x
    return s[1:] if s.startswith('-') and float(s) == 0 else s      # no "-0.00"


def tier(pref, t, mae=True):
    if mae and 'mae' in t:
        M(pref + 'Mae', f(t['mae'], 2))
    if 'r' in t:
        M(pref + 'R', f(t['r'], 3))
    for k, kk, d in [('sys', 'Sys', 1), ('dpmax', 'Dp', 0), ('dia', 'Dia', 1), ('dpmin', 'Dpmin', 0)]:
        a = t[k]
        M(pref + kk + 'Ccc', f(a['ccc'], 3))
        if 'ccc_ci' in a:
            M(pref + kk + 'CccLo', f(a['ccc_ci'][0], 2)); M(pref + kk + 'CccHi', f(a['ccc_ci'][1], 2))
        M(pref + kk + 'IdxMae', f(a['mae'], d)); M(pref + kk + 'Bias', f(a['bias'], d))
        M(pref + kk + 'LoaLo', f(a['loa_lo'], d)); M(pref + kk + 'LoaHi', f(a['loa_hi'], d))
    M(pref + 'Beats', t['n_beats'])


tier('rvUnc', T['na_none']); tier('rvUncAll', T['all_none'])
tier('rvBase', T['na_base_meansd_full']); tier('rvBaseTwoS', T['na_base_meansd_2s'])
tier('rvBasePk', T['na_base_sysdia_full'])
tier('rvNullBase', T['null_base_na'])
tier('rvRec', T['all_rec_meansd']); tier('rvRecPost', T['all_rec_meansd_post'])
tier('rvRecNa', T['na_rec_meansd'])
tier('rvNullRec', T['null_rec_all'])
tier('rvPkOne', T['all_rec_sys1']); tier('rvPkTwo', T['all_rec_sysdia']); tier('rvOff', T['all_rec_offset'])
tier('rvPersNo', T['pers_none']); tier('rvPersRec', T['pers_rec_meansd'])
tier('rvPopOnPers', T['pop_on_pers_none'])
M('rvNNonAnch', S['n_nonanchor_recs']); M('rvNPersRecs', S['n_pers_recs'])
M('rvAnchDurMed', f(S['anchor_dur_s'][0], 0)); M('rvAnchDurMin', f(S['anchor_dur_s'][1], 0)); M('rvAnchDurMax', f(S['anchor_dur_s'][2], 0))
M('rvRecDurMed', f(S['rec_dur_s']['median'], 0)); M('rvRecDurMin', f(S['rec_dur_s']['min'], 0)); M('rvRecDurMax', f(S['rec_dur_s']['max'], 0))


def delta(pref, d):
    for k, kk, dd in [('dsys', 'Sys', 1), ('ddp_pct', 'Dp', 0)]:
        a = d[k]
        M(pref + kk + 'R', f(a['r'], 2)); M(pref + kk + 'RLo', f(a['r_ci'][0], 2)); M(pref + kk + 'RHi', f(a['r_ci'][1], 2))
        M(pref + kk + 'Ccc', f(a['ccc'], 2)); M(pref + kk + 'Slope', f(a['slope'], 2))
        M(pref + kk + 'Mae', f(a['mae'], 1)); M(pref + kk + 'Null', f(a['meas_absmean'], 1))
        M(pref + kk + 'MaeLo', f(a['mae_ci'][0], 1)); M(pref + kk + 'MaeHi', f(a['mae_ci'][1], 1))
        M(pref + kk + 'Dmae', f(a['dmae'], 1)); M(pref + kk + 'DmaeLo', f(a['dmae_ci'][0], 1)); M(pref + kk + 'DmaeHi', f(a['dmae_ci'][1], 1))
        M(pref + kk + 'SlopeLo', f(a['slope_ci'][0], 2)); M(pref + kk + 'SlopeHi', f(a['slope_ci'][1], 2))
        M(pref + kk + 'Conc', f(100 * a['concordance'], 0))
        M(pref + kk + 'ConcLo', f(100 * a['concordance_ci'][0], 0)); M(pref + kk + 'ConcHi', f(100 * a['concordance_ci'][1], 0))
        M(pref + kk + 'NOut', a['n_outside_zone'])
    M(pref + 'N', d['n_recs'])


delta('rvD', S['delta']['pop_base']); delta('rvDPers', S['delta']['pers']); delta('rvDPopSub', S['delta']['pop_matched'])
NAME = dict(baseline='Baseline', rvp='Rvp', crt='Crt', lbbb='Lbbb', lbbbloading='Load', lbbbdob='LbbbDob',
            dobutamine='Dob', ischemia='Isc', lbbbisc='LbbbIsc', all='All')
for iv, e in S['delta_by_state'].items():
    p = 'rvDs' + NAME[iv]
    M(p + 'N', e['n']); M(p + 'Dogs', e['dogs'])
    M(p + 'SysT', f(e['dsys_t'][0], 1)); M(p + 'SysP', f(e['dsys_p'][0], 1))
    M(p + 'DpT', f(e['ddp_t'][0], 0)); M(p + 'DpP', f(e['ddp_p'][0], 0))
    if 'ddp_pers' in e:
        M(p + 'DpPers', f(e['ddp_pers'][0], 0)); M(p + 'SysPers', f(e['dsys_pers'][0], 1))
        M(p + 'DpTPers', f(e['ddp_t_pers'][0], 0)); M(p + 'SysTPers', f(e['dsys_t_pers'][0], 1)); M(p + 'PersN', e['pers_n'])
for src, pp in [('state_reccal', 'rvSr'), ('state_basecal', 'rvSb')]:
    for iv, e in S[src].items():
        p = pp + NAME[iv]
        M(p + 'SysMae', f(e['sys']['mae'], 1)); M(p + 'SysCcc', f(e['sys']['ccc'], 3)); M(p + 'DpCcc', f(e['dpmax']['ccc'], 3))
        M(p + 'Beats', e['beats']); M(p + 'Dogs', e['dogs'])
sr = S['state_reccal']; well = ['baseline', 'rvp', 'crt', 'lbbb']
M('rvSrWellSysCccMin', f(min(sr[k]['sys']['ccc'] for k in well), 2)); M('rvSrWellSysCccMax', f(max(sr[k]['sys']['ccc'] for k in well), 2))
M('rvSrWellSysMaeMin', f(min(sr[k]['sys']['mae'] for k in well), 1)); M('rvSrWellSysMaeMax', f(max(sr[k]['sys']['mae'] for k in well), 1))
M('rvSrWellDpCccMin', f(min(sr[k]['dpmax']['ccc'] for k in well), 2)); M('rvSrWellDpCccMax', f(max(sr[k]['dpmax']['ccc'] for k in well), 2))
M('rvSrWellBeatsPct', f(100 * sum(sr[k]['beats'] for k in well) / sum(v['beats'] for v in sr.values()), 0))

for w_, ww in [('rec', 'Rec'), ('base', 'Base')]:
    for k, kk, d in [('sys', 'Sys', 2), ('dpmax', 'Dp', 1)]:
        v = S['paired'][w_][k]; p = 'rvPair' + ww + kk
        M(p + 'Dccc', f(v['dccc'], 3)); M(p + 'DcccLo', f(v['dccc_ci'][0], 3)); M(p + 'DcccHi', f(v['dccc_ci'][1], 3))
        M(p + 'Dmae', f(v['dmae'], d)); M(p + 'DmaeLo', f(v['dmae_ci'][0], d)); M(p + 'DmaeHi', f(v['dmae_ci'][1], d))
        M(p + 'N', v['n'])
M('rvNPrefixRecs', S['n_prefix_recs']); M('rvStreamHopMs', f(1000 * S['stream_hop'] / 500.0, 0))
M('rvStreamMaxLookMs', f(1000 * (S['stream_hop'] - 1) / 500.0, 0))
M('rvWithinVarSys', f(S['within_recording_variance_pct']['sys'], 1)); M('rvWithinVarDp', f(S['within_recording_variance_pct']['dpmax'], 1))
M('rvTrainWinMin', S['train_windows']['min']); M('rvTrainWinMax', S['train_windows']['max'])
M('rvNFid', S['n_fiducials']); M('rvUpN', S['upstroke_onset_to_fiducial_ms']['n'])
nb = S['n_baseline_recs']
M('rvNBaseRecs', nb['total']); M('rvNBaseOne', nb['dogs_with_1']); M('rvNBaseTwo', nb['dogs_with_2']); M('rvNBaseThree', nb['dogs_with_3'])
sn = S['sens_nodup']
M('rvNdN', sn['n_recs']); M('rvNdRecSysCcc', f(sn['rec']['sys']['ccc'], 3)); M('rvNdRecDpCcc', f(sn['rec']['dpmax']['ccc'], 3))
M('rvNdBaseSysCcc', f(sn['base']['sys']['ccc'], 3)); M('rvNdBaseDpCcc', f(sn['base']['dpmax']['ccc'], 3))
M('rvNdUncMae', f(sn['unc']['mae'], 2)); M('rvNdRecMae', f(sn['rec']['mae'], 2))
M('rvNdDSysR', f(sn['delta']['dsys']['r'], 2)); M('rvNdDDpR', f(sn['delta']['ddp_pct']['r'], 2))
M('rvNdRecPostSysCcc', f(sn['rec_post']['sys']['ccc'], 3)); M('rvNdRecPostDpCcc', f(sn['rec_post']['dpmax']['ccc'], 3))
M('rvNullBaseTzSysCcc', f(S['null_base_t0']['sys']['ccc'], 3)); M('rvNullBaseTzDpCcc', f(S['null_base_t0']['dpmax']['ccc'], 3))
M('rvNdNullRecSysCcc', f(sn['null_rec']['sys']['ccc'], 3)); M('rvNdNullRecDpCcc', f(sn['null_rec']['dpmax']['ccc'], 3))
M('rvNdNullBaseSysCcc', f(sn['null_base']['sys']['ccc'], 3)); M('rvNdNullBaseDpCcc', f(sn['null_base']['dpmax']['ccc'], 3))
for dg, dd in [('MV19', 'A'), ('MV20', 'B')]:
    q = S['dupfix'][dg]
    M('rvDup' + dd + 'Orig', f(q['mae_orig'], 2)); M('rvDup' + dd + 'Refit', f(q['mae_refit'], 2))
    M('rvDup' + dd + 'CalOrig', f(q['mae_cal_orig'], 2)); M('rvDup' + dd + 'CalRefit', f(q['mae_cal_refit'], 2))
    M('rvDup' + dd + 'ROrig', f(q['r_orig'], 3)); M('rvDup' + dd + 'RRefit', f(q['r_refit'], 3))
M('rvDupMeanShift', f(sum(S['dupfix'][d]['mae_refit'] - S['dupfix'][d]['mae_orig'] for d in ('MV19', 'MV20')) / 19.0, 2))
c = S['dpmax_compression_reccal']
M('rvCompSlope', f(c['slope'], 2)); M('rvCompSlopeLo', f(c['slope_ci'][0], 2)); M('rvCompSlopeHi', f(c['slope_ci'][1], 2))
M('rvCompQfourEdge', f(c['quartile_edges'][2], 0)); M('rvCompQfourBias', f(c['q4']['bias'], 0)); M('rvCompQfourBiasPct', f(abs(c['q4']['bias_pct']), 0))
M('rvCompQoneBiasPct', f(c['q1']['bias_pct'], 0)); M('rvCompQoneEdge', f(c['quartile_edges'][0], 0)); M('rvCompSysSlope', f(c['sys_slope'], 2))
M('rvCompMeasMax', f(c['meas_max'], 0))
v = S['variability']
for k, kk, d in [('sys', 'Sys', 1), ('dpmax', 'Dp', 0)]:
    M('rvWithinSd' + kk, f(v[k]['within_sd_median'], d)); M('rvBetweenSd' + kk, f(v[k]['between_rec_sd'], d))
    M('rvWithinCv' + kk, f(v[k]['within_cv_median_pct'], 1))
    M('rvBeatR' + kk, f(v[k]['beat_r_median'], 2)); M('rvBeatRLo' + kk, f(v[k]['beat_r_iqr'][0], 2)); M('rvBeatRHi' + kk, f(v[k]['beat_r_iqr'][1], 2))
    M('rvBeatRN' + kk, v[k]['n_rec'])
u = S['upstroke_onset_to_fiducial_ms']
M('rvUpMed', f(u['median'], 0)); M('rvUpQlo', f(u['q25'], 0)); M('rvUpQhi', f(u['q75'], 0))
if 'ischaemia' in S:
    i = S['ischaemia']
    M('rvIscAllN', i['all']['n_rec']); M('rvIscAllPos', i['all']['n_pos'])
    M('rvIscMkAuroc', f(i['mk_only']['auroc'], 2)); M('rvIscMkLo', f(i['mk_only']['ci_rec_boot'][0], 2)); M('rvIscMkHi', f(i['mk_only']['ci_rec_boot'][1], 2))
    M('rvIscMkN', i['mk_only']['n_rec']); M('rvIscMkPos', i['mk_only']['n_pos']); M('rvIscMkNeg', i['mk_only']['n_rec'] - i['mk_only']['n_pos'])
    M('rvIscSeriesOnly', f(i['auroc_series_membership_only'], 2)); M('rvIscPosDogs', i['all']['n_pos_dogs'])
    pd_ = [x for x in i['mk_only']['per_dog'].values() if x is not None]
    M('rvIscMkDogMin', f(min(pd_), 2)); M('rvIscMkDogMax', f(max(pd_), 2))
    M('rvIscSeriesAuc', f(i['series_auc_among_negatives'], 2))
    M('rvIscPnegMk', f(i['mean_p_neg_MK'], 2)); M('rvIscPnegMv', f(i['mean_p_neg_MV'], 2)); M('rvIscPpos', f(i['mean_p_pos'], 2))
if 'amplitude_only' in S:
    a = S['amplitude_only']
    M('rvAmpDpR', f(a['ddp_pct']['r_logamp'], 2)); M('rvAmpDpRLo', f(a['ddp_pct']['r_logamp_ci'][0], 2)); M('rvAmpDpRHi', f(a['ddp_pct']['r_logamp_ci'][1], 2))
    M('rvAmpSysR', f(a['dsys']['r_logamp'], 2)); M('rvAmpDpLodoMae', f(a['ddp_pct']['lodo_mae'], 1))
    M('rvAmpDpLodoR', f(a['ddp_pct']['lodo_r'], 2))
    M('rvAmpDob', f(a['amp_ratio_by_state']['dobutamine'], 1)); M('rvAmpLbbbDob', f(a['amp_ratio_by_state']['lbbbdob'], 1))
    M('rvAmpCrt', f(a['amp_ratio_by_state']['crt'], 2)); M('rvAmpLbbb', f(a['amp_ratio_by_state']['lbbb'], 2))

for k, kk in [('ridge', 'Ridge'), ('lstm', 'Lstm'), ('unett', 'Unett'), ('unet', 'Unet'), ('uwd', 'Uwd'), ('ens', 'Ens')]:
    if k in S.get('main_table', {}):
        m = S['main_table'][k]
        M('rvMt' + kk + 'Mae', f(m['mae'], 2)); M('rvMt' + kk + 'Rmse', f(m['rmse'], 2))
        if m['r'] is not None:
            M('rvMt' + kk + 'R', f(m['r'], 3))
        M('rvMt' + kk + 'DogMae', f(m['dog_mae'], 2)); M('rvMt' + kk + 'DogMaeSd', f(m['dog_mae_sd'], 2))
        M('rvMt' + kk + 'DogR', f(m['dog_r'], 3)); M('rvMt' + kk + 'DogRSd', f(m['dog_r_sd'], 3))

# ---- real-time table (curated rows) and macros
RT = {e['label']: e for e in S.get('rt', [])}
ROWS = [('submitted', 'A', 'Offline pipeline as submitted'),
        ('submitted_detected', 'B', 'A, beats detected in the estimate'),
        ('orig_stream_L0', 'C', 'A, streaming inference'),
        ('uwdc_overlap', 'D', 'Causal input conditioning (expanding), re-trained'),
        ('uwdc_stream_L256', 'E', 'D, streaming inference'),
        ('uwdc_stream_L128', 'F', 'D, streaming inference'),
        ('uwdc_stream_L0', 'G', 'D, streaming inference'),
        ('uwdc_stream_L128_rt', 'H', 'F, causal smoothing, beats detected in the estimate'),
        ('uwdc_stream_L0_rt', 'I', 'G, causal smoothing, beats detected in the estimate'),
        ('uwdb_overlap', 'J', 'Causal input conditioning (baseline-anchored), re-trained'),
        ('uwdb_stream_L128_rt', 'K', 'J, streaming, causal smoothing, beats detected in the estimate')]
missing_rows = [lab for lab, _, _ in ROWS if lab not in RT]
assert not missing_rows or '--allow-incomplete' in sys.argv, missing_rows
L = [r'\footnotesize\setlength{\tabcolsep}{3pt}',
     r'\begin{tabularx}{\textwidth}{l>{\raggedright\arraybackslash}p{5.4cm}YYYYYYY}', r'\toprule',
     r' & & & \multicolumn{3}{c}{\textbf{Re-calibrated per recording}} & \multicolumn{3}{c}{\textbf{Once-per-dog baseline calibration}}\\',
     r'\cmidrule(lr){4-6}\cmidrule(lr){7-9}',
     r' & \textbf{Pipeline} & \textbf{Look-ahead (s)} & \textbf{MAE} & \textbf{Sys.\ CCC} & \textbf{dP/dt$_{max}$ CCC} & \textbf{Sys.\ CCC} & \textbf{dP/dt$_{max}$ CCC} & \textbf{$r$ of $\Delta$dP/dt$_{max}$}\\', r'\midrule']
for lab, letter, desc in ROWS:
    if lab not in RT:
        continue
    e = RT[lab]
    look = e['look'].replace(' s', '').replace('up to ', '$\\leq$')
    L.append('%s & %s & %s & %s & %s & %s & %s & %s & %s\\\\' % (
        letter, desc, look, f(e['rec']['mae'], 2), f(e['rec']['sys']['ccc'], 3), f(e['rec']['dpmax']['ccc'], 3),
        f(e['base']['sys']['ccc'], 3), f(e['base']['dpmax']['ccc'], 3), f(e['delta']['ddp_pct']['r'], 2)))
    p = 'rvRt' + letter
    M(p + 'Unc', f(e['uncal']['mae'], 2)); M(p + 'Mae', f(e['rec']['mae'], 2)); M(p + 'R', f(e['rec']['r'], 3))
    M(p + 'SysCcc', f(e['rec']['sys']['ccc'], 3)); M(p + 'DpCcc', f(e['rec']['dpmax']['ccc'], 3))
    M(p + 'BaseSysCcc', f(e['base']['sys']['ccc'], 3)); M(p + 'BaseDpCcc', f(e['base']['dpmax']['ccc'], 3)); M(p + 'Beats', e['rec']['n_beats']); M(p + 'DeltaN', e['delta']['n_recs'])
    for k, kk in [('dsys', 'DSys'), ('ddp_pct', 'DDp')]:
        d = e['delta'][k]
        M(p + kk + 'R', f(d['r'], 2)); M(p + kk + 'RLo', f(d['r_ci'][0], 2)); M(p + kk + 'RHi', f(d['r_ci'][1], 2))
        M(p + kk + 'Conc', f(100 * d['concordance'], 0)); M(p + kk + 'ConcLo', f(100 * d['concordance_ci'][0], 0)); M(p + kk + 'ConcHi', f(100 * d['concordance_ci'][1], 0))
        M(p + kk + 'Slope', f(d['slope'], 2)); M(p + kk + 'Mae', f(d['mae'], 1)); M(p + kk + 'Null', f(d['meas_absmean'], 1))
        M(p + kk + 'Dmae', f(d['dmae'], 1)); M(p + kk + 'DmaeLo', f(d['dmae_ci'][0], 1)); M(p + kk + 'DmaeHi', f(d['dmae_ci'][1], 1))
        M(p + kk + 'Ccc', f(d['ccc'], 2))
    if 'detect' in e['rec']:
        d = e['rec']['detect']
        M(p + 'Sens', f(100 * d['sens'], 1)); M(p + 'Ppv', f(100 * d['ppv'], 1)); M(p + 'Lag', f(d['lag_med_ms'], 0))
        M(p + 'HrMae', f(d['hr_mae'], 1)); M(p + 'HrCcc', f(d['hr_ccc'], 3)); M(p + 'NScored', d['n_scored']); M(p + 'NRef', d['n_ref'])
        M(p + 'LagPninetyfive', f(d['lag_abs_p95_ms'], 0)); M(p + 'NDet', d['n_det'])
        M(p + 'SysRefSame', f(d['ccc_sys_refseg_same'], 3)); M(p + 'DpRefSame', f(d['ccc_dpmax_refseg_same'], 3))
        M(p + 'LostPct', f(100 * (1 - d['n_scored'] / RT['submitted']['rec']['n_beats']), 0))
rr = [RT[lab] for lab, _, _ in ROWS if lab in RT]
M('rvRtBaseSysMin', f(min(e['base']['sys']['ccc'] for e in rr), 3)); M('rvRtBaseSysMax', f(max(e['base']['sys']['ccc'] for e in rr), 3))
M('rvRtBaseDpMin', f(min(e['base']['dpmax']['ccc'] for e in rr), 3)); M('rvRtBaseDpMax', f(max(e['base']['dpmax']['ccc'] for e in rr), 3))
M('rvRtDDpRMin', f(min(e['delta']['ddp_pct']['r'] for e in rr), 2)); M('rvRtDDpRMax', f(max(e['delta']['ddp_pct']['r'] for e in rr), 2))
M('rvRtDSysRMin', f(min(e['delta']['dsys']['r'] for e in rr), 2)); M('rvRtDSysRMax', f(max(e['delta']['dsys']['r'] for e in rr), 2))
L += [r'\bottomrule', r'\end{tabularx}']
open(f'{OUT}/tables/table_rt.tex', 'w', newline='\n').write('\n'.join(L) + '\n')
for k in ('seeds_uwdc', 'seeds_uwdb'):
    if k in S:
        M('rvSeeds' + k[-1].upper(), S[k])
open(f'{OUT}/numbers_r1.tex', 'w', newline='\n').write('\n'.join(mac) + '\n')
c_ = S['complete']
if c_['missing_rt_rows'] or c_['seeds_uwdc'] < 5 or c_['seeds_uwdb'] < 5:
    print('WARNING: INCOMPLETE ANALYSIS', c_)
    if '--allow-incomplete' not in sys.argv:
        sys.exit(3)
print('macros:', len(mac), 'rt rows:', len(L) - 8)
