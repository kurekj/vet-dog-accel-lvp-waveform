"""R2: tables and figures of the main text that are built from the common evaluation set.
  table_state_r2.tex   beat-level agreement by state under both calibrations
  table_pers_r2.tex    fine-tuning on the baseline recordings against the population ensemble
  fig_agreement_r2.pdf scatter and Bland-Altman plots, both calibrations
  fig_perdog_r2.pdf    waveform error and correlation of every held-out dog
Usage: python make_main_extra_r2.py <analysis_r1_dir> <out_dir>
"""
import csv, json, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SRC, OUT = sys.argv[1], sys.argv[2]
S = json.load(open(f'{SRC}/r1_summary.json')); T = S['tiers']
f = lambda x, d: ('%.' + str(d) + 'f') % x
IV = ['baseline', 'rvp', 'crt', 'lbbb', 'lbbbloading', 'lbbbdob', 'dobutamine', 'ischemia', 'lbbbisc']


def write(name, lines):
    open(f'{OUT}/tables/{name}', 'w', encoding='utf-8', newline='\n').write('\n'.join(lines) + '\n')


# ---- agreement by state
R, B = S['state_reccal'], S['state_basecal']
assert sum(R[k]['beats'] for k in IV) == S['n_eval_beats_all'] and sum(B[k]['beats'] for k in IV) == S['n_eval_beats_nonanchor']
L = ['\\begin{tabularx}{\\textwidth}{lYYYYYYYY}', '\\toprule',
     ' & \\multicolumn{4}{c}{\\textbf{Re-calibrated in every recording}} & \\multicolumn{4}{c}{\\textbf{One calibration per dog}}\\\\',
     '\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}',
     '\\textbf{State} & \\textbf{Beats} & \\textbf{Sys.\\ MAE} & \\textbf{Sys.\\ CCC} & \\textbf{dP/dt$_{max}$ CCC} & \\textbf{Beats} & \\textbf{Sys.\\ MAE} & \\textbf{Sys.\\ CCC} & \\textbf{dP/dt$_{max}$ CCC}\\\\',
     '\\midrule']
for k in IV:
    L.append('%s & %d & %s & %s & %s & %d & %s & %s & %s\\\\' % (
        k, R[k]['beats'], f(R[k]['sys']['mae'], 1), f(R[k]['sys']['ccc'], 3), f(R[k]['dpmax']['ccc'], 3),
        B[k]['beats'], f(B[k]['sys']['mae'], 1), f(B[k]['sys']['ccc'], 3), f(B[k]['dpmax']['ccc'], 3)))
a, b = T['all_rec_meansd'], T['na_base_meansd_full']
L += ['\\midrule', 'All states & %d & %s & %s & %s & %d & %s & %s & %s\\\\' % (
    a['n_beats'], f(a['sys']['mae'], 1), f(a['sys']['ccc'], 3), f(a['dpmax']['ccc'], 3),
    b['n_beats'], f(b['sys']['mae'], 1), f(b['sys']['ccc'], 3), f(b['dpmax']['ccc'], 3)), '\\bottomrule', '\\end{tabularx}']
write('table_state_r2.tex', L)

# ---- fine-tuning on the baseline recordings
D = S['delta']
rows = [('Population ensemble, uncalibrated', T['pop_on_pers_none'], None),
        ('Population ensemble, one calibration per dog', T['pop_on_pers_base'], D['pop_matched']),
        ('Fine-tuned ensemble, without further calibration', T['pers_none'], D['pers']),
        ('Fine-tuned ensemble, re-calibrated in every recording', T['pers_rec_meansd'], None)]
assert len({t['n_beats'] for _, t, _ in rows}) == 1 and all(t['n_recs'] == S['n_pers_recs'] for _, t, _ in rows)
assert D['pers']['n_recs'] == D['pop_matched']['n_recs'] == S['n_pers_recs']
ci = lambda x: '%s (%s to %s)' % (f(x['ccc'], 3), f(x['ccc_ci'][0], 2), f(x['ccc_ci'][1], 2))
rc = lambda x: '%s (%s to %s)' % (f(x['r'], 2), f(x['r_ci'][0], 2), f(x['r_ci'][1], 2))
L = ['\\footnotesize\\setlength{\\tabcolsep}{3pt}', '\\begin{tabularx}{\\textwidth}{>{\\raggedright\\arraybackslash}p{4.3cm}YYYYYY}', '\\toprule',
     ' & \\multicolumn{2}{c}{\\textbf{Waveform}} & \\multicolumn{2}{c}{\\textbf{Beat-level CCC (95\\% CI)}} & \\multicolumn{2}{c}{\\textbf{Change from baseline, $r$ (95\\% CI)}}\\\\',
     '\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}',
     '\\textbf{Model and calibration} & \\textbf{MAE (mmHg)} & \\textbf{$r$} & \\textbf{Systolic LVP} & \\textbf{dP/dt$_{max}$} & \\textbf{Systolic LVP} & \\textbf{dP/dt$_{max}$}\\\\', '\\midrule']
for lab, t, d in rows:
    L.append('%s & %s & %s & %s & %s & %s & %s\\\\' % (lab, f(t['mae'], 2), f(t['r'], 3), ci(t['sys']), ci(t['dpmax']),
                                                      rc(d['dsys']) if d else '--', rc(d['ddp_pct']) if d else '--'))
L += ['\\bottomrule', '\\end{tabularx}']
write('table_pers_r2.tex', L)

# ---- figures
plt.rcParams.update({'font.size': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.bbox': 'tight', 'pdf.fonttype': 42})


def ccc(t, p):
    return 2 * np.cov(t, p, bias=True)[0, 1] / (t.var() + p.var() + (t.mean() - p.mean()) ** 2)


def beats(name):
    r = list(csv.DictReader(open(f'{SRC}/{name}')))
    return {k: np.array([float(x[k]) for x in r]) for k in ('sys_t', 'sys_p', 'dpmax_t', 'dpmax_p')}


fig, axs = plt.subplots(2, 4, figsize=(7.4, 3.9))
for i, (name, tier, lab) in enumerate([('beats_reccal.csv', T['all_rec_meansd'], 'Re-calibrated in every recording'),
                                       ('beats_baselinecal.csv', T['na_base_meansd_full'], 'One calibration per dog')]):
    b = beats(name); assert len(b['sys_t']) == tier['n_beats']
    for j, (k, kk, unit) in enumerate([('sys', 'Systolic LVP', 'mmHg'), ('dpmax', 'dP/dt$_{max}$', 'mmHg s$^{-1}$')]):
        t, p = b[k + '_t'], b[k + '_p']; c = ccc(t, p)
        assert abs(c - tier[k]['ccc']) < 1e-6, (name, k, c, tier[k]['ccc'])          # the figure shows the tabulated beats
        ax = axs[i, 2 * j]; ax.plot(t, p, '.', ms=1.2, alpha=0.2, color='#0072B2')
        lim = [min(t.min(), p.min()), max(t.max(), p.max())]; ax.plot(lim, lim, 'k--', lw=0.6)
        ax.set_xlabel(f'Measured ({unit})'); ax.set_ylabel(f'Estimated ({unit})'); ax.set_title('%s\nCCC %.3f, n = %d' % (kk, c, len(t)), fontsize=6.5)
        ax = axs[i, 2 * j + 1]; d = p - t; ax.plot((t + p) / 2, d, '.', ms=1.2, alpha=0.2, color='#555555')
        for v, ls in [(d.mean(), '-'), (d.mean() + 1.96 * d.std(), '--'), (d.mean() - 1.96 * d.std(), '--')]:
            ax.axhline(v, color='#D55E00', ls=ls, lw=0.9, zorder=5)
        ax.set_xlabel(f'Mean ({unit})'); ax.set_ylabel(f'Difference ({unit})'); ax.set_title(f'{kk}\nestimated $-$ measured', fontsize=6.5)
for ax, s in zip(axs.ravel(), 'abcdefgh'):
    ax.text(-0.34, 1.14, s, transform=ax.transAxes, fontweight='bold', fontsize=8)
for i, lab in enumerate(['Re-calibrated in every recording', 'One calibration per dog']):
    fig.text(0.004, 0.75 - 0.49 * i, lab, rotation=90, va='center', fontsize=7, fontweight='bold')
fig.tight_layout(rect=(0.02, 0, 1, 1)); fig.savefig(f'{OUT}/figs/fig_agreement_r2.pdf'); plt.close(fig)

pd_ = S['main_table']['ens']['per_dog']; assert len(pd_) == S['n_dogs']
assert abs(np.mean([v[0] for v in pd_.values()]) - S['main_table']['ens']['dog_mae']) < 1e-9
dogs = sorted(pd_, key=lambda d: pd_[d][0]); x = np.arange(len(dogs))
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.3))
for ax, i, yl, m in [(axs[0], 0, 'Uncalibrated waveform MAE (mmHg)', S['main_table']['ens']['dog_mae']), (axs[1], 1, 'Waveform correlation $r$', S['main_table']['ens']['dog_r'])]:
    ax.bar(x, [pd_[d][i] for d in dogs], 0.7, color='#0072B2'); ax.axhline(m, color='#D55E00', lw=0.8, ls='--')
    ax.set_xticks(x); ax.set_xticklabels(dogs, rotation=60, fontsize=6); ax.set_ylabel(yl); ax.set_xlabel('Held-out dog')
for ax, s in zip(axs, 'ab'):
    ax.text(-0.2, 1.03, s, transform=ax.transAxes, fontweight='bold', fontsize=8)
fig.tight_layout(); fig.savefig(f'{OUT}/figs/fig_perdog_r2.pdf'); plt.close(fig)
mae = [pd_[d][0] for d in dogs]; r = [pd_[d][1] for d in dogs]
mac = ['\\newcommand{\\reDogMaeMin}{%s}' % f(min(mae), 1), '\\newcommand{\\reDogMaeMax}{%s}' % f(max(mae), 1),
       '\\newcommand{\\reDogRMin}{%s}' % f(min(r), 2), '\\newcommand{\\reDogRMax}{%s}' % f(max(r), 2),
       '\\newcommand{\\reDogRNHigh}{%d}' % sum(v >= 0.8 for v in r),
       '\\newcommand{\\reDogMaeSd}{%s}' % f(S['main_table']['ens']['dog_mae_sd'], 1), '\\newcommand{\\reDogMaeMean}{%s}' % f(S['main_table']['ens']['dog_mae'], 1),
       '\\newcommand{\\rePopBaseOnPersMae}{%s}' % f(T['pop_on_pers_base']['mae'], 2),
       '\\newcommand{\\rePersRecMae}{%s}' % f(T['pers_rec_meansd']['mae'], 2),
       '\\newcommand{\\reStateDobBaseMae}{%s}' % f(B['dobutamine']['sys']['mae'], 1),
       '\\newcommand{\\reStateDobRecDpCcc}{%s}' % f(R['dobutamine']['dpmax']['ccc'], 3),
       '\\newcommand{\\reStateDobRecDpBias}{%s}' % f(R['dobutamine']['dpmax']['bias'], 0),
       '\\newcommand{\\reStateBaseNNeg}{%d}' % sum(B[k]['dpmax']['ccc'] < 0 for k in IV),
       '\\newcommand{\\reStateBaseSysMax}{%s}' % f(max(B[k]['sys']['ccc'] for k in IV), 3),
       '\\newcommand{\\reNStates}{%d}' % len(IV),
       '\\newcommand{\\reStateBaseSysMaxName}{%s}' % max(IV, key=lambda k: B[k]['sys']['ccc']),
       '\\newcommand{\\reStateBaseRepN}{%d}' % B['baseline']['beats'], '\\newcommand{\\reStateBaseRepDogs}{%d}' % B['baseline']['dogs']]
assert set(S['pers_runs_per_dog'].values()) == {5}, S['pers_runs_per_dog']          # every dog: five fine-tuning runs
_S = json.load(open(f'{SRC}/r1_summary.json')); _n = set(_S['saliency']['n']); assert len(_n) == 1, _n
mac.append('\\newcommand{\\reSalN}{%d}' % _n.pop())
mac.append('\\newcommand{\\reProbeN}{%d}' % json.load(open(f'{SRC}/../analysis/cls_delta.json'))['delta']['n'])
mac.append('\\newcommand{\\reClsN}{%d}' % json.load(open(f'{SRC}/../analysis/cls_summary.json'))['n'])
open(f'{OUT}/numbers_r2e.tex', 'w', encoding='utf-8', newline='\n').write('\n'.join(mac) + '\n')
print('numbers_r2e', len(mac))

# ---- estimate against reference-only predictor (Table 2 as a figure)
P_ = S['paired']
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.2), sharey=True)
pairs = [('Re-calibrated in\nevery recording', T['all_rec_meansd'], T['null_rec_all'], 'rec'), ('One calibration\nper dog', T['na_base_meansd_full'], T['null_base_na'], 'base')]
for ax, (k, kk) in zip(axs, [('sys', 'Systolic LVP'), ('dpmax', 'dP/dt$_{max}$')]):
    for i, (lab, net, ref, pk) in enumerate(pairs):
        assert net['n_beats'] == ref['n_beats'] == P_[pk][k]['n'] and abs(P_[pk][k]['ccc_model'] - net[k]['ccc']) < 1e-9 and abs(P_[pk][k]['ccc_null'] - ref[k]['ccc']) < 1e-9
        for t, dy, col, nm in [(net, 0.16, '#0072B2', 'Network estimate'), (ref, -0.16, '#D55E00', 'Reference only, no accelerometer')]:
            c = t[k]['ccc']; lo, hi = t[k]['ccc_ci']
            ax.errorbar(c, i + dy, xerr=[[c - lo], [hi - c]], fmt='o', ms=4, color=col, capsize=2, lw=1, label=nm if i == 0 else None)
        d = P_[pk][k]; ax.text(1.02, i, 'difference %.2f\n(%.2f to %.2f)' % (d['dccc'], d['dccc_ci'][0], d['dccc_ci'][1]), transform=ax.get_yaxis_transform(), va='center', fontsize=6)
    ax.set_yticks([0, 1]); ax.set_yticklabels([p[0] for p in pairs]); ax.set_ylim(1.6, -0.6); ax.set_xlim(-0.25, 1.0); ax.axvline(0, color='k', lw=0.4)
    ax.set_xlabel('CCC (95% CI)'); ax.set_title(kk, fontsize=7.5)
axs[0].legend(frameon=False, fontsize=6, loc='lower left', bbox_to_anchor=(0.0, 1.12), ncols=2)
for ax, s in zip(axs, 'ab'):
    ax.text(-0.05, 1.08, s, transform=ax.transAxes, fontweight='bold', fontsize=8)
fig.subplots_adjust(wspace=0.55); fig.savefig(f'{OUT}/figs/fig_calcmp_r2.pdf'); plt.close(fig)

# ---- change from the anchor recording by state (Table of changes as a figure)
DS = S['delta_by_state']; order = ['baseline', 'rvp', 'crt', 'lbbb', 'lbbbloading', 'lbbbisc', 'ischemia', 'lbbbdob', 'dobutamine']
assert sum(DS[k]['n'] for k in order) == DS['all']['n'] == S['delta']['pop_base']['n_recs']
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5)); x = np.arange(len(order))
for ax, (a, b, yl) in zip(axs, [('dsys_t', 'dsys_p', 'Change of systolic LVP (mmHg)'), ('ddp_t', 'ddp_p', 'Change of dP/dt$_{max}$ (%)')]):
    ax.bar(x - 0.2, [DS[k][a][0] for k in order], 0.4, yerr=[DS[k][a][1] for k in order], color='#444444', error_kw=dict(lw=0.6, capsize=1.5), label='Measured')
    ax.bar(x + 0.2, [DS[k][b][0] for k in order], 0.4, yerr=[DS[k][b][1] for k in order], color='#0072B2', error_kw=dict(lw=0.6, capsize=1.5), label='Estimated')
    ax.axhline(0, color='k', lw=0.4); ax.set_xticks(x); ax.set_xticklabels(['%s\n(%d)' % ('baseline (repeat)' if k == 'baseline' else k, DS[k]['n']) for k in order], rotation=60, fontsize=5.5); ax.set_ylabel(yl)
axs[0].legend(frameon=False, fontsize=6)
for ax, s in zip(axs, 'ab'):
    ax.text(-0.2, 1.06, s, transform=ax.transAxes, fontweight='bold', fontsize=8)
fig.tight_layout(); fig.savefig(f'{OUT}/figs/fig_state_r2.pdf'); plt.close(fig)

# ---- streaming replay against look-ahead
RT = {e['label']: e for e in S['rt']}
LK = [('overlap', 'up to 4.1 s', '$\\leq$4.1\n(offline)'), ('stream_L256', '0.51--0.54 s', '0.51–0.54'), ('stream_L128', '0.26--0.29 s', '0.26–0.29'), ('stream_L0', '0.00--0.03 s', '0.00–0.03')]
FAM = [('orig', 'Zero-phase input conditioning', '#444444', 's'), ('ue120c', 'Forward-only (expanding), re-trained', '#0072B2', 'o'), ('ue120b', 'Fixed on the anchor recording, re-trained', '#009E73', '^')]
key = lambda fam, lk, rt: ('submitted' + ('_detected' if rt else '')) if (fam, lk) == ('orig', 'overlap') else f'{fam}_{lk}' + ('_rt' if rt else '')
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4)); xs = np.arange(len(LK))
for fam, lab, col, mk in FAM:
    for ax, rt, val in [(axs[0], False, lambda e: e['rec']['mae']), (axs[1], False, lambda e: e['rec']['dpmax']['ccc']), (axs[2], True, lambda e: 100 * e['rec']['n_beats'] / S['n_eval_beats_all'])]:
        pts = [(i, val(RT[key(fam, lk, rt)])) for i, (lk, look, _) in enumerate(LK) if key(fam, lk, rt) in RT]
        for i, _ in pts:
            assert RT[key(fam, LK[i][0], rt)]['look'].replace('–', '--') == LK[i][1], (RT[key(fam, LK[i][0], rt)]['look'], LK[i][1])
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=mk, ms=3.5, lw=0.9, color=col, label=lab)
for ax, yl, s in zip(axs, ['Waveform MAE, re-calibrated (mmHg)', 'dP/dt$_{max}$ CCC, reference beats', 'Beats scored, detected in the estimate (%)'], 'abc'):
    ax.set_xticks(xs); ax.set_xticklabels([l[2] for l in LK], fontsize=5.5); ax.set_xlabel('Network look-ahead (s)'); ax.set_ylabel(yl, fontsize=6.5)
    ax.text(-0.28, 1.06, s, transform=ax.transAxes, fontweight='bold', fontsize=8)
axs[2].set_ylim(0, 100); h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=6, loc='upper center', ncols=3)
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(f'{OUT}/figs/fig_stream_r2.pdf'); plt.close(fig)
print('figures: agreement, perdog, calcmp, state, stream')
