"""Aggregate LODO runs -> stats + tables + figures for paper 4.

Run on the training machine after (part of) the queue finished:
    venv/bin/python analyze_master.py
Outputs to ./analysis/
"""
import csv, glob, json, os, collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt

D = '.'
RUNS = f'{D}/runs'
OUT = f'{D}/analysis'
FIG = f'{OUT}/figs'
os.makedirs(FIG, exist_ok=True)
FS = 500.0

idx = list(csv.DictReader(open(f'{D}/prep/index.csv')))
Z = np.load(f'{D}/prep/canine.npz')
dogs = sorted(set(r['animal'] for r in idx))
rid2meta = {r['rid']: r for r in idx}

plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.dpi': 200, 'savefig.bbox': 'tight'})
C = {'unett': '#0072B2', 'unet': '#009E73', 'lstm': '#D55E00', 'ridge': '#999999',
     'ens3': '#CC79A7'}

# ---------------- collect runs ----------------


def load_runs():
    runs = {}
    for mj in glob.glob(f'{RUNS}/*/metrics.json'):
        tag = os.path.basename(os.path.dirname(mj))
        try:
            runs[tag] = json.load(open(mj))
        except Exception:
            pass
    return runs


runs = load_runs()
print('runs found:', len(runs))


def cfg_of(tag):
    """strip fold to get config key, keep fold."""
    import re
    m = re.match(r'(ridge|cls)_f(\w+?)(_s(\d+))?$', tag)
    if m:
        return (m.group(1) + ('_s' + m.group(4) if m.group(4) else ''), m.group(2))
    m = re.match(r'(\w+?)_(acc|acc_ecg|ax|ay|az)_f(\w+?)_s(\d+)(_w(\d+))?(_fr([\d.]+))?$', tag)
    if not m:
        return None, None
    cfg = f'{m.group(1)}_{m.group(2)}_s{m.group(4)}'
    if m.group(6):
        cfg += f'_w{m.group(6)}'
    if m.group(8):
        cfg += f'_fr{m.group(8)}'
    return cfg, m.group(3)


by_cfg = collections.defaultdict(dict)
for tag, r in runs.items():
    cfg, fold = cfg_of(tag)
    if cfg:
        by_cfg[cfg][fold] = (tag, r)

# ---------------- per-sample summaries ----------------
summary = {}
for cfg, folds in sorted(by_cfg.items()):
    if cfg.startswith('cls'):
        continue
    lodo = {f: r for f, (t, r) in folds.items() if f in dogs and 'mae' in r.get('test', {})}
    if not lodo:
        continue
    maes = [r['test']['mae'] for r in lodo.values()]
    rms = [r['test']['rmse'] for r in lodo.values()]
    rs = [r['test']['r'] for r in lodo.values()]
    summary[cfg] = dict(n_folds=len(lodo), mae_mean=float(np.mean(maes)), mae_sd=float(np.std(maes)),
                        rmse_mean=float(np.mean(rms)), r_mean=float(np.mean(rs)),
                        mae_per_dog={f: round(r['test']['mae'], 3) for f, r in sorted(lodo.items())})
    print(cfg, 'folds=%d mae=%.2f±%.2f r=%.3f' % (len(lodo), np.mean(maes), np.std(maes), np.mean(rs)))

# ---------------- beat-level agreement ----------------


def load_beats(cfg):
    rows = []
    for f, (tag, r) in by_cfg[cfg].items():
        if f not in dogs:
            continue
        bc = f'{RUNS}/{tag}/beats.csv'
        if os.path.exists(bc):
            rows += list(csv.DictReader(open(bc)))
    return rows


def ccc(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    mx, my = x.mean(), y.mean()
    vx, vy = x.var(), y.var()
    cov = ((x - mx) * (y - my)).mean()
    return 2 * cov / (vx + vy + (mx - my) ** 2 + 1e-12)


def agreement(rows, tkey, pkey, B=2000, seed=0):
    t = np.array([float(r[tkey]) for r in rows])
    p = np.array([float(r[pkey]) for r in rows])
    an = np.array([r['animal'] for r in rows])
    diff = p - t
    stats = dict(n=len(t), bias=float(diff.mean()), loa_lo=float(diff.mean() - 1.96 * diff.std()),
                 loa_hi=float(diff.mean() + 1.96 * diff.std()), mae=float(np.abs(diff).mean()),
                 r=float(np.corrcoef(t, p)[0, 1]), ccc=float(ccc(t, p)))
    rng = np.random.RandomState(seed)
    uds = np.unique(an)
    bccc, bmae = [], []
    for _ in range(B):
        pick = rng.choice(uds, len(uds), replace=True)
        m = np.concatenate([np.where(an == d)[0] for d in pick])
        bccc.append(ccc(t[m], p[m]))
        bmae.append(np.abs(p[m] - t[m]).mean())
    stats['ccc_lo'], stats['ccc_hi'] = [float(np.percentile(bccc, q)) for q in (2.5, 97.5)]
    stats['mae_lo'], stats['mae_hi'] = [float(np.percentile(bmae, q)) for q in (2.5, 97.5)]
    return stats


MET = [('sys', 'systolic LVP [mmHg]'), ('dia', 'minimum diastolic LVP [mmHg]'),
       ('dpmax', 'dP/dt$_{max}$ [mmHg/s]'), ('dpmin', 'dP/dt$_{min}$ [mmHg/s]')]

agree = {}
for cfg in list(by_cfg):
    if not cfg.startswith(('unett_acc_s42', 'unet_acc_s42', 'lstm_acc_s42')) or '_w' in cfg or '_fr' in cfg:
        continue
    rows = load_beats(cfg)
    if not rows:
        continue
    agree[cfg] = {k: agreement(rows, f'{k}_t', f'{k}_p') for k, _ in MET}
    print(cfg, 'beats=%d sysCCC=%.3f dpmaxCCC=%.3f' %
          (len(rows), agree[cfg]['sys']['ccc'], agree[cfg]['dpmax']['ccc']))

# ---------------- 3-seed ensemble ----------------


def lp30(x):
    b, a = butter(4, 30.0 / (FS / 2), 'low')
    return filtfilt(b, a, x)


WJ = f'{D}/winner.json'
W = json.load(open(WJ))['winner'] if os.path.exists(WJ) else 'unet'
SEEDS = tuple(s for s in (42, 43, 44, 45, 46) if f'{W}_acc_s{s}' in by_cfg)
if len(SEEDS) < 3:
    W, SEEDS = 'unet', (42, 43, 44)
print('ensemble base:', W, 'seeds:', SEEDS)

ens_beats, ens_samp = [], []
have_seeds = all(f'{W}_acc_s{s}' in by_cfg for s in SEEDS)
if have_seeds:
    spread_rows = []
    for dog in dogs:
        tags = []
        for s in SEEDS:
            fd = by_cfg[f'{W}_acc_s{s}'].get(dog)
            if fd:
                tags.append(fd[0])
        if len(tags) < len(SEEDS):
            continue
        st = [np.load(f'{RUNS}/{t}/stitched.npz') for t in tags]
        for r in idx:
            if r['animal'] != dog or r['rid'] not in st[0]:
                continue
            preds = np.stack([s[r['rid']] for s in st])
            pm = preds.mean(0)
            y = Z[f"{r['rid']}_lvp"].astype(float)
            ens_samp.append(np.stack([y, pm]))
            pk = Z[f"{r['rid']}_beats"]
            yl, pl = lp30(y), lp30(pm)
            dpy, dpp = np.gradient(yl, 1 / FS), np.gradient(pl, 1 / FS)
            pls = [lp30(p) for p in preds]
            dps = [np.gradient(p, 1 / FS) for p in pls]
            for b in range(len(pk) - 1):
                s0, e0 = pk[b], pk[b + 1]
                if e0 - s0 < int(0.2 * FS) or e0 - s0 > int(1.5 * FS):
                    continue
                dp_seeds = [float(d[s0:e0].max()) for d in dps]
                ens_beats.append(dict(rid=r['rid'], animal=dog, interv=r['interv'], beat=b,
                                      sys_t=float(yl[s0:e0].max()), sys_p=float(pl[s0:e0].max()),
                                      dia_t=float(yl[s0:e0].min()), dia_p=float(pl[s0:e0].min()),
                                      dpmax_t=float(dpy[s0:e0].max()), dpmax_p=float(dpp[s0:e0].max()),
                                      dpmin_t=float(dpy[s0:e0].min()), dpmin_p=float(dpp[s0:e0].min()),
                                      dpmax_spread=float(np.std(dp_seeds))))
    if ens_samp:
        ay = np.concatenate(ens_samp, 1)
        summary['ens3'] = dict(n_folds=len(dogs), mae_mean=float(np.abs(ay[0] - ay[1]).mean()),
                               rmse_mean=float(np.sqrt(((ay[0] - ay[1]) ** 2).mean())),
                               r_mean=float(np.corrcoef(ay[0], ay[1])[0, 1]))
        agree['ens3'] = {k: agreement(ens_beats, f'{k}_t', f'{k}_p') for k, _ in MET}
        with open(f'{OUT}/ens3_beats.csv', 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(ens_beats[0].keys()))
            w.writeheader(); w.writerows(ens_beats)
        print('ens3 mae=%.2f sysCCC=%.3f' % (summary['ens3']['mae_mean'], agree['ens3']['sys']['ccc']))

json.dump(dict(summary=summary, agree=agree), open(f'{OUT}/summary.json', 'w'), indent=1)

# ---------------- classification aggregate ----------------
cls_rows = []
for f in dogs:
    fd = by_cfg.get('cls_s42', {}).get(f)
    if fd:
        pc = f'{RUNS}/{fd[0]}/preds.csv'
        if os.path.exists(pc):
            cls_rows += list(csv.DictReader(open(pc)))
cls_res = {}
if cls_rows:
    from sklearn.metrics import roc_auc_score, balanced_accuracy_score, f1_score, confusion_matrix, roc_curve
    CLASSES = json.load(open(glob.glob(f'{RUNS}/cls_f*_s42/metrics.json')[0]))['classes']
    yt = [int(r['true_mc']) for r in cls_rows]
    yp = [int(r['pred_mc']) for r in cls_rows]
    bi = [int(r['true_isch']) for r in cls_rows]
    pi = [float(r['p_isch']) for r in cls_rows]
    an = np.array([r['animal'] for r in cls_rows])
    cls_res = dict(bal_acc=float(balanced_accuracy_score(yt, yp)),
                   macro_f1=float(f1_score(yt, yp, average='macro')),
                   auroc=float(roc_auc_score(bi, pi)), n=len(yt), classes=CLASSES)
    rng = np.random.RandomState(0)
    aucs = []
    for _ in range(2000):
        pick = rng.choice(np.unique(an), len(np.unique(an)), replace=True)
        m = np.concatenate([np.where(an == d)[0] for d in pick])
        if len(set(np.array(bi)[m])) > 1:
            aucs.append(roc_auc_score(np.array(bi)[m], np.array(pi)[m]))
    cls_res['auroc_lo'], cls_res['auroc_hi'] = [float(np.percentile(aucs, q)) for q in (2.5, 97.5)]
    json.dump(cls_res, open(f'{OUT}/cls_summary.json', 'w'), indent=1)
    print('CLS', {k: v for k, v in cls_res.items() if k != 'classes'})

    cm = confusion_matrix(yt, yp, labels=list(range(len(CLASSES))), normalize='true')
    cm = np.nan_to_num(cm)
    fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.9))
    im = ax[0].imshow(cm, cmap='Blues', vmin=0, vmax=1)
    ax[0].set_xticks(range(len(CLASSES))); ax[0].set_xticklabels(CLASSES, rotation=45, ha='right')
    ax[0].set_yticks(range(len(CLASSES))); ax[0].set_yticklabels(CLASSES)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax[0].text(j, i, f'{cm[i, j]:.2f}', ha='center', va='center',
                       color='white' if cm[i, j] > 0.5 else 'black', fontsize=6)
    ax[0].set_xlabel('Predicted'); ax[0].set_ylabel('True'); ax[0].set_title('(a) Intervention recognition')
    fpr, tpr, _ = roc_curve(bi, pi)
    ax[1].plot(fpr, tpr, color=C['unett'])
    ax[1].plot([0, 1], [0, 1], 'k--', lw=0.6)
    ax[1].set_xlabel('False positive rate'); ax[1].set_ylabel('True positive rate')
    ax[1].set_title('(b) Ischaemia detection ROC (AUROC %.2f)' % cls_res['auroc'])
    fig.tight_layout(); fig.savefig(f'{FIG}/fig_cls.pdf'); plt.close(fig)

# ---------------- figures ----------------
# F1 example signals: one dog, baseline vs ischemia
try:
    isc_r = next(r for r in idx if r['interv'] == 'ischemia')
    base_r = next(r for r in idx if r['interv'] == 'baseline' and r['animal'] == isc_r['animal'])
    fig, axs = plt.subplots(3, 2, figsize=(6.8, 3.8), sharex=True)
    for col, rr in enumerate([base_r, isc_r]):
        acc = Z[f"{rr['rid']}_acc"]; lvp = Z[f"{rr['rid']}_lvp"]; ecg = Z[f"{rr['rid']}_ecg"]
        s = int(2 * FS); e = s + int(6 * FS)
        t = np.arange(e - s) / FS
        axs[0, col].plot(t, acc[2, s:e], lw=0.5, color='#444444')
        axs[0, col].set_title(f"{rr['animal']} — {rr['interv']}")
        axs[1, col].plot(t, ecg[s:e], lw=0.5, color='#D55E00')
        axs[2, col].plot(t, lvp[s:e], lw=0.8, color=C['unett'])
        axs[2, col].set_xlabel('Time [s]')
    axs[0, 0].set_ylabel('acc$_z$ [m/s$^2$]')
    axs[1, 0].set_ylabel('ECG [a.u.]')
    axs[2, 0].set_ylabel('LVP [mmHg]')
    fig.tight_layout(); fig.savefig(f'{FIG}/fig_signals.pdf'); plt.close(fig)
except StopIteration:
    pass

# F2 per-dog MAE
main_cfgs = [c for c in ['unett_acc_s42', 'unet_acc_s42', 'lstm_acc_s42', 'ridge'] if c in summary]
if main_cfgs:
    fig, ax = plt.subplots(figsize=(6.8, 2.6))
    w = 0.8 / len(main_cfgs)
    for k, cfg in enumerate(main_cfgs):
        per = summary[cfg].get('mae_per_dog', {})
        xs = np.arange(len(dogs)) + k * w
        ax.bar(xs, [per.get(d, np.nan) for d in dogs], w,
               label=cfg.split('_')[0], color=C.get(cfg.split('_')[0]))
    ax.set_xticks(np.arange(len(dogs)) + 0.4); ax.set_xticklabels(dogs, rotation=60, fontsize=6)
    ax.set_ylabel('LVP MAE [mmHg]'); ax.legend(frameon=False, ncols=4)
    fig.tight_layout(); fig.savefig(f'{FIG}/fig_perdog.pdf'); plt.close(fig)

# F3 overlays best/median/worst by the selected configuration
cfg0 = f'{W}_acc_s42' if f'{W}_acc_s42' in summary else 'unet_acc_s42'
if cfg0 in summary and cfg0 in by_cfg:
    per = summary[cfg0]['mae_per_dog']
    o = sorted(per, key=per.get)
    picks = [o[0], o[len(o) // 2], o[-1]]
    fig, axs = plt.subplots(len(picks), 1, figsize=(6.8, 4.2), sharex=True)
    for ax, dog in zip(axs, picks):
        tag = by_cfg[cfg0][dog][0]
        st = np.load(f'{RUNS}/{tag}/stitched.npz')
        rid = [r['rid'] for r in idx if r['animal'] == dog and r['rid'] in st][0]
        y = Z[f'{rid}_lvp']; p = st[rid]
        s = int(1 * FS); e = min(len(y), s + int(8 * FS))
        t = np.arange(e - s) / FS
        ax.plot(t, y[s:e], color='k', lw=0.9, label='measured')
        ax.plot(t, p[s:e], color=C['unett'], lw=0.9, label='estimated')
        ax.set_ylabel('LVP [mmHg]')
        ax.text(0.99, 0.92, f'{dog} (MAE {per[dog]:.1f})', transform=ax.transAxes, ha='right', fontsize=7)
    axs[0].legend(frameon=False, ncols=2)
    axs[-1].set_xlabel('Time [s]')
    fig.tight_layout(); fig.savefig(f'{FIG}/fig_overlay.pdf'); plt.close(fig)

# F4 scatter + BA for ens3 (fallback s42) sys & dpmax
rows = ens_beats if ens_beats else load_beats(cfg0)
if rows:
    t_sys = np.array([float(r['sys_t']) for r in rows]); p_sys = np.array([float(r['sys_p']) for r in rows])
    t_dp = np.array([float(r['dpmax_t']) for r in rows]); p_dp = np.array([float(r['dpmax_p']) for r in rows])
    fig, axs = plt.subplots(2, 2, figsize=(6.8, 5.4))
    for j, (tt, pp, lab) in enumerate([(t_sys, p_sys, 'systolic LVP [mmHg]'),
                                       (t_dp, p_dp, 'dP/dt$_{max}$ [mmHg/s]')]):
        ax = axs[0, j]
        ax.plot(tt, pp, '.', ms=1.5, alpha=0.25, color=C['unett'])
        lim = [min(tt.min(), pp.min()), max(tt.max(), pp.max())]
        ax.plot(lim, lim, 'k--', lw=0.6)
        ax.set_xlabel(f'Measured {lab}'); ax.set_ylabel(f'Estimated {lab}')
        ax.set_title('CCC %.3f' % ccc(tt, pp), fontsize=8)
        ax = axs[1, j]
        m = (tt + pp) / 2; d = pp - tt
        ax.plot(m, d, '.', ms=1.5, alpha=0.25, color='#555555')
        for v, ls in [(d.mean(), '-'), (d.mean() + 1.96 * d.std(), '--'), (d.mean() - 1.96 * d.std(), '--')]:
            ax.axhline(v, color='#D55E00', ls=ls, lw=0.8)
        ax.set_xlabel(f'Mean of methods, {lab}'); ax.set_ylabel('Estimated − measured')
    fig.tight_layout(); fig.savefig(f'{FIG}/fig_agreement.pdf'); plt.close(fig)

# F5 ablations: inputs & window — computed on the common cohort of completed folds
abl_stats = {}


def cohort(cfgs):
    sets = [set(summary[c]['mae_per_dog']) for c in cfgs if c in summary and 'mae_per_dog' in summary[c]]
    if len(sets) < len(cfgs):
        return set()
    return set.intersection(*sets)


inp_cfgs = [('unet_acc_s42', 'xyz'), ('unet_acc_ecg_s42', 'xyz+ECG'),
            ('unet_ax_s42', 'x'), ('unet_ay_s42', 'y'), ('unet_az_s42', 'z')]
coh_inp = cohort([c for c, _ in inp_cfgs])
win_cfgs = [('unet_acc_s42_w1024', '2.0 s'), ('unet_acc_s42', '4.1 s'), ('unet_acc_s42_w4096', '8.2 s')]
coh_win = cohort([c for c, _ in win_cfgs])


def coh_mae(cfg, coh):
    vals = [summary[cfg]['mae_per_dog'][d] for d in sorted(coh)]
    return float(np.mean(vals)), float(np.std(vals))


fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.4))
if coh_inp:
    ys, es, ls = [], [], []
    for cfg, lab in inp_cfgs:
        m, s = coh_mae(cfg, coh_inp)
        abl_stats[cfg] = m
        ls.append(lab); ys.append(m); es.append(s)
    axs[0].bar(range(len(ys)), ys, yerr=es, color=C['unett'], capsize=2)
    axs[0].set_xticks(range(len(ys))); axs[0].set_xticklabels(ls)
    axs[0].set_ylabel('LVP MAE [mmHg]'); axs[0].set_title(f'(a) Input channels (n={len(coh_inp)} dogs)', fontsize=8)
if coh_win:
    ys2, es2, ls2 = [], [], []
    for cfg, lab in win_cfgs:
        m, s = coh_mae(cfg, coh_win)
        abl_stats['win:' + cfg] = m
        ls2.append(lab); ys2.append(m); es2.append(s)
    axs[1].bar(range(len(ys2)), ys2, yerr=es2, color=C['unet'], capsize=2)
    axs[1].set_xticks(range(len(ys2))); axs[1].set_xticklabels(ls2)
    axs[1].set_title(f'(b) Window length (n={len(coh_win)} dogs)', fontsize=8)
fig.tight_layout(); fig.savefig(f'{FIG}/fig_ablation.pdf'); plt.close(fig)

# F6 data efficiency (common cohort)
de = [('unet_acc_s42_fr0.25', 0.25), ('unet_acc_s42_fr0.5', 0.5), ('unet_acc_s42', 1.0)]
coh_de = cohort([c for c, _ in de])
if coh_de:
    pts = []
    for c, fr in de:
        m, s = coh_mae(c, coh_de)
        abl_stats['fr:' + c] = m
        pts.append((fr, m, s))
    fig, ax = plt.subplots(figsize=(3.3, 2.4))
    ax.errorbar([p[0] for p in pts], [p[1] for p in pts], yerr=[p[2] for p in pts],
                marker='o', color=C['unett'], capsize=2)
    ax.set_xlabel('Fraction of training dogs'); ax.set_ylabel('LVP MAE [mmHg]')
    ax.set_title(f'n={len(coh_de)} dogs', fontsize=8)
    fig.tight_layout(); fig.savefig(f'{FIG}/fig_dataeff.pdf'); plt.close(fig)

# F7 robustness: prefer eval_noise.py output for the primary model
nz = collections.defaultdict(list)
rj = f'{OUT}/robust_ue120.json'
if not os.path.exists(rj):
    rj = f'{OUT}/robust_unet.json'
if os.path.exists(rj):
    rb = json.load(open(rj))
    for k, v in rb.items():
        if k != 'clean':
            nz['test_' + k].append(v)
else:
    for f, (tag, r) in by_cfg.get('unett_acc_s42', {}).items():
        if f not in dogs:
            continue
        for k, v in r.items():
            if k.startswith('test_snr') or k.startswith('test_drift'):
                nz[k].append(v['mae'])
if nz:
    fig, ax = plt.subplots(figsize=(3.3, 2.4))
    snrs = [20, 10, 5, 0]
    vals = [np.mean(nz.get(f'test_snr{s}', [np.nan])) for s in snrs]
    clean = json.load(open(rj))['clean'] if os.path.exists(rj) else summary[cfg0]['mae_mean']
    ax.plot([25] + snrs, [clean] + vals, marker='o', color=C['unett'])
    ax.set_xticks([25] + snrs); ax.set_xticklabels(['clean', '20', '10', '5', '0'])
    ax.set_xlabel('Additive noise SNR [dB]'); ax.set_ylabel('LVP MAE [mmHg]')
    ax.invert_xaxis()
    fig.tight_layout(); fig.savefig(f'{FIG}/fig_robust.pdf'); plt.close(fig)
    json.dump({k: float(np.mean(v)) for k, v in nz.items()}, open(f'{OUT}/robust.json', 'w'), indent=1)

# F9 uncertainty (ens spread vs error + risk-coverage)
if ens_beats:
    sp = np.array([b['dpmax_spread'] for b in ens_beats])
    er = np.abs(np.array([b['dpmax_p'] - b['dpmax_t'] for b in ens_beats]))
    from scipy.stats import spearmanr
    rho = float(spearmanr(sp, er).statistic)
    o = np.argsort(sp)
    cov = np.linspace(0.1, 1.0, 19)
    rc = [er[o[:int(c * len(o))]].mean() for c in cov]
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.4))
    axs[0].plot(sp, er, '.', ms=1.5, alpha=0.3, color='#555555')
    axs[0].set_xlabel('Ensemble spread of dP/dt$_{max}$ [mmHg/s]')
    axs[0].set_ylabel('|error| [mmHg/s]')
    axs[0].set_title(f'(a) Spearman $\\rho$ = {rho:.2f}', fontsize=8)
    axs[1].plot(cov, rc, marker='.', color=C['unett'])
    axs[1].set_xlabel('Coverage (fraction of beats retained)')
    axs[1].set_ylabel('MAE dP/dt$_{max}$ [mmHg/s]')
    axs[1].set_title('(b) Risk–coverage', fontsize=8)
    fig.tight_layout(); fig.savefig(f'{FIG}/fig_uncert.pdf'); plt.close(fig)
    json.dump(dict(spearman=rho, cov=[float(c) for c in cov], rc=[float(x) for x in rc]),
              open(f'{OUT}/uncert.json', 'w'), indent=1)

# ---------------- one-point offset calibration (first 2 s of each test recording) ----------------


def calibrated_eval(cfg, mode='affine', seeds=None):
    samp, beats2 = [], []
    for dog in dogs:
        if seeds:                       # ensemble of seeds
            sts = []
            for s in seeds:
                fd = by_cfg.get(f'{cfg}_s{s}', {}).get(dog)
                if fd:
                    sts.append(np.load(f'{RUNS}/{fd[0]}/stitched.npz'))
            if len(sts) < len(seeds):
                continue
        else:
            fd = by_cfg.get(cfg, {}).get(dog)
            if not fd:
                continue
            sts = [np.load(f'{RUNS}/{fd[0]}/stitched.npz')]
        st = sts[0]
        for r in idx:
            if r['animal'] != dog or r['rid'] not in st:
                continue
            y = Z[f"{r['rid']}_lvp"].astype(float)
            p = np.mean([s[r['rid']].astype(float) for s in sts], axis=0)
            k = int(2 * FS)
            if mode == 'offset':
                p = p + (y[:k].mean() - p[:k].mean())
            else:                        # affine: gain + offset from first 2 s
                g = (y[:k].std() + 1e-6) / (p[:k].std() + 1e-6)
                g = float(np.clip(g, 0.33, 3.0))
                p = (p - p[:k].mean()) * g + y[:k].mean()
            samp.append(np.stack([y, p]))
            pk = Z[f"{r['rid']}_beats"]
            yl, pl = lp30(y), lp30(p)
            dpy, dpp = np.gradient(yl, 1 / FS), np.gradient(pl, 1 / FS)
            for b in range(len(pk) - 1):
                s0, e0 = pk[b], pk[b + 1]
                if e0 - s0 < int(0.2 * FS) or e0 - s0 > int(1.5 * FS):
                    continue
                beats2.append(dict(animal=dog, rid=r['rid'], interv=r['interv'],
                                   sys_t=float(yl[s0:e0].max()), sys_p=float(pl[s0:e0].max()),
                                   dia_t=float(yl[s0:e0].min()), dia_p=float(pl[s0:e0].min()),
                                   dpmax_t=float(dpy[s0:e0].max()), dpmax_p=float(dpp[s0:e0].max()),
                                   dpmin_t=float(dpy[s0:e0].min()), dpmin_p=float(dpp[s0:e0].min())))
    if not samp:
        return None
    ay = np.concatenate(samp, 1)
    return dict(mae=float(np.abs(ay[0] - ay[1]).mean()),
                rmse=float(np.sqrt(((ay[0] - ay[1]) ** 2).mean())),
                r=float(np.corrcoef(ay[0], ay[1])[0, 1]),
                agree={k: agreement(beats2, f'{k}_t', f'{k}_p') for k, _ in MET},
                beats=beats2)


base = f'{W}_acc'
cal = calibrated_eval(base, mode='affine', seeds=SEEDS) if have_seeds else \
    calibrated_eval('unet_acc_s42', mode='affine')
cal_off = calibrated_eval(base, mode='offset', seeds=SEEDS) if have_seeds else \
    calibrated_eval('unet_acc_s42', mode='offset')
if cal:
    json.dump(dict(affine={k: v for k, v in cal.items() if k != 'beats'},
                   offset={k: v for k, v in cal_off.items() if k != 'beats'}),
              open(f'{OUT}/calibrated.json', 'w'), indent=1)
    print('cal-affine mae=%.2f sysCCC=%.3f dpmaxCCC=%.3f' %
          (cal['mae'], cal['agree']['sys']['ccc'], cal['agree']['dpmax']['ccc']))
    print('cal-offset mae=%.2f sysCCC=%.3f' % (cal_off['mae'], cal_off['agree']['sys']['ccc']))
    # per-intervention agreement table (calibrated ensemble)
    iv_order = ['baseline', 'rvp', 'crt', 'lbbb', 'lbbbloading', 'lbbbdob', 'dobutamine',
                'ischemia', 'lbbbisc']
    lines = [r'\begin{tabularx}{\textwidth}{lYYYYY}', r'\toprule',
             r'\textbf{State} & \textbf{Beats} & \textbf{Dogs} & \textbf{Sys.\ LVP MAE} & \textbf{Sys.\ LVP CCC} & \textbf{dP/dt$_{max}$ CCC}\\',
             r'\midrule']
    for iv in iv_order:
        bb = [b for b in cal['beats'] if b['interv'] == iv]
        if len(bb) < 30:
            continue
        st = [b['sys_t'] for b in bb]; sp = [b['sys_p'] for b in bb]
        dt = [b['dpmax_t'] for b in bb]; dp = [b['dpmax_p'] for b in bb]
        mae_s = float(np.mean(np.abs(np.array(sp) - np.array(st))))
        lines.append('%s & %d & %d & %.1f & %.3f & %.3f \\\\' %
                     (iv, len(bb), len(set(b['animal'] for b in bb)), mae_s,
                      ccc(st, sp), ccc(dt, dp)))
    lines += [r'\bottomrule', r'\end{tabularx}']
    open(f'{OUT}/table_interv.tex', 'w').write('\n'.join(lines) + '\n')

# architecture schematic
fig, ax = plt.subplots(figsize=(6.8, 2.6))
ax.axis('off')


def box(x, y, w, h, label, fc='#E8F1F8', ec='#0072B2', fs=6.5):
    ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, label, ha='center', va='center', fontsize=fs)


def arrow(x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color='#444444', lw=1))


box(0.00, 0.40, 0.10, 0.22, 'acc$_{x,y,z}$\n2048$\\times$3\n(4.1 s)', fc='#F5F5F5', ec='#777777')
xs = 0.13
for i, ch in enumerate([32, 64, 128, 256]):
    h = 0.55 - i * 0.09
    box(xs, 0.50 - h / 2 + 0.11, 0.075, h, f'Conv$\\times$2\n{ch} ch\n$\\downarrow$2', fs=5.8)
    if i:
        arrow(xs - 0.02, 0.5, xs, 0.5)
    xs += 0.095
box(xs, 0.42, 0.085, 0.18, 'bottleneck\nConv$\\times$2', fc='#FDEBD9', ec='#D55E00', fs=5.8)
arrow(xs - 0.02, 0.5, xs, 0.5)
xs += 0.105
for i, ch in enumerate([256, 128, 64, 32]):
    h = 0.28 + i * 0.09
    box(xs, 0.50 - h / 2 + 0.11, 0.075, h, f'Up$\\uparrow$2\nConv$\\times$2\n{ch} ch', fs=5.8)
    arrow(xs - 0.02, 0.5, xs, 0.5)
    xs += 0.095
box(xs, 0.40, 0.10, 0.22, 'LVP\n2048$\\times$1\n[mmHg]', fc='#EAF7F1', ec='#009E73')
arrow(xs - 0.02, 0.5, xs, 0.5)
for i in range(4):
    x_enc = 0.13 + i * 0.095 + 0.037
    x_dec = 0.13 + 4 * 0.095 + 0.105 + (3 - i) * 0.095 + 0.037
    y = 0.88 - i * 0.045
    ax.plot([x_enc, x_enc, x_dec, x_dec], [0.75, y, y, 0.75], color='#999999', lw=0.7, ls='--')
ax.text(0.5, 0.97, 'skip connections', ha='center', fontsize=6, color='#666666')
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
fig.savefig(f'{FIG}/fig_arch.pdf'); plt.close(fig)

# ---------------- numbers.tex ----------------


def num(x, d=2):
    return ('%.' + str(d) + 'f') % x


mac = []


def M(name, val):
    mac.append('\\newcommand{\\%s}{%s}' % (name, val))


n_beats_tot = sum(int(r['n_beats']) for r in idx)
M('nDogs', len(dogs)); M('nRecs', len(idx)); M('totMin', num(sum(float(r['dur_s']) for r in idx) / 60, 1))
M('nBeatsTot', n_beats_tot)
M('nMKdogs', len([d for d in dogs if d.startswith('MK')]))
M('nMVdogs', len([d for d in dogs if d.startswith('MV')]))
hrs = [float(r['hr']) for r in idx if r['hr']]
M('hrMin', num(min(hrs), 0)); M('hrMax', num(max(hrs), 0)); M('hrMed', num(float(np.median(hrs)), 0))
name_map = {'unett_acc_s42': 'UNETT', 'unet_acc_s42': 'UNET', 'lstm_acc_s42': 'LSTM',
            'ridge': 'RIDGE', 'ens3': 'ENS', 'ue120_acc_s42': 'UWD'}
M('ensSeeds', len(SEEDS))
for cfg, nm in name_map.items():
    if cfg in summary:
        M('mae' + nm, num(summary[cfg]['mae_mean']))
        if 'mae_sd' in summary[cfg]:
            M('maeSd' + nm, num(summary[cfg]['mae_sd']))
        M('r' + nm, num(summary[cfg]['r_mean'], 3))
        M('rmse' + nm, num(summary[cfg]['rmse_mean']))
# cohort-based ablation macros override pooled ones for fair comparison
abl_map = {'unet_acc_s42': 'AblFull', 'unet_acc_ecg_s42': 'AccEcg', 'unet_ax_s42': 'Ax',
           'unet_ay_s42': 'Ay', 'unet_az_s42': 'Az',
           'win:unet_acc_s42_w1024': 'Wshort', 'win:unet_acc_s42': 'Wmid',
           'win:unet_acc_s42_w4096': 'Wlong',
           'fr:unet_acc_s42_fr0.25': 'FrQ', 'fr:unet_acc_s42_fr0.5': 'FrH',
           'fr:unet_acc_s42': 'FrFull'}
for k, nm in abl_map.items():
    if k in abl_stats:
        M('mae' + nm, num(abl_stats[k]))
M('nAblDogs', len(coh_inp)); M('nWinDogs', len(coh_win)); M('nFracDogs', len(coh_de))
for cfg, nm in [('ens3', 'Ens'), ('unett_acc_s42', 'Unett')]:
    if cfg in agree:
        for k, _ in MET:
            a = agree[cfg][k]
            kk = k.capitalize()
            M(f'ccc{kk}{nm}', num(a['ccc'], 3))
            M(f'ccc{kk}{nm}Lo', num(a['ccc_lo'], 3)); M(f'ccc{kk}{nm}Hi', num(a['ccc_hi'], 3))
            d = 1 if k in ('sys', 'dia') else 0
            M(f'bias{kk}{nm}', num(a['bias'], d))
            M(f'loaLo{kk}{nm}', num(a['loa_lo'], d)); M(f'loaHi{kk}{nm}', num(a['loa_hi'], d))
            M(f'mae{kk}{nm}', num(a['mae'], d))
if cal:
    M('maeCal', num(cal['mae'])); M('rCal', num(cal['r'], 3))
    if cal_off:
        M('maeCalOff', num(cal_off['mae']))
        M('cccSysCalOff', num(cal_off['agree']['sys']['ccc'], 3))
    for k, _ in MET:
        a = cal['agree'][k]
        kk = k.capitalize()
        M(f'ccc{kk}Cal', num(a['ccc'], 3))
        M(f'ccc{kk}CalLo', num(a['ccc_lo'], 3)); M(f'ccc{kk}CalHi', num(a['ccc_hi'], 3))
        d = 1 if k in ('sys', 'dia') else 0
        M(f'bias{kk}Cal', num(a['bias'], d))
        M(f'loaLo{kk}Cal', num(a['loa_lo'], d)); M(f'loaHi{kk}Cal', num(a['loa_hi'], d))
# cross-series
for cfg, nm in [('unett_acc_s42', 'UNETT'), ('unet_acc_s42', 'UNET'), ('lstm_acc_s42', 'LSTM'),
                ('ue120_acc_s42', 'UWD')]:
    fd = by_cfg.get(cfg, {}).get('MKall')
    if fd:
        M('maeCross' + nm, num(fd[1]['test']['mae']))
        M('rCross' + nm, num(fd[1]['test']['r'], 3))
rfd = by_cfg.get('ridge', {}).get('MKall')
if rfd:
    M('maeCrossRIDGE', num(rfd[1]['test']['mae']))
# robustness
if os.path.exists(rj):
    M('maeCleanPooled', num(json.load(open(rj))['clean']))
if nz:
    for s, nm2 in [(20, 'Twenty'), (10, 'Ten'), (5, 'Five'), (0, 'Zero')]:
        if f'test_snr{s}' in nz:
            M(f'maeSnr{nm2}', num(float(np.mean(nz[f'test_snr{s}']))))
    for dr, nm2 in [(1.0, 'One'), (3.0, 'Three')]:
        if f'test_drift{dr}' in nz:
            M(f'maeDrift{nm2}', num(float(np.mean(nz[f'test_drift{dr}']))))
# uncertainty
if ens_beats and os.path.exists(f'{OUT}/uncert.json'):
    u = json.load(open(f'{OUT}/uncert.json'))
    M('uncSpearman', num(u['spearman'], 2))
    rcpairs = dict(zip([round(c, 3) for c in u['cov']], u['rc']))
    full = u['rc'][-1]
    M('rcFull', num(full, 0))
    for c, nm2 in [(0.9, 'Ninety'), (0.7, 'Seventy'), (0.5, 'Fifty')]:
        key = min(rcpairs, key=lambda k: abs(k - c))
        M('rc' + nm2, num(rcpairs[key], 0))
if cls_res:
    M('clsBalAcc', num(cls_res['bal_acc'], 3)); M('clsMacroF', num(cls_res['macro_f1'], 3))
    M('clsAuroc', num(cls_res['auroc'], 3))
    M('clsAurocLo', num(cls_res['auroc_lo'], 3)); M('clsAurocHi', num(cls_res['auroc_hi'], 3))
    perfold = []
    for f in dogs:
        fd = by_cfg.get('cls_s42', {}).get(f)
        if fd:
            perfold.append((f, fd[1]['test']['bal_acc'], fd[1]['val_best']))
    if perfold:
        bs_ = [b for _, b, _ in perfold]
        M('clsBalAccMin', num(min(bs_), 2)); M('clsBalAccMax', num(max(bs_), 2))
        M('clsValF', num(float(np.mean([v for _, _, v in perfold])), 2))
# params
fd = by_cfg.get('unet_acc_s42', {})
if fd:
    anyrun = next(iter(fd.values()))[1]
    M('paramsUNET', num(anyrun['params'] / 1e6, 1))
fdt = by_cfg.get('unett_acc_s42', {})
if fdt:
    M('paramsUNETT', num(next(iter(fdt.values()))[1]['params'] / 1e6, 1))
    M('trainWinTypical', int(anyrun['train_windows']))

lj = f'{OUT}/latency.json'
if os.path.exists(lj):
    lat = json.load(open(lj))
    M('latGPU', num(lat['cuda'], 1)); M('latCPU', num(lat['cpu'], 1))
    M('latCPUone', num(lat['cpu_1thread'], 1))

open(f'{OUT}/numbers.tex', 'w').write('\n'.join(mac) + '\n')

# ---------------- v2: sweep table, personalisation, conformal, saliency, aleatoric ----------------
VARLAB = [('unet', 'baseline U-Net'), ('uk15', 'kernel 15'), ('uwd', 'width $\\times$1.5'),
          ('ue120', '120 epochs'), ('ujk', '+ jerk channels'), ('ust', '+ spectral loss'),
          ('uht', 'heteroscedastic NLL'), ('uem', 'EMA weights'), ('uk15em', 'kernel 15 + EMA'),
          ('ussl', 'SSL pretraining')]
sw_lines = [r'\begin{tabularx}{\textwidth}{lYY}', r'\toprule',
            r'\textbf{Configuration} & \textbf{Validation MAE (mmHg)} & \textbf{Test MAE (mmHg)}\\',
            r'\midrule']
for pref, lab in VARLAB:
    vals, tst = [], []
    for d in dogs:
        mj = f'{RUNS}/{pref}_acc_f{d}_s42/metrics.json'
        if os.path.exists(mj):
            try:
                m = json.load(open(mj))
                vals.append(m['best_val']); tst.append(m['test']['mae'])
            except Exception:
                pass
    if len(vals) >= 15:
        star = r'\textbf{' if pref == W else ''
        end = '}' if star else ''
        sw_lines.append('%s%s%s & %s%.2f%s & %.2f \\\\' % (star, lab, end, star, np.mean(vals), end, np.mean(tst)))
        if pref == W:
            M('valWinner', num(float(np.mean(vals))))
        if pref == 'unet':
            M('valBase', num(float(np.mean(vals))))
sw_lines += [r'\bottomrule', r'\end{tabularx}']
open(f'{OUT}/table_sweep.tex', 'w').write('\n'.join(sw_lines) + '\n')

# personalisation aggregation
import re as _re
pers = sorted(f for f in glob.glob(f'{D}/personal/*.json')
              if _re.match(r'^M[KV]\d+\.json$', os.path.basename(f)))
if pers:
    pj = [json.load(open(f)) for f in pers]
    for tier, nm in [('frozen', 'PersFroz'), ('frozen_cal', 'PersFrozCal'),
                     ('personal', 'Pers'), ('personal_cal', 'PersCal')]:
        m = [r[tier]['mae'] for r in pj]; rr = [r[tier]['r'] for r in pj]
        M('mae' + nm, num(float(np.mean(m)))); M('maeSd' + nm, num(float(np.std(m))))
        M('r' + nm, num(float(np.mean(rr)), 3))
    M('nPersDogs', len(pj))
    pb = []
    for f in glob.glob(f'{D}/personal/*_beats_personal_cal.csv'):
        if not _re.match(r'^M[KV]\d+_beats', os.path.basename(f)):
            continue
        pb += list(csv.DictReader(open(f)))
    if pb:
        ag = {k: agreement(pb, f'{k}_t', f'{k}_p') for k, _ in MET}
        for k, _ in MET:
            kk = k.capitalize()
            M(f'ccc{kk}Pers', num(ag[k]['ccc'], 3))
            M(f'ccc{kk}PersLo', num(ag[k]['ccc_lo'], 3)); M(f'ccc{kk}PersHi', num(ag[k]['ccc_hi'], 3))
        d0 = 1
        M('biasSysPers', num(ag['sys']['bias'], d0))
        M('loaLoSysPers', num(ag['sys']['loa_lo'], d0)); M('loaHiSysPers', num(ag['sys']['loa_hi'], d0))
        json.dump({k: ag[k] for k in ('sys', 'dia', 'dpmax', 'dpmin')},
                  open(f'{OUT}/personal_agree.json', 'w'), indent=1)
    print('personalisation aggregated over', len(pj), 'dogs')

# LODO-conformal intervals on the calibrated ensemble beats
if cal and cal.get('beats'):
    for key, nm in [('dpmax', 'Dpmax'), ('sys', 'Sys')]:
        errs = {}
        for b in cal['beats']:
            errs.setdefault(b['animal'], []).append(abs(b[f'{key}_p'] - b[f'{key}_t']))
        covs, widths = [], []
        for d0 in errs:
            calib = np.concatenate([np.array(v) for k2, v in errs.items() if k2 != d0])
            q = float(np.quantile(calib, 0.9))
            covs.append(float(np.mean(np.array(errs[d0]) <= q)))
            widths.append(q)
        M(f'conf{nm}Cov', num(float(np.mean(covs)), 3))
        M(f'conf{nm}W', num(float(np.median(widths)), 1 if key == 'sys' else 0))
    print('conformal done')

# saliency figure
sj = f'{OUT}/saliency.json'
if os.path.exists(sj):
    sal = json.load(open(sj))
    ph = np.array(sal['phase_ms'], float)
    ds = np.array([v if v is not None else np.nan for v in sal['dsys']], float)
    dd = np.array([v if v is not None else np.nan for v in sal['ddp']], float)
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.4))
    axs[0].plot(ph, ds, marker='.', color=C['unet'])
    axs[0].set_xlabel('Occlusion position rel. to beat onset [ms]')
    axs[0].set_ylabel('$|\\Delta$ systolic LVP$|$ [mmHg]')
    axs[0].axvline(0, color='#999999', lw=0.7, ls='--')
    axs[0].set_title('(a) Systolic LVP', fontsize=8)
    axs[1].plot(ph, dd, marker='.', color='#D55E00')
    axs[1].set_xlabel('Occlusion position rel. to beat onset [ms]')
    axs[1].set_ylabel('$|\\Delta$ dP/dt$_{max}|$ [mmHg/s]')
    axs[1].axvline(0, color='#999999', lw=0.7, ls='--')
    axs[1].set_title('(b) dP/dt$_{max}$', fontsize=8)
    fig.tight_layout(); fig.savefig(f'{FIG}/fig_saliency.pdf'); plt.close(fig)
    pk_sys = float(ph[np.nanargmax(ds)]); pk_dp = float(ph[np.nanargmax(dd)])
    M('salPeakSys', num(pk_sys, 0)); M('salPeakDp', num(pk_dp, 0))
    print('saliency fig done')

# reference-relative linear-probe state recognition
cdj = f'{OUT}/cls_delta.json'
if os.path.exists(cdj):
    from sklearn.metrics import roc_auc_score as _ras
    cd = json.load(open(cdj))
    for mode, nm in [('delta', 'Delta'), ('raw', 'Raw'), ('both', 'Both')]:
        if mode in cd:
            M(f'probe{nm}BalAcc', num(cd[mode]['bal_acc'], 3))
            M(f'probe{nm}F', num(cd[mode]['macro_f1'], 3))
            if 'auroc_isch' in cd[mode]:
                M(f'probe{nm}Auroc', num(cd[mode]['auroc_isch'], 3))
            if 'rec_auroc_isch' in cd[mode]:
                M(f'probe{nm}RecAuroc', num(cd[mode]['rec_auroc_isch'], 3))
            M(f'probe{nm}RecBalAcc', num(cd[mode]['rec_bal_acc'], 3))
    prcsv = f'{OUT}/cls_delta_preds.csv'
    if os.path.exists(prcsv):
        pr = list(csv.DictReader(open(prcsv)))
        for mode, nm in [('raw', 'Raw'), ('both', 'Both')]:
            rows2 = [r for r in pr if r['mode'] == mode]
            if not rows2:
                continue
            recs2 = {}
            for r in rows2:
                recs2.setdefault(r['rid'], []).append(r)
            data = [(rr[0]['fold'], int(rr[0]['interv'] in ('ischemia', 'lbbbisc')),
                     float(np.mean([float(x['p_isch']) for x in rr]))) for rr in recs2.values()]
            an2 = np.array([d0[0] for d0 in data])
            yt2 = np.array([d0[1] for d0 in data]); yp2 = np.array([d0[2] for d0 in data])
            rng = np.random.RandomState(0); aucs = []
            uds = np.unique(an2)
            for _ in range(2000):
                pick = rng.choice(uds, len(uds), replace=True)
                m_ = np.concatenate([np.where(an2 == d0)[0] for d0 in pick])
                if len(set(yt2[m_])) > 1:
                    aucs.append(_ras(yt2[m_], yp2[m_]))
            M(f'probe{nm}RecAurocLo', num(float(np.percentile(aucs, 2.5)), 3))
            M(f'probe{nm}RecAurocHi', num(float(np.percentile(aucs, 97.5)), 3))
    print('probe macros done')

# calibrated per-model / cross-series extras
cej = f'{OUT}/cal_extra.json'
if os.path.exists(cej):
    ce = json.load(open(cej))
    for k, nm in [('lodo_unet', 'CalUNET'), ('lodo_unett', 'CalUNETT'), ('lodo_lstm', 'CalLSTM'),
                  ('lodo_ue120', 'CalUWD'), ('cross_unet', 'CalCrossUNET'),
                  ('cross_unett', 'CalCrossUNETT'), ('cross_lstm', 'CalCrossLSTM'),
                  ('cross_ue120', 'CalCrossUWD')]:
        if k in ce:
            M('mae' + nm, num(ce[k]['mae'])); M('r' + nm, num(ce[k]['r'], 3))

# SSL low-label regime and tuned transformer
if 'usslq_acc_s42_fr0.25' in summary:
    M('maeSslFrQ', num(summary['usslq_acc_s42_fr0.25']['mae_mean']))
if 'utrtune_acc_s42' in summary:
    M('maeTrTune', num(summary['utrtune_acc_s42']['mae_mean']))

# ---- v4 analyses ----
# (1) within-recording trend concordance (calibrated ensemble beats)
if cal and cal.get('beats'):
    from scipy.stats import wilcoxon
    for key, nm in [('dpmax', 'Dpmax'), ('sys', 'Sys')]:
        rs_ = []
        byrec = {}
        for b in cal['beats']:
            byrec.setdefault(b['rid'], []).append((b[f'{key}_t'], b[f'{key}_p']))
        for rid, pairs in byrec.items():
            if len(pairs) < 15:
                continue
            tt = np.array([p_[0] for p_ in pairs]); pp = np.array([p_[1] for p_ in pairs])
            if tt.std() < 1e-6 or pp.std() < 1e-6:
                continue
            rs_.append(float(np.corrcoef(tt, pp)[0, 1]))
        if rs_:
            M(f'trend{nm}Med', num(float(np.median(rs_)), 2))
            M(f'trend{nm}Qlo', num(float(np.percentile(rs_, 25)), 2))
            M(f'trend{nm}Qhi', num(float(np.percentile(rs_, 75)), 2))
            M(f'trend{nm}N', len(rs_))
    # (3) repeated-measures-corrected LoA for systolic LVP
    d_by_dog = {}
    for b in cal['beats']:
        d_by_dog.setdefault(b['animal'], []).append(b['sys_p'] - b['sys_t'])
    means = np.array([np.mean(v) for v in d_by_dog.values()])
    withins = np.concatenate([np.array(v) - np.mean(v) for v in d_by_dog.values()])
    sd_tot = float(np.sqrt(means.var(ddof=1) + withins.var(ddof=1)))
    bias_rm = float(means.mean())
    M('rmBiasSys', num(bias_rm, 1))
    M('rmLoaLoSys', num(bias_rm - 1.96 * sd_tot, 1)); M('rmLoaHiSys', num(bias_rm + 1.96 * sd_tot, 1))
    # (4) paired model comparisons on per-dog MAE
    def perdog(cfg):
        return summary.get(cfg, {}).get('mae_per_dog', {})
    a_, b_ = perdog('ue120_acc_s42'), perdog('unet_acc_s42')
    common = sorted(set(a_) & set(b_))
    if len(common) >= 10:
        da = np.array([a_[d0] for d0 in common]); db = np.array([b_[d0] for d0 in common])
        M('pairUwdUnetP', ('%.3f' % wilcoxon(da, db).pvalue))
        M('pairUwdUnetMed', num(float(np.median(db - da)), 2))
    c_ = perdog('unett_acc_s42')
    common2 = sorted(set(b_) & set(c_))
    if len(common2) >= 10:
        db2 = np.array([b_[d0] for d0 in common2]); dc = np.array([c_[d0] for d0 in common2])
        M('pairUnetUnettP', ('%.3f' % wilcoxon(db2, dc).pvalue))

# (2) HR agreement from the estimated waveform (winner s42 stitched)
from scipy.signal import find_peaks
hr_t, hr_p = [], []
for r in idx:
    f = f"{RUNS}/{W}_acc_f{r['animal']}_s42/stitched.npz"
    if not os.path.exists(f):
        continue
    st = np.load(f)
    if r['rid'] not in st:
        continue
    p = lp30(st[r['rid']].astype(float))
    dp = np.gradient(p, 1 / FS)
    thr = 0.3 * np.percentile(dp, 98)
    pk, _ = find_peaks(dp, height=max(thr, 50.0), distance=int(0.25 * FS))
    if len(pk) > 3:
        hr_p.append(60.0 * FS / np.median(np.diff(pk)))
        hr_t.append(float(r['hr']))
if hr_t:
    hr_t = np.array(hr_t); hr_p = np.array(hr_p)
    M('hrMae', num(float(np.abs(hr_p - hr_t).mean()), 1))
    M('hrCcc', num(ccc(hr_t, hr_p), 3))
    M('hrN', len(hr_t))

# (5) winner-based personalisation (3 seeds) + seed-ensemble + cross-series personalisation
pers_ue120 = {}
for s in (0, 1, 2, 3, 4):
    fs_ = sorted(f for f in glob.glob(f'{D}/personal/*_ue120_s{s}.json')
                 if _re.match(r'^M[KV]\d+_ue120_s\d\.json$', os.path.basename(f)))
    if len(fs_) >= 15:
        pj2 = [json.load(open(f)) for f in fs_]
        pers_ue120[s] = {t: float(np.mean([r0[t]['mae'] for r0 in pj2]))
                       for t in ('frozen', 'frozen_cal', 'personal', 'personal_cal')}
if pers_ue120:
    pc = [v['personal_cal'] for v in pers_ue120.values()]
    M('persUwdCal', num(float(np.mean(pc)))); M('persUwdCalSd', num(float(np.std(pc))))
    M('persUwdFrozCal', num(float(np.mean([v['frozen_cal'] for v in pers_ue120.values()]))))
    print('pers-ue120 per-seed personal_cal:', [round(x, 2) for x in pc])
    # seed-ensemble of personalised models
    samp3, beats3 = [], []
    for dog in dogs:
        sts = []
        for s in (0, 1, 2, 3, 4):
            f = f'{D}/personal/{dog}_ue120_s{s}_stitched.npz'
            if os.path.exists(f):
                sts.append(np.load(f))
        if len(sts) < 3:
            continue
        for rid in sts[0].files:
            y = Z[f'{rid}_lvp'].astype(float)
            p = np.mean([s_[rid].astype(float) for s_ in sts], axis=0)
            k = int(2 * FS)
            g = float(np.clip((y[:k].std() + 1e-6) / (p[:k].std() + 1e-6), 0.33, 3.0))
            p = (p - p[:k].mean()) * g + y[:k].mean()
            samp3.append(np.stack([y, p]))
            pk = Z[f'{rid}_beats']
            yl, pl = lp30(y), lp30(p)
            for b in range(len(pk) - 1):
                s0, e0 = pk[b], pk[b + 1]
                if e0 - s0 < int(0.2 * FS) or e0 - s0 > int(1.5 * FS):
                    continue
                beats3.append(dict(animal=dog, interv=rid,
                                   sys_t=float(yl[s0:e0].max()), sys_p=float(pl[s0:e0].max()),
                                   dia_t=float(yl[s0:e0].min()), dia_p=float(pl[s0:e0].min()),
                                   dpmax_t=float(np.gradient(yl, 1 / FS)[s0:e0].max()),
                                   dpmax_p=float(np.gradient(pl, 1 / FS)[s0:e0].max()),
                                   dpmin_t=float(np.gradient(yl, 1 / FS)[s0:e0].min()),
                                   dpmin_p=float(np.gradient(pl, 1 / FS)[s0:e0].min())))
    if samp3:
        ay3 = np.concatenate(samp3, 1)
        M('persEnsCal', num(float(np.abs(ay3[0] - ay3[1]).mean())))
        M('persEnsR', num(float(np.corrcoef(ay3[0], ay3[1])[0, 1]), 3))
        ag3 = {k: agreement(beats3, f'{k}_t', f'{k}_p') for k in ('sys', 'dpmax')}
        M('cccSysPersEns', num(ag3['sys']['ccc'], 3))
        M('cccSysPersEnsLo', num(ag3['sys']['ccc_lo'], 3)); M('cccSysPersEnsHi', num(ag3['sys']['ccc_hi'], 3))
        M('cccDpmaxPersEns', num(ag3['dpmax']['ccc'], 3))
        M('cccDpmaxPersEnsLo', num(ag3['dpmax']['ccc_lo'], 3)); M('cccDpmaxPersEnsHi', num(ag3['dpmax']['ccc_hi'], 3))
        print('pers-ens cal mae=%.2f sysCCC=%.3f dpmaxCCC=%.3f' %
              (float(np.abs(ay3[0] - ay3[1]).mean()), ag3['sys']['ccc'], ag3['dpmax']['ccc']))
# adaptation-dose and finetune-epochs ablations (winner, seed 0)
for pat, nm in [(r'_ue120_s0_af0\.25\.json$', 'PersAfQ'), (r'_ue120_s0_af0\.5\.json$', 'PersAfH'),
                (r'_ue120_s0_ep10\.json$', 'PersEpTen')]:
    fs_ = [f for f in glob.glob(f'{D}/personal/*.json') if _re.search(pat, os.path.basename(f))]
    if len(fs_) >= 15:
        vals = [json.load(open(f))['personal_cal']['mae'] for f in fs_]
        M('mae' + nm, num(float(np.mean(vals))))
        print(nm, round(float(np.mean(vals)), 2), f'(n={len(fs_)})')
# capacity point width 2.0
if 'uw20_acc_s42' in summary:
    M('maeWtwo', num(summary['uw20_acc_s42']['mae_mean']))
    M('maeSdWtwo', num(summary['uw20_acc_s42']['mae_sd']))
# GBM probe
gj = f'{OUT}/cls_delta_gbm.json'
if os.path.exists(gj):
    g = json.load(open(gj))
    if 'both' in g:
        M('gbmBothBalAcc', num(g['both']['bal_acc'], 3))
        M('gbmBothRecAuroc', num(g['both'].get('rec_auroc_isch', 0), 3))
    if 'delta' in g:
        M('gbmDeltaBalAcc', num(g['delta']['bal_acc'], 3))
# LSTM seed variance
lseed = [summary[f'lstm_acc_s{s}']['mae_mean'] for s in (42, 43, 44) if f'lstm_acc_s{s}' in summary]
if len(lseed) == 3:
    M('maeLSTMSeedSd', num(float(np.std(lseed))))

xf = sorted(glob.glob(f'{D}/personal/*_ue120x_s0.json'))
if xf:
    xj = [json.load(open(f)) for f in xf]
    M('persXFrozCal', num(float(np.mean([r0['frozen_cal']['mae'] for r0 in xj]))))
    M('persXCal', num(float(np.mean([r0['personal_cal']['mae'] for r0 in xj]))))
    M('persXN', len(xj))

# aleatoric uncertainty from heteroscedastic runs (uht)
al_s, al_e = [], []
for d0 in dogs:
    st_f = f'{RUNS}/uht_acc_f{d0}_s42/stitched.npz'
    if not os.path.exists(st_f):
        continue
    st = np.load(st_f)
    for r in idx:
        if r['animal'] != d0 or r['rid'] not in st or r['rid'] + '_sigma' not in st:
            continue
        y = Z[f"{r['rid']}_lvp"].astype(float)
        al_e.append(np.abs(st[r['rid']] - y))
        al_s.append(st[r['rid'] + '_sigma'])
if al_s:
    from scipy.stats import spearmanr
    s_all = np.concatenate(al_s)[::20]
    e_all = np.concatenate(al_e)[::20]
    M('aleaSpearman', num(float(spearmanr(s_all, e_all).statistic), 2))
    print('aleatoric done')

open(f'{OUT}/numbers.tex', 'w').write('\n'.join(mac) + '\n')   # rewrite incl. v2 macros

# Appendix B: per-dog beat-level CCC (calibrated ensemble)
if cal:
    lines = [r'\begin{tabularx}{\textwidth}{lYYYY}', r'\toprule',
             r'\textbf{Dog} & \textbf{Beats} & \textbf{Sys.\ LVP CCC} & \textbf{dP/dt$_{max}$ CCC} & \textbf{Sys.\ LVP MAE}\\',
             r'\midrule']
    for d in dogs:
        bb = [b for b in cal['beats'] if b['animal'] == d]
        if len(bb) < 10:
            continue
        st = [b['sys_t'] for b in bb]; sp = [b['sys_p'] for b in bb]
        dt = [b['dpmax_t'] for b in bb]; dp = [b['dpmax_p'] for b in bb]
        lines.append('%s & %d & %.3f & %.3f & %.1f \\\\' %
                     (d, len(bb), ccc(st, sp), ccc(dt, dp),
                      float(np.mean(np.abs(np.array(sp) - np.array(st))))))
    lines += [r'\bottomrule', r'\end{tabularx}']
    open(f'{OUT}/table_perdog_ccc.tex', 'w').write('\n'.join(lines) + '\n')

# dataset table fragment
interv_order = ['baseline', 'rvp', 'crt', 'lbbb', 'lbbbloading', 'lbbbdob', 'dobutamine', 'ischemia', 'lbbbisc']
lines = [r'\begin{tabularx}{\textwidth}{lYYYYY}',
         r'\toprule',
         r'\textbf{Intervention} & \textbf{Recordings} & \textbf{Dogs} & \textbf{Duration (min)} & \textbf{Reference fiducials} & \textbf{Median HR (min$^{-1}$)}\\',
         r'\midrule']
for iv in interv_order:
    rs = [r for r in idx if r['interv'] == iv]
    if not rs:
        continue
    nd = len(set(r['animal'] for r in rs))
    dur = sum(float(r['dur_s']) for r in rs)
    nb = sum(int(r['n_beats']) for r in rs)
    hr = np.median([float(r['hr']) for r in rs])
    lines.append('%s & %d & %d & %.1f & %d & %.0f \\\\' % (iv, len(rs), nd, dur / 60, nb, hr))
lines += [r'\bottomrule', r'\end{tabularx}']
open(f'{OUT}/table_dataset.tex', 'w').write('\n'.join(lines) + '\n')

# per-dog appendix table
cols = [('unett_acc_s42', 'U-Net-T'), ('unet_acc_s42', 'U-Net'), ('lstm_acc_s42', 'LSTM'), ('ridge', 'Ridge')]
lines = [r'\begin{tabularx}{\textwidth}{lYYYYY}', r'\toprule',
         r'\textbf{Dog} & \textbf{Series} & ' + ' & '.join('\\textbf{%s}' % n for _, n in cols) + r'\\', r'\midrule']
for d in dogs:
    row = [d, d[:2]]
    for cfg, _ in cols:
        v = summary.get(cfg, {}).get('mae_per_dog', {}).get(d)
        row.append('%.1f' % v if v is not None else '--')
    lines.append(' & '.join(row) + r'\\')
lines += [r'\bottomrule', r'\end{tabularx}']
open(f'{OUT}/table_perdog.tex', 'w').write('\n'.join(lines) + '\n')

print('analysis done ->', OUT)
