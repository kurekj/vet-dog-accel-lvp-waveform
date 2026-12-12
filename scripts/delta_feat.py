"""Baseline-referenced change model (R1b exploration).

Question: with ONE invasive calibration per dog (its anchor baseline recording), can the
change of dP/dtmax and systolic LVP in the dog's other recordings be estimated from the
accelerometer, better than assuming no change?

Design fixed before looking at the results of this exploratory analysis (the main results were known):
  * input  : reference-free accelerometer features of a recording (no LVP-derived beat
             fiducials), expressed as log-ratio to the same features of the dog's anchor
             recording (amplitude is preserved: features come from the un-normalised signal)
  * target : log(index_rec / index_anchor) for dP/dtmax and systolic LVP (recording means
             over reference beats, same definition as analyze_r1.beat_rows)
  * models : (amp) one feature, log-ratio of total RMS;  (ridge) all features, alpha by
             inner leave-one-dog-out;  (gbr) gradient boosting, fixed hyper-parameters
  * CV     : leave-one-dog-out, one fold per dog; training pairs = all ordered within-dog pairs of
             the training dogs; test pairs = anchor -> every other recording of the test dog
  * null   : assume no change (log-ratio 0)
  * stats  : dog-cluster bootstrap (as analyze_r1.boot_dogs)
"""
import csv, json, sys, argparse
import numpy as np
from scipy.signal import butter, filtfilt, welch, sosfiltfilt
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

P = argparse.ArgumentParser()
P.add_argument('--out', default='./analysis_r1b')
P.add_argument('--B', type=int, default=2000)
P.add_argument('--exclude', default='', help='dogs removed from training and scoring (e.g. MV19,MV20)')
A = P.parse_args()
D = '.'
FS = 500.0
T0 = 2048        # first scored sample of every recording (same evaluation set as analyze_r1.py)
import os
os.makedirs(A.out, exist_ok=True)

idx = list(csv.DictReader(open(f'{D}/prep/index.csv')))
Z = np.load(f'{D}/prep/canine.npz')
META = {r['rid']: r for r in idx}
ANCH = json.load(open(f'{D}/prep/anchors.json'))
ALL = [r['rid'] for r in idx if r['animal'] not in set(A.exclude.split(','))]
EXC = set(A.exclude.split(',')) - {''}
SFX = '_excl' if EXC else ''
dogs = [d for d in sorted(set(r['animal'] for r in idx)) if d not in EXC]
BANDS = [(0.5, 3), (3, 8), (8, 15), (15, 30), (30, 60), (60, 120), (120, 240)]


def lp(x, fc, order=4):
    b, a = butter(order, fc / (FS / 2), 'low')
    return filtfilt(b, a, x)


def truth(rid, t0=T0):          # ANCHOR-FULL: t0=0 gives all cycles (recording used as reference)
    y = Z[f'{rid}_lvp'].astype(float); pk = Z[f'{rid}_beats']
    yl = lp(y, 30.0); dy = np.gradient(yl, 1 / FS)
    rows = []
    for b in range(len(pk) - 1):
        s, e = pk[b], pk[b + 1]
        if s < t0 or e - s < int(0.2 * FS) or e - s > int(1.5 * FS):
            continue
        rows.append((yl[s:e].max(), dy[s:e].max(), int(s)))
    return np.array(rows)


def hr_acc(mag_env):
    """heart period from the autocorrelation of the acceleration envelope (no reference)."""
    x = mag_env - mag_env.mean()
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    ac /= ac[0] + 1e-12
    lo, hi = int(0.25 * FS), min(int(1.5 * FS), n - 1)
    k = lo + int(np.argmax(ac[lo:hi]))
    return k / FS, float(ac[k])


def feats(acc):
    acc = acc.astype(float)
    f = {}
    tot = 0.0
    fr, px = welch(acc, fs=FS, nperseg=min(1024, acc.shape[1]), axis=1)
    psum = px.sum(0)
    for lo, hi in BANDS:
        m = (fr >= lo) & (fr < hi)
        f[f'bp_{lo}_{hi}'] = 0.5 * np.log(psum[m].sum() + 1e-18)
    for i, ax in enumerate('xyz'):
        f[f'rms_{ax}'] = np.log(acc[i].std() + 1e-12)
    f['rms'] = 0.5 * np.log((acc ** 2).sum(0).mean() + 1e-18)
    mag = np.sqrt((acc ** 2).sum(0))
    f['p90'] = np.log(np.percentile(mag, 90) + 1e-12)
    f['p995'] = np.log(np.percentile(mag, 99.5) + 1e-12)
    al = np.stack([lp(a, 60.0) for a in acc])
    jerk = np.sqrt((np.gradient(al, 1 / FS, axis=1) ** 2).sum(0))
    f['jerk_rms'] = np.log(jerk.std() + 1e-12)
    f['jerk_p99'] = np.log(np.percentile(jerk, 99) + 1e-12)
    sos = butter(2, 1.0 / (FS / 2), 'high', output='sos')
    vel = sosfiltfilt(sos, np.cumsum(acc, axis=1) / FS, axis=1)
    f['vel_rms'] = 0.5 * np.log((vel ** 2).sum(0).mean() + 1e-18)
    f['centroid'] = np.log((fr * psum).sum() / (psum.sum() + 1e-18))
    f['kurt'] = np.log(((mag - mag.mean()) ** 4).mean() / (mag.var() ** 2 + 1e-18))
    b, a = butter(2, [5 / (FS / 2), 40 / (FS / 2)], 'band')
    env = lp(np.sqrt((filtfilt(b, a, acc, axis=1) ** 2).sum(0)), 8.0, 2)
    T, acpk = hr_acc(env)
    f['period'] = np.log(T)
    f['acpk'] = acpk
    return f


F, TR, TRF = {}, {}, {}
for rid in ALL:
    F[rid] = feats(Z[f'{rid}_acc'])
    t = truth(rid)
    TR[rid] = dict(sys=float(t[:, 0].mean()), dp=float(t[:, 1].mean()), beats=t)
    t = truth(rid, 0)
    TRF[rid] = dict(sys=float(t[:, 0].mean()), dp=float(t[:, 1].mean()), beats=t)
FN = list(next(iter(F.values())).keys())
hr_true = {rid: 60.0 / np.median(np.diff(Z[f'{rid}_beats'])) * FS for rid in ALL}
hr_est = {rid: 60.0 / np.exp(F[rid]['period']) for rid in ALL}
e = np.array([hr_est[r] - hr_true[r] for r in ALL])
print('HR from acc: median |err| %.1f bpm, within 5 bpm: %.0f%%' % (np.median(np.abs(e)), 100 * np.mean(np.abs(e) < 5)))

recs_of = {d: [r for r in ALL if META[r]['animal'] == d] for d in dogs}


def pair(a, r):
    x = np.array([F[r][k] - F[a][k] for k in FN])
    return x, np.log(TR[r]['dp'] / TRF[a]['dp']), np.log(TR[r]['sys'] / TRF[a]['sys'])


def train_pairs(dl):
    X, Y1, Y2, G = [], [], [], []
    for d in dl:
        for a in recs_of[d]:
            for r in recs_of[d]:
                if a == r:
                    continue
                x, y1, y2 = pair(a, r)
                X.append(x); Y1.append(y1); Y2.append(y2); G.append(d)
    return np.array(X), np.array(Y1), np.array(Y2), np.array(G)


def test_pairs(d):
    a = ANCH[d]
    out = [(r,) + pair(a, r) for r in recs_of[d] if r != a]
    return a, out


ALPHAS = [0.1, 1, 10, 100, 1000]
IRMS = FN.index('rms')


def fit_predict(kind, Xtr, ytr, Gtr, Xte):
    if kind == 'amp':
        Xtr, Xte = Xtr[:, [IRMS]], Xte[:, [IRMS]]
        m = Ridge(alpha=1e-6, fit_intercept=False).fit(Xtr, ytr)
        return m.predict(Xte)
    if kind == 'ridge':
        sc = StandardScaler(with_mean=False).fit(Xtr)
        Xs, Xt = sc.transform(Xtr), sc.transform(Xte)
        best, ba = 1e18, ALPHAS[0]
        for al in ALPHAS:                              # inner leave-one-dog-out
            err = 0.0
            for g in np.unique(Gtr):
                m = Gtr != g
                p = Ridge(alpha=al, fit_intercept=False).fit(Xs[m], ytr[m]).predict(Xs[~m])
                err += np.abs(p - ytr[~m]).sum()
            if err < best:
                best, ba = err, al
        return Ridge(alpha=ba, fit_intercept=False).fit(Xs, ytr).predict(Xt)
    if kind == 'gbr':
        m = GradientBoostingRegressor(n_estimators=300, max_depth=2, learning_rate=0.03, subsample=0.8,
                                      loss='huber', random_state=0).fit(Xtr, ytr)
        return m.predict(Xte)
    raise ValueError(kind)


def ccc(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    mx, my = x.mean(), y.mean()
    return float(2 * ((x - mx) * (y - my)).mean() / (x.var() + y.var() + (mx - my) ** 2 + 1e-12))


def boot(an, fn, seed=0):
    an = np.asarray(an); uds = np.unique(an)
    where = {d: np.where(an == d)[0] for d in uds}
    rng = np.random.RandomState(seed); vals = []
    for _ in range(A.B):
        m = np.concatenate([where[d] for d in rng.choice(uds, len(uds), replace=True)])
        v = fn(m)
        if v is not None and np.isfinite(v):
            vals.append(v)
    return [round(float(np.percentile(vals, 2.5)), 6), round(float(np.percentile(vals, 97.5)), 6)]


KINDS = ['amp', 'ridge', 'gbr']
PRED = {k: {} for k in KINDS}
for d in dogs:
    tr = [x for x in dogs if x != d]
    Xtr, Y1, Y2, G = train_pairs(tr)
    a, te = test_pairs(d)
    if not te:
        continue
    Xte = np.array([t[1] for t in te])
    for k in KINDS:
        p1 = fit_predict(k, Xtr, Y1, G, Xte); p2 = fit_predict(k, Xtr, Y2, G, Xte)
        for (rid, _, y1, y2), a1, a2 in zip(te, p1, p2):
            PRED[k][rid] = (float(a1), float(a2))
PRED['null'] = {rid: (0.0, 0.0) for rid in PRED['amp']}

RIDS = sorted(PRED['amp'])
an = np.array([META[r]['animal'] for r in RIDS])
dp_a = np.array([TRF[ANCH[META[r]['animal']]]['dp'] for r in RIDS]); sy_a = np.array([TRF[ANCH[META[r]['animal']]]['sys'] for r in RIDS])
dp_t = np.array([TR[r]['dp'] for r in RIDS]); sy_t = np.array([TR[r]['sys'] for r in RIDS])
t_pct = 100 * (dp_t - dp_a) / dp_a; t_ds = sy_t - sy_a
S = {'n_recs': len(RIDS), 'n_dogs': int(len(set(an))), 'features': FN, 'excluded': sorted(EXC),
     'hr_abs_err_median': float(np.median(np.abs(e))), 'hr_within5_pct': float(100 * np.mean(np.abs(e) < 5))}


def stats(t, p, pn, zone):
    al = np.arange(len(t)); big = np.abs(t) >= zone

    def conc(m):
        mm = m[big[m]]
        return float(np.mean(np.sign(t[mm]) == np.sign(p[mm]))) if len(mm) else None
    r = lambda m: np.corrcoef(t[m], p[m])[0, 1] if p[m].std() > 0 else None
    dm = lambda m: float(np.abs(p[m] - t[m]).mean() - np.abs(pn[m] - t[m]).mean())
    dc = lambda m: ccc(t[m], p[m]) - ccc(t[m], pn[m])
    return dict(r=r(al), r_ci=boot(an, r), ccc=ccc(t, p), ccc_ci=boot(an, lambda m: ccc(t[m], p[m])),
                slope=float(np.polyfit(t, p, 1)[0]), mae=float(np.abs(p - t).mean()), mae_null=float(np.abs(pn - t).mean()),
                dmae=dm(al), dmae_ci=boot(an, dm), concordance=conc(al), dccc_vs_null=dc(al))


for k in KINDS:
    p1 = np.array([PRED[k][r][0] for r in RIDS]); p2 = np.array([PRED[k][r][1] for r in RIDS])
    p_pct = 100 * (np.exp(p1) - 1); p_ds = sy_a * (np.exp(p2) - 1)
    S[k] = dict(ddp_pct=stats(t_pct, p_pct, np.zeros_like(t_pct), 10.0), dsys=stats(t_ds, p_ds, np.zeros_like(t_ds), 5.0))
    # beat level: baseline-calibrated absolute index (anchor value x estimated ratio) vs no-change null
    bt, bp, bn, ba_, st, sp, sn = [], [], [], [], [], [], []
    for i, r in enumerate(RIDS):
        b = TR[r]['beats']
        bt += list(b[:, 1]); bp += [dp_a[i] * np.exp(p1[i])] * len(b); bn += [dp_a[i]] * len(b); ba_ += [an[i]] * len(b)
        st += list(b[:, 0]); sp += [sy_a[i] * np.exp(p2[i])] * len(b); sn += [sy_a[i]] * len(b)
    bt, bp, bn, st, sp, sn, ba_ = map(np.array, (bt, bp, bn, st, sp, sn, ba_))
    S[k]['beat'] = dict(
        dp_ccc=ccc(bt, bp), dp_ccc_ci=boot(ba_, lambda m: ccc(bt[m], bp[m])), sys_ccc_ci=boot(ba_, lambda m: ccc(st[m], sp[m])), dp_ccc_null=ccc(bt, bn), dp_dccc_ci=boot(ba_, lambda m: ccc(bt[m], bp[m]) - ccc(bt[m], bn[m])),
        dp_mae=float(np.abs(bp - bt).mean()), dp_mae_null=float(np.abs(bn - bt).mean()),
        dp_dmae_ci=boot(ba_, lambda m: float(np.abs(bp[m] - bt[m]).mean() - np.abs(bn[m] - bt[m]).mean())),
        sys_ccc=ccc(st, sp), sys_ccc_null=ccc(st, sn), sys_dccc_ci=boot(ba_, lambda m: ccc(st[m], sp[m]) - ccc(st[m], sn[m])),
        sys_mae=float(np.abs(sp - st).mean()), sys_mae_null=float(np.abs(sn - st).mean()),
        sys_dmae_ci=boot(ba_, lambda m: float(np.abs(sp[m] - st[m]).mean() - np.abs(sn[m] - st[m]).mean())))
    bs = {}
    for iv in sorted(set(META[r]['interv'] for r in RIDS)):
        m = np.array([META[r]['interv'] == iv for r in RIDS])
        bs[iv] = dict(n=int(m.sum()), dp_meas=float(t_pct[m].mean()), dp_est=float(p_pct[m].mean()),
                      sys_meas=float(t_ds[m].mean()), sys_est=float(p_ds[m].mean()))
    S[k]['by_state'] = bs
    d_ = S[k]['ddp_pct']; s_ = S[k]['dsys']; b_ = S[k]['beat']
    print(f'\n== {k} ==')
    print('  d dP/dtmax %%: r %.2f %s  slope %.2f  conc %.2f  MAE %.1f vs null %.1f  (diff %.1f, CI %s)' %
          (d_['r'], d_['r_ci'], d_['slope'], d_['concordance'], d_['mae'], d_['mae_null'], d_['dmae'], d_['dmae_ci']))
    print('  d sys mmHg  : r %.2f %s  slope %.2f  conc %.2f  MAE %.1f vs null %.1f  (diff %.1f, CI %s)' %
          (s_['r'], s_['r_ci'], s_['slope'], s_['concordance'], s_['mae'], s_['mae_null'], s_['dmae'], s_['dmae_ci']))
    print('  beat dP/dtmax CCC %.3f vs null %.3f (dCCC CI %s); MAE %.0f vs %.0f (CI %s)' %
          (b_['dp_ccc'], b_['dp_ccc_null'], b_['dp_dccc_ci'], b_['dp_mae'], b_['dp_mae_null'], b_['dp_dmae_ci']))
    print('  beat sys      CCC %.3f vs null %.3f (dCCC CI %s); MAE %.1f vs %.1f (CI %s)' %
          (b_['sys_ccc'], b_['sys_ccc_null'], b_['sys_dccc_ci'], b_['sys_mae'], b_['sys_mae_null'], b_['sys_dmae_ci']))
    for iv, v in bs.items():
        print('    %-12s n=%2d  dP/dt meas %+5.0f%% est %+5.0f%% | sys meas %+6.1f est %+6.1f' %
              (iv, v['n'], v['dp_meas'], v['dp_est'], v['sys_meas'], v['sys_est']))

json.dump(S, open(f'{A.out}/delta_feat_summary{SFX}.json', 'w'), indent=1)
with open(f'{A.out}/delta_feat_preds{SFX}.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['rid', 'animal', 'interv', 'ddp_pct_t', 'dsys_t'] + [f'{k}_{q}' for k in KINDS for q in ('ldp', 'lsys')])
    for i, r in enumerate(RIDS):
        w.writerow([r, an[i], META[r]['interv'], t_pct[i], t_ds[i]] + [PRED[k][r][j] for k in KINDS for j in (0, 1)])
print('\nsaved to', A.out)
