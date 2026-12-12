"""Two-stage estimator (R1b): waveform SHAPE from the U-Net of the main analysis, waveform SCALE
(offset and gain relative to the dog's baseline recording) from accelerometer amplitude features.

  shape : 5-seed ensemble of the selected U-Net (prefix ue120), standardised per recording with its
          OWN mean and SD (no reference involved)
  scale : gain  = SD_anchor * exp(g),  offset = mean_anchor + SD_anchor * o
          g = log(SD_rec / SD_anchor), o = (mean_rec - mean_anchor) / SD_anchor are regressed on the
          log-ratio of reference-free accelerometer features (recording vs anchor recording),
          leave-one-dog-out; the only invasive information is mean and SD of LVP in the ANCHOR recording
  null  : assume no change from the anchor recording (as analyze_r1.null_rows('base'))
Feature set, models and CV are those of delta_feat.py (fixed there before this script was written).
"""
import csv, json, os, argparse
import numpy as np
from scipy.signal import butter, filtfilt, welch, sosfiltfilt
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

P = argparse.ArgumentParser()
P.add_argument('--prefix', default='ue120')
P.add_argument('--out', default='./analysis_r1b')
P.add_argument('--B', type=int, default=2000)
P.add_argument('--exclude', default='')
A = P.parse_args()
D = '.'; FS = 500.0
T0 = 2048        # first scored sample of every recording (same evaluation set as analyze_r1.py)
os.makedirs(A.out, exist_ok=True)
idx = list(csv.DictReader(open(f'{D}/prep/index.csv')))
Z = np.load(f'{D}/prep/canine.npz')
META = {r['rid']: r for r in idx}
ANCH = json.load(open(f'{D}/prep/anchors.json'))
ALLDOGS = sorted(set(r['animal'] for r in idx))
EXC = set(A.exclude.split(',')) - {''}
ALL = [r['rid'] for r in idx]
BANDS = [(0.5, 3), (3, 8), (8, 15), (15, 30), (30, 60), (60, 120), (120, 240)]
SEEDS = [42, 43, 44, 45, 46]


def lp(x, fc, order=4):
    b, a = butter(order, fc / (FS / 2), 'low')
    return filtfilt(b, a, x)


def hr_acc(env):
    x = env - env.mean(); n = len(x)
    f = np.fft.rfft(x, 2 * n); ac = np.fft.irfft(f * np.conj(f))[:n]; ac /= ac[0] + 1e-12
    lo, hi = int(0.25 * FS), min(int(1.5 * FS), n - 1)
    k = lo + int(np.argmax(ac[lo:hi]))
    return k / FS, float(ac[k])


def feats(acc):
    acc = acc.astype(float); f = {}
    fr, px = welch(acc, fs=FS, nperseg=min(1024, acc.shape[1]), axis=1); psum = px.sum(0)
    for lo, hi in BANDS:
        m = (fr >= lo) & (fr < hi); f[f'bp_{lo}_{hi}'] = 0.5 * np.log(psum[m].sum() + 1e-18)
    for i, ax in enumerate('xyz'):
        f[f'rms_{ax}'] = np.log(acc[i].std() + 1e-12)
    f['rms'] = 0.5 * np.log((acc ** 2).sum(0).mean() + 1e-18)
    mag = np.sqrt((acc ** 2).sum(0))
    f['p90'] = np.log(np.percentile(mag, 90) + 1e-12); f['p995'] = np.log(np.percentile(mag, 99.5) + 1e-12)
    al = np.stack([lp(a, 60.0) for a in acc]); jerk = np.sqrt((np.gradient(al, 1 / FS, axis=1) ** 2).sum(0))
    f['jerk_rms'] = np.log(jerk.std() + 1e-12); f['jerk_p99'] = np.log(np.percentile(jerk, 99) + 1e-12)
    sos = butter(2, 1.0 / (FS / 2), 'high', output='sos')
    vel = sosfiltfilt(sos, np.cumsum(acc, axis=1) / FS, axis=1)
    f['vel_rms'] = 0.5 * np.log((vel ** 2).sum(0).mean() + 1e-18)
    f['centroid'] = np.log((fr * psum).sum() / (psum.sum() + 1e-18))
    f['kurt'] = np.log(((mag - mag.mean()) ** 4).mean() / (mag.var() ** 2 + 1e-18))
    b, a = butter(2, [5 / (FS / 2), 40 / (FS / 2)], 'band')
    env = lp(np.sqrt((filtfilt(b, a, acc, axis=1) ** 2).sum(0)), 8.0, 2)
    T, acpk = hr_acc(env); f['period'] = np.log(T); f['acpk'] = acpk
    return f


F = {rid: feats(Z[f'{rid}_acc']) for rid in ALL}
FN = list(next(iter(F.values())).keys())
MS = {rid: (float(Z[f'{rid}_lvp'].mean()), float(Z[f'{rid}_lvp'].std())) for rid in ALL}
recs_of = {d: [r for r in ALL if META[r]['animal'] == d] for d in ALLDOGS}

SH = {}                                   # standardised shape from the U-Net ensemble
for d in ALLDOGS:
    zs = [np.load(f'{D}/runs/{A.prefix}_acc_f{d}_s{s}/stitched.npz') for s in SEEDS]
    for rid in recs_of[d]:
        p = np.mean([z[rid] for z in zs], axis=0).astype(float)
        SH[rid] = (p - p.mean()) / (p.std() + 1e-9)


def pair(a, r):
    x = np.array([F[r][k] - F[a][k] for k in FN])
    return x, np.log(MS[r][1] / MS[a][1]), (MS[r][0] - MS[a][0]) / MS[a][1]


ALPHAS = [0.1, 1, 10, 100, 1000]


def fit_predict(kind, Xtr, ytr, Gtr, Xte):
    if kind == 'ridge':
        sc = StandardScaler(with_mean=False).fit(Xtr); Xs, Xt = sc.transform(Xtr), sc.transform(Xte)
        best, ba = 1e18, ALPHAS[0]
        for al in ALPHAS:
            err = 0.0
            for g in np.unique(Gtr):
                m = Gtr != g
                err += np.abs(Ridge(alpha=al, fit_intercept=False).fit(Xs[m], ytr[m]).predict(Xs[~m]) - ytr[~m]).sum()
            if err < best:
                best, ba = err, al
        return Ridge(alpha=ba, fit_intercept=False).fit(Xs, ytr).predict(Xt)
    return GradientBoostingRegressor(n_estimators=300, max_depth=2, learning_rate=0.03, subsample=0.8,
                                     loss='huber', random_state=0).fit(Xtr, ytr).predict(Xte)


def ccc(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float); mx, my = x.mean(), y.mean()
    return float(2 * ((x - mx) * (y - my)).mean() / (x.var() + y.var() + (mx - my) ** 2 + 1e-12))


def boot(an, fn, seed=0):
    an = np.asarray(an); uds = np.unique(an); where = {d: np.where(an == d)[0] for d in uds}
    rng = np.random.RandomState(seed); vals = []
    for _ in range(A.B):
        m = np.concatenate([where[d] for d in rng.choice(uds, len(uds), replace=True)])
        v = fn(m)
        if v is not None and np.isfinite(v):
            vals.append(v)
    return [round(float(np.percentile(vals, 2.5)), 6), round(float(np.percentile(vals, 97.5)), 6)]


def beat_rows(pred, rids, t0=T0):          # ANCHOR-FULL: t0=0 gives all cycles (recording used as reference)
    rows = []
    for rid in rids:
        y = Z[f'{rid}_lvp'].astype(float); pk = Z[f'{rid}_beats']
        yl, pl = lp(y, 30.0), lp(pred[rid], 30.0)
        dy, dp = np.gradient(yl, 1 / FS), np.gradient(pl, 1 / FS)
        for b in range(len(pk) - 1):
            s, e = pk[b], pk[b + 1]
            if s < t0 or e - s < int(0.2 * FS) or e - s > int(1.5 * FS):
                continue
            rows.append(dict(animal=META[rid]['animal'], rid=rid, interv=META[rid]['interv'],
                             sys_t=yl[s:e].max(), sys_p=pl[s:e].max(), dpmax_t=dy[s:e].max(), dpmax_p=dp[s:e].max()))
    return rows


SUM = dict(prefix=A.prefix, excluded=sorted(EXC), features=FN)
for kind in ('ridge', 'gbr', 'oracle', 'frozen'):
    PRED = {}
    for d in ALLDOGS:
        a = ANCH[d]; te = [r for r in recs_of[d] if r != a]
        if kind in ('ridge', 'gbr'):
            trd = [x for x in ALLDOGS if x != d and x not in EXC]
            X, Y1, Y2, G = [], [], [], []
            for td in trd:
                for a2 in recs_of[td]:
                    for r2 in recs_of[td]:
                        if a2 != r2:
                            x, y1, y2 = pair(a2, r2); X.append(x); Y1.append(y1); Y2.append(y2); G.append(td)
            X, Y1, Y2, G = map(np.array, (X, Y1, Y2, G))
            Xte = np.array([pair(a, r)[0] for r in te]) if te else np.zeros((0, len(FN)))
            g = fit_predict(kind, X, Y1, G, Xte) if te else []
            o = fit_predict(kind, X, Y2, G, Xte) if te else []
        elif kind == 'oracle':            # upper bound: true mean and SD of every recording (= per-recording calibration)
            g = [pair(a, r)[1] for r in te]; o = [pair(a, r)[2] for r in te]
        else:                             # shape network with the baseline mean and SD frozen (g = o = 0)
            g = [0.0] * len(te); o = [0.0] * len(te)
        PRED[a] = MS[a][0] + MS[a][1] * SH[a]
        for r, gi, oi in zip(te, g, o):
            PRED[r] = MS[a][0] + MS[a][1] * oi + MS[a][1] * np.exp(gi) * SH[r]
    dogs = [d for d in ALLDOGS if d not in EXC]
    rids = [r for d in dogs for r in recs_of[d]]
    na = [r for r in rids if r != ANCH[META[r]['animal']]]
    rows = beat_rows(PRED, rids)
    rm = {}
    for r in rows:
        rm.setdefault(r['rid'], []).append((r['sys_t'], r['sys_p'], r['dpmax_t'], r['dpmax_p']))
    rm = {k: np.mean(np.array(v), 0) for k, v in rm.items()}
    rmf = {}
    for r in beat_rows(PRED, sorted({ANCH[d] for d in dogs}), 0):
        rmf.setdefault(r['rid'], []).append((r['sys_t'], r['sys_p'], r['dpmax_t'], r['dpmax_p']))
    rmf = {k: np.mean(np.array(v), 0) for k, v in rmf.items()}
    nr = [r for r in rows if r['rid'] in set(na)]
    an = np.array([r['animal'] for r in nr])
    out = dict(wave_mae=float(np.concatenate([np.abs(PRED[r] - Z[f'{r}_lvp']) for r in na]).mean()))
    print(f'\n== shape:{A.prefix} + scale:{kind} ==  non-anchor recs {len(na)}, dogs {len(dogs)}, waveform MAE {out["wave_mae"]:.2f} mmHg')
    for ki, key in ((0, 'sys'), (2, 'dpmax')):
        t = np.array([r[f'{key}_t'] for r in nr]); p = np.array([r[f'{key}_p'] for r in nr])
        n = np.array([rmf[ANCH[r['animal']]][ki] for r in nr]); al = np.arange(len(t))
        dc = lambda m: ccc(t[m], p[m]) - ccc(t[m], n[m]); dm = lambda m: float(np.abs(p[m] - t[m]).mean() - np.abs(n[m] - t[m]).mean())
        out[f'beat_{key}'] = dict(ccc=ccc(t, p), ccc_ci=boot(an, lambda m: ccc(t[m], p[m])), ccc_null=ccc(t, n), dccc=dc(al), dccc_ci=boot(an, dc),
                                  mae=float(np.abs(p - t).mean()), mae_null=float(np.abs(n - t).mean()), dmae=dm(al), dmae_ci=boot(an, dm),
                                  slope=float(np.polyfit(t, p, 1)[0]), bias=float((p - t).mean()))
        b = out[f'beat_{key}']
        print('  beat %-5s CCC %.3f %s vs null %.3f (dCCC %.3f, CI %s) | MAE %.1f vs null %.1f (diff %.1f, CI %s) | slope %.2f' %
              (key, b['ccc'], b['ccc_ci'], b['ccc_null'], b['dccc'], b['dccc_ci'], b['mae'], b['mae_null'], b['dmae'], b['dmae_ci'], b['slope']))
    dl = []
    for rid in na:
        R, Aa = rm[rid], rmf[ANCH[META[rid]['animal']]]
        dl.append(dict(rid=rid, animal=META[rid]['animal'], interv=META[rid]['interv'], dsys_t=R[0] - Aa[0], dsys_p=R[1] - Aa[1],
                       ddp_t=100 * (R[2] - Aa[2]) / Aa[2], ddp_p=100 * (R[3] - Aa[3]) / Aa[3]))
    ad = np.array([d['animal'] for d in dl])
    for key, zone, lab in (('dsys', 5.0, 'd sys (mmHg)'), ('ddp', 10.0, 'd dP/dtmax (%)')):
        t = np.array([d[key + '_t'] for d in dl]); p = np.array([d[key + '_p'] for d in dl]); al = np.arange(len(t)); big = np.abs(t) >= zone
        r_ = lambda m: np.corrcoef(t[m], p[m])[0, 1] if p[m].std() > 0 else None
        dm = lambda m: float(np.abs(p[m] - t[m]).mean() - np.abs(t[m]).mean())
        st = dict(r=r_(al), r_ci=boot(ad, r_), slope=float(np.polyfit(t, p, 1)[0]), ccc=ccc(t, p),
                  concordance=float(np.mean(np.sign(t[big]) == np.sign(p[big]))), mae=float(np.abs(p - t).mean()),
                  mae_null=float(np.abs(t).mean()), dmae=dm(al), dmae_ci=boot(ad, dm))
        out[f'delta_{key}'] = st
        if st['r'] is not None:
            print('  %-15s r %.2f %s slope %.2f conc %.2f | MAE %.1f vs null %.1f (diff %.1f, CI %s)' %
                  (lab, st['r'], st['r_ci'], st['slope'], st['concordance'], st['mae'], st['mae_null'], st['dmae'], st['dmae_ci']))
    bs = {}
    for iv in ['baseline', 'rvp', 'crt', 'lbbb', 'lbbbloading', 'lbbbdob', 'dobutamine', 'ischemia', 'lbbbisc']:
        m = [d for d in dl if d['interv'] == iv]
        if m:
            bs[iv] = dict(n=len(m), dogs=len(set(d['animal'] for d in m)), **{k: float(np.mean([d[k] for d in m])) for k in ('dsys_t', 'dsys_p', 'ddp_t', 'ddp_p')})
            if kind in ('ridge', 'gbr'):
                print('    %-12s n=%2d  dP/dt meas %+5.0f%% est %+5.0f%% | sys meas %+6.1f est %+6.1f' % (iv, len(m), bs[iv]['ddp_t'], bs[iv]['ddp_p'], bs[iv]['dsys_t'], bs[iv]['dsys_p']))
    out['by_state'] = bs
    SUM[kind] = out
    if kind in ('ridge', 'gbr'):
        with open(f'{A.out}/hybrid_{A.prefix}_{kind}{"_excl" if EXC else ""}_delta.csv', 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(dl[0].keys())); w.writeheader(); w.writerows(dl)
json.dump(SUM, open(f'{A.out}/hybrid_{A.prefix}{"_excl" if EXC else ""}.json', 'w'), indent=1)
