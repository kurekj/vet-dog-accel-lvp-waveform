"""Evaluate anchor-relative runs (train_rel.py): one calibration per dog, no per-recording reference.

The stitched outputs of train_rel.py are already in mmHg (network output x SD_anchor + mean_anchor).
Scored on NON-anchor recordings with the definitions of analyze_r1.py (beat_rows, delta_stats,
assume-no-change null, dog-cluster bootstrap).  --compare adds another prefix evaluated with the
R1 'baseline, mean and SD, whole recording' calibration for a like-for-like comparison.
"""
import argparse, csv, json, os
import numpy as np
from scipy.signal import butter, filtfilt

P = argparse.ArgumentParser()
P.add_argument('--prefix', default='ue120r')
P.add_argument('--seeds', default='42,43,44,45,46')
P.add_argument('--out', default='./analysis_r1b')
P.add_argument('--B', type=int, default=2000)
P.add_argument('--exclude', default='', help='dogs left out of scoring (e.g. MV19,MV20)')
A = P.parse_args()
D = '.'; FS = 500.0
T0 = 2048        # first scored sample of every recording (same evaluation set as analyze_r1.py)
os.makedirs(A.out, exist_ok=True)
idx = list(csv.DictReader(open(f'{D}/prep/index.csv')))
Z = np.load(f'{D}/prep/canine.npz')
META = {r['rid']: r for r in idx}
ANCH = json.load(open(f'{D}/prep/anchors.json'))
EXC = set(A.exclude.split(',')) - {''}
dogs = [d for d in sorted(set(r['animal'] for r in idx)) if d not in EXC]
ALL = [r['rid'] for r in idx if r['animal'] in dogs]
NONANCH = [r for r in ALL if r != ANCH[META[r]['animal']]]
seeds = [int(s) for s in A.seeds.split(',')]


def lp30(x):
    b, a = butter(4, 30.0 / (FS / 2), 'low')
    return filtfilt(b, a, x)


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
    return [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)]


PR = {}
for d in dogs:
    zs = [np.load(f'{D}/runs/{A.prefix}_acc_f{d}_s{s}/stitched.npz') for s in seeds]
    for rid in [r for r in ALL if META[r]['animal'] == d]:
        PR[rid] = np.mean([z[rid] for z in zs], axis=0).astype(float)


def beat_rows(rids, t0=T0):          # ANCHOR-FULL: t0=0 gives all cycles (recording used as reference)
    rows = []
    for rid in rids:
        y = Z[f'{rid}_lvp'].astype(float); pk = Z[f'{rid}_beats']
        yl, pl = lp30(y), lp30(PR[rid])
        dy, dp = np.gradient(yl, 1 / FS), np.gradient(pl, 1 / FS)
        for b in range(len(pk) - 1):
            s, e = pk[b], pk[b + 1]
            if s < t0 or e - s < int(0.2 * FS) or e - s > int(1.5 * FS):
                continue
            rows.append(dict(animal=META[rid]['animal'], rid=rid, interv=META[rid]['interv'], beat=b,
                             sys_t=yl[s:e].max(), sys_p=pl[s:e].max(), dpmax_t=dy[s:e].max(), dpmax_p=dp[s:e].max()))
    return rows


rows = beat_rows(ALL)
by = {}
for r in rows:
    by.setdefault(r['rid'], []).append(r)
RM = {rid: {k: float(np.mean([b[k] for b in v])) for k in ('sys_t', 'sys_p', 'dpmax_t', 'dpmax_p')} for rid, v in by.items()}
byf = {}
for r in beat_rows(sorted({ANCH[META[r]['animal']] for r in ALL}), 0):
    byf.setdefault(r['rid'], []).append(r)
RMF = {rid: {k: float(np.mean([b[k] for b in v])) for k in ('sys_t', 'sys_p', 'dpmax_t', 'dpmax_p')} for rid, v in byf.items()}
S = dict(prefix=A.prefix, seeds=seeds, n_dogs=len(dogs), n_nonanchor=len(NONANCH), excluded=sorted(EXC))

# ---- waveform
mae_w = np.concatenate([np.abs(PR[r] - Z[f'{r}_lvp']) for r in NONANCH]).mean()
mae_n = np.concatenate([np.abs(Z[f"{ANCH[META[r]['animal']]}_lvp"].mean() - Z[f'{r}_lvp']) for r in NONANCH]).mean()
S['wave_mae'] = float(mae_w)
print(f'[{A.prefix}] non-anchor recordings {len(NONANCH)}, dogs {len(dogs)};  waveform MAE {mae_w:.2f} mmHg')

# ---- beat level, baseline-calibrated vs assume-no-change
na = [r for r in rows if r['rid'] in set(NONANCH)]
an = np.array([r['animal'] for r in na])
for key, unit in (('sys', 'mmHg'), ('dpmax', 'mmHg/s')):
    t = np.array([r[f'{key}_t'] for r in na]); p = np.array([r[f'{key}_p'] for r in na])
    n = np.array([RMF[ANCH[r['animal']]][f'{key}_t'] for r in na])
    dc = lambda m: ccc(t[m], p[m]) - ccc(t[m], n[m])
    dm = lambda m: float(np.abs(p[m] - t[m]).mean() - np.abs(n[m] - t[m]).mean())
    al = np.arange(len(t))
    S[f'beat_{key}'] = dict(n=len(t), ccc=ccc(t, p), ccc_ci=boot(an, lambda m: ccc(t[m], p[m])), ccc_null=ccc(t, n),
                            dccc=dc(al), dccc_ci=boot(an, dc), mae=float(np.abs(p - t).mean()), mae_null=float(np.abs(n - t).mean()),
                            dmae=dm(al), dmae_ci=boot(an, dm), bias=float((p - t).mean()), slope=float(np.polyfit(t, p, 1)[0]))
    b = S[f'beat_{key}']
    print('  beat %-5s CCC %.3f %s vs null %.3f  (dCCC %.3f, CI %s) | MAE %.1f vs null %.1f (diff %.1f, CI %s) | slope %.2f' %
          (key, b['ccc'], b['ccc_ci'], b['ccc_null'], b['dccc'], b['dccc_ci'], b['mae'], b['mae_null'], b['dmae'], b['dmae_ci'], b['slope']))

# ---- change from baseline, recording level
dl = []
for rid in NONANCH:
    R, Aa = RM[rid], RMF[ANCH[META[rid]['animal']]]
    dl.append(dict(rid=rid, animal=META[rid]['animal'], interv=META[rid]['interv'],
                   dsys_t=R['sys_t'] - Aa['sys_t'], dsys_p=R['sys_p'] - Aa['sys_t'],
                   dsys_pp=R['sys_p'] - Aa['sys_p'],
                   ddp_t=100 * (R['dpmax_t'] - Aa['dpmax_t']) / Aa['dpmax_t'],
                   ddp_p=100 * (R['dpmax_p'] - Aa['dpmax_t']) / Aa['dpmax_t'],
                   ddp_pp=100 * (R['dpmax_p'] - Aa['dpmax_p']) / Aa['dpmax_p']))
and_ = np.array([d['animal'] for d in dl])
# two definitions of the estimated change: *_p  = estimate minus MEASURED baseline (what a user would compute after calibration);
#                                          *_pp = estimate minus ESTIMATED baseline (definition of analyze_r1.deltas_population)
for key, zone, lab in (('dsys', 5.0, 'd sys (mmHg)'), ('ddp', 10.0, 'd dP/dtmax (%)')):
    for suf in ('_pp', '_p'):
        t = np.array([d[key + '_t'] for d in dl]); p = np.array([d[key + suf] for d in dl])
        big = np.abs(t) >= zone; al = np.arange(len(t))
        r_ = lambda m: np.corrcoef(t[m], p[m])[0, 1]
        dm = lambda m: float(np.abs(p[m] - t[m]).mean() - np.abs(t[m]).mean())
        st = dict(r=float(r_(al)), r_ci=boot(and_, r_), slope=float(np.polyfit(t, p, 1)[0]), ccc=ccc(t, p),
                  concordance=float(np.mean(np.sign(t[big]) == np.sign(p[big]))), mae=float(np.abs(p - t).mean()),
                  mae_null=float(np.abs(t).mean()), dmae=dm(al), dmae_ci=boot(and_, dm))
        S[f'delta_{key}{suf}'] = st
        print('  %-15s [%s] r %.2f %s slope %.2f conc %.2f | MAE %.1f vs null %.1f (diff %.1f, CI %s)' %
              (lab, 'est-est' if suf == '_pp' else 'est-meas', st['r'], st['r_ci'], st['slope'], st['concordance'], st['mae'], st['mae_null'], st['dmae'], st['dmae_ci']))
bs = {}
for iv in ['baseline', 'rvp', 'crt', 'lbbb', 'lbbbloading', 'lbbbdob', 'dobutamine', 'ischemia', 'lbbbisc']:
    m = [d for d in dl if d['interv'] == iv]
    if not m:
        continue
    bs[iv] = dict(n=len(m), dogs=len(set(d['animal'] for d in m)), **{k: float(np.mean([d[k] for d in m])) for k in ('dsys_t', 'dsys_pp', 'ddp_t', 'ddp_pp')})
    print('    %-12s n=%2d  dP/dt meas %+5.0f%% est %+5.0f%% | sys meas %+6.1f est %+6.1f' %
          (iv, len(m), bs[iv]['ddp_t'], bs[iv]['ddp_pp'], bs[iv]['dsys_t'], bs[iv]['dsys_pp']))
S['by_state'] = bs
sfx = ('_excl' if EXC else '')
json.dump(S, open(f'{A.out}/rel_{A.prefix}{sfx}.json', 'w'), indent=1)
with open(f'{A.out}/rel_{A.prefix}{sfx}_delta.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(dl[0].keys())); w.writeheader(); w.writerows(dl)
