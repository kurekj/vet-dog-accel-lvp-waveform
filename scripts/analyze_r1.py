"""Revision (R1) analyses requested by the reviewers.  CPU only; run on the training machine:
    venv/bin/python analyze_r1.py
Reads the existing LODO predictions (runs/*/stitched.npz, personal/*_stitched.npz), the
streaming predictions written by eval_stream.py and writes everything to analysis_r1/:
  r1_summary.json   every number used in the revised manuscript / response letter
  table_*.tex       LaTeX table bodies
  figs/*.pdf|png    new / relabelled figures
  beats_*.csv       beat tables of the key tiers

Analyses
  A. calibration tiers incl. ONCE-PER-DOG baseline calibration (Reviewer 1, Reviewer 3.1)
  B. estimated vs measured CHANGES FROM BASELINE per intervention (Reviewer 1)
  C. real-time compatibility: causal preprocessing, streaming inference, causal smoothing,
     beats detected from the ESTIMATED waveform (Reviewer 3.2, 3.3)
  D. ischaemia probe restricted to the MK series (Reviewer 1)
  E. dP/dt_max range compression, timing of the dP/dt_max fiducial, within-recording
     variability, relabelled saliency figure (Reviewer 1)
"""
import csv, glob, json, os, re, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, lfilter, lfilter_zi, find_peaks

D = '.'
RUNS = f'{D}/runs'
OUT = f'{D}/analysis_r1'
FIG = f'{OUT}/figs'
os.makedirs(FIG, exist_ok=True)
FS = 500.0
K2 = int(2 * FS)
T0 = 2048                   # first scored sample of every recording (one evaluation set for all results)
WIN = 2048                  # network window; start-up period of streaming inference
SEEDS = (42, 43, 44, 45, 46)
B = 2000

idx = list(csv.DictReader(open(f'{D}/prep/index.csv')))
Z = np.load(f'{D}/prep/canine.npz')
dogs = sorted(set(r['animal'] for r in idx))
META = {r['rid']: r for r in idx}
ANCH = json.load(open(f'{D}/prep/anchors.json'))
ALL = [r['rid'] for r in idx]
NONANCH = [rid for rid in ALL if rid != ANCH[META[rid]['animal']]]
IV = ['baseline', 'rvp', 'crt', 'lbbb', 'lbbbloading', 'lbbbdob', 'dobutamine', 'ischemia', 'lbbbisc']
ISCH = {'ischemia', 'lbbbisc'}

plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.dpi': 200, 'savefig.bbox': 'tight'})
S = {}                      # summary


def lp30(x, causal=False):
    b, a = butter(4, 30.0 / (FS / 2), 'low')
    if causal:                               # forward only, started in steady state
        return lfilter(b, a, x, zi=lfilter_zi(b, a) * x[0])[0]
    return filtfilt(b, a, x)


def ccc(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    mx, my = x.mean(), y.mean()
    cov = ((x - mx) * (y - my)).mean()
    return float(2 * cov / (x.var() + y.var() + (mx - my) ** 2 + 1e-12))


def boot_dogs(an, fn, seed=0):
    """dog-cluster bootstrap percentile CI of fn(index_array)."""
    an = np.asarray(an)
    uds = np.unique(an)
    where = {d: np.where(an == d)[0] for d in uds}
    rng = np.random.RandomState(seed)
    vals = []
    for _ in range(B):
        m = np.concatenate([where[d] for d in rng.choice(uds, len(uds), replace=True)])
        v = fn(m)
        if v is not None and np.isfinite(v):
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def agreement(rows, key, ci=True):
    t = np.array([r[f'{key}_t'] for r in rows]); p = np.array([r[f'{key}_p'] for r in rows])
    an = np.array([r['animal'] for r in rows])
    d = p - t
    st = dict(n=int(len(t)), bias=float(d.mean()), loa_lo=float(d.mean() - 1.96 * d.std()),
              loa_hi=float(d.mean() + 1.96 * d.std()), mae=float(np.abs(d).mean()),
              r=float(np.corrcoef(t, p)[0, 1]), ccc=ccc(t, p))
    if ci:
        st['ccc_ci'] = boot_dogs(an, lambda m: ccc(t[m], p[m]))
    return st


# ---------------------------------------------------------------- predictions
def ens_overlap(prefix):
    """seed-ensemble of the standard overlap-averaged stitched predictions."""
    preds, nmin = {}, 99
    for dog in dogs:
        sts = [np.load(f'{RUNS}/{prefix}_acc_f{dog}_s{s}/stitched.npz') for s in SEEDS
               if os.path.exists(f'{RUNS}/{prefix}_acc_f{dog}_s{s}/metrics.json')]
        if not sts:
            return None, 0
        nmin = min(nmin, len(sts))
        for r in idx:
            if r['animal'] == dog:
                preds[r['rid']] = np.mean([s[r['rid']].astype(float) for s in sts], axis=0)
    return preds, nmin


def stream_preds(prefix, key):
    f = f'{OUT}/stream_{prefix}.npz'
    if not os.path.exists(f):
        return None
    z = np.load(f)
    if any(f'{rid}_{key}' not in z for rid in ALL):
        return None
    return {rid: z[f'{rid}_{key}'].astype(float) for rid in ALL}


# ---------------------------------------------------------------- calibration
def cal_ab(y, p, mode):
    """affine map p -> a*p+b from a reference segment y and the estimate p on it."""
    if mode == 'meansd':
        a = float(np.clip((y.std() + 1e-6) / (p.std() + 1e-6), 0.33, 3.0))
        return a, float(y.mean() - a * p.mean())
    if mode == 'offset':
        return 1.0, float(y.mean() - p.mean())
    if mode == 'sys1':                     # ONE number: systolic (peak) pressure
        return 1.0, float(y.max() - p.max())
    if mode == 'sysdia':                   # TWO numbers: peak and minimum pressure
        a = float(np.clip((y.max() - y.min() + 1e-6) / (p.max() - p.min() + 1e-6), 0.33, 3.0))
        return a, float(y.max() - a * p.max())
    raise ValueError(mode)


def calibrate(preds, scheme, causal=False):
    """scheme: none | rec_<mode> (first 2 s of every recording) |
       base_<mode>_full / base_<mode>_2s (anchor = first baseline recording of the dog,
       parameters then frozen for all other recordings of that dog)."""
    if scheme == 'none':
        return dict(preds), {}
    out, par = {}, {}
    where, mode = scheme.split('_')[0], scheme.split('_')[1]
    seg = scheme.split('_')[2] if where == 'base' else '2s'
    peak = mode in ('sys1', 'sysdia')       # peak-based modes use the 30 Hz smoothed traces

    def ab(rid):
        y = Z[f'{rid}_lvp'].astype(float); p = preds[rid]
        if seg == '2s':                      # prefix only: nothing after 2 s is touched
            y, p = y[:K2], p[:K2]
        if peak:
            y, p = lp30(y), lp30(p, causal)
        return cal_ab(y, p, mode)
    for rid in preds:
        src = rid if where == 'rec' else ANCH[META[rid]['animal']]
        if src not in par:
            par[src] = ab(src)
        a, b = par[src]
        out[rid] = a * preds[rid] + b
    return out, par


# ---------------------------------------------------------------- beats
def beat_rows(pc, rids, causal=False, t0=None):
    """indices per REFERENCE beat (fiducials from the measured LVP).  ANCHOR-FULL: t0=0 gives all cycles."""
    t0 = T0 if t0 is None else t0
    rows = []
    for rid in rids:
        y = Z[f'{rid}_lvp'].astype(float); pk = Z[f'{rid}_beats']
        yl, pl = lp30(y), lp30(pc[rid], causal)
        dy, dp = np.gradient(yl, 1 / FS), np.gradient(pl, 1 / FS)
        for b in range(len(pk) - 1):
            s, e = pk[b], pk[b + 1]
            if s < t0 or e - s < int(0.2 * FS) or e - s > int(1.5 * FS):
                continue
            rows.append(dict(animal=META[rid]['animal'], rid=rid, interv=META[rid]['interv'], beat=b, pos=int(s),
                             sys_t=float(yl[s:e].max()), sys_p=float(pl[s:e].max()),
                             dia_t=float(yl[s:e].min()), dia_p=float(pl[s:e].min()),
                             dpmax_t=float(dy[s:e].max()), dpmax_p=float(dp[s:e].max()),
                             dpmin_t=float(dy[s:e].min()), dpmin_p=float(dp[s:e].min())))
    return rows


def detect_causal(dp, floor=100.0):
    """Causal beat detector on a dP/dt trace: a local maximum is accepted when it exceeds
    max(0.3 x the largest dP/dt of the preceding 3 s, floor) and lies >= 0.25 s after the
    previously accepted fiducial; a higher maximum within 60 ms replaces the last one."""
    n = len(dp); w = int(3 * FS)
    pad = np.concatenate([np.full(w - 1, -np.inf), dp])
    tmax = np.lib.stride_tricks.sliding_window_view(pad, w).max(1)     # trailing maximum
    cand, _ = find_peaks(dp)
    acc = []
    for c in cand:
        if dp[c] < max(0.3 * tmax[c], floor):
            continue
        if acc and c - acc[-1] < int(0.06 * FS):
            if dp[c] > dp[acc[-1]]:
                acc[-1] = c
            continue
        if acc and c - acc[-1] < int(0.25 * FS):
            continue
        acc.append(c)
    return np.array(acc, dtype=int)


def beat_rows_detected(pc, rids, causal=True, tol=0.1, t0=0):
    """Indices per beat DETECTED IN THE ESTIMATE (no reference signal used for segmentation).
    Only fiducials at or after sample t0 (detected and reference alike) enter any statistic.
    Returns (rows, stats, est_rows):
      est_rows - every detected cycle with its estimated indices (what a monitor would show);
      rows     - detected cycles paired with reference cycles for scoring; a pair is formed
                 only if BOTH bounding fiducials of the cycle are matched within +-tol.  Each row
                 also carries the estimate's indices under REFERENCE segmentation of the same
                 cycle (*_r) so that both segmentations can be compared on identical cycles."""
    rows = []; est_rows = []; nref = ndet = nmatch = 0; lag = []; hr = []
    ok = lambda u, v: int(0.2 * FS) <= v - u <= int(1.5 * FS)
    for rid in rids:
        y = Z[f'{rid}_lvp'].astype(float)
        yl, pl = lp30(y), lp30(pc[rid], causal)
        dy, dp = np.gradient(yl, 1 / FS), np.gradient(pl, 1 / FS)
        det = detect_causal(dp)
        pk = Z[f'{rid}_beats']
        pk = pk[pk >= t0]; det = det[det >= t0]
        nref += len(pk); ndet += len(det)
        if len(det) > 3 and len(pk) > 3:
            hr.append((60 * FS / np.median(np.diff(pk)), 60 * FS / np.median(np.diff(det))))
        for i in range(len(det) - 1):
            if ok(det[i], det[i + 1]):
                est_rows.append(dict(animal=META[rid]['animal'], rid=rid, interv=META[rid]['interv'], pos=int(det[i]),
                                     sys_p=float(pl[det[i]:det[i + 1]].max()), dpmax_p=float(dp[det[i]:det[i + 1]].max())))
        match = {}; used = set()
        for b in range(len(pk)):
            if len(det) == 0:
                break
            i = int(np.argmin(np.abs(det - pk[b])))
            if abs(det[i] - pk[b]) > tol * FS or i in used:
                continue
            used.add(i); match[b] = i; nmatch += 1; lag.append((det[i] - pk[b]) / FS * 1000)
        for b, i in match.items():
            if match.get(b + 1) != i + 1:        # both ends of the cycle must be paired
                continue
            s, e = pk[b], pk[b + 1]; s2, e2 = det[i], det[i + 1]
            if not (ok(s, e) and ok(s2, e2)):
                continue
            rows.append(dict(animal=META[rid]['animal'], rid=rid, interv=META[rid]['interv'], beat=int(s), pos=int(s),
                             sys_t=float(yl[s:e].max()), sys_p=float(pl[s2:e2].max()), sys_r=float(pl[s:e].max()),
                             dia_t=float(yl[s:e].min()), dia_p=float(pl[s2:e2].min()),
                             dpmax_t=float(dy[s:e].max()), dpmax_p=float(dp[s2:e2].max()), dpmax_r=float(dp[s:e].max()),
                             dpmin_t=float(dy[s:e].min()), dpmin_p=float(dp[s2:e2].min())))
    hr = np.array(hr)
    det_stats = dict(n_ref=int(nref), n_det=int(ndet), n_match=int(nmatch),
                     sens=float(nmatch / max(nref, 1)), ppv=float(nmatch / max(ndet, 1)),
                     lag_med_ms=float(np.median(lag)), lag_iqr_ms=[float(np.percentile(lag, 25)), float(np.percentile(lag, 75))],
                     lag_abs_p95_ms=float(np.percentile(np.abs(lag), 95)),
                     hr_mae=float(np.abs(hr[:, 0] - hr[:, 1]).mean()), hr_ccc=ccc(hr[:, 0], hr[:, 1]), hr_n=int(len(hr)),
                     n_scored=len(rows), n_est_cycles=len(est_rows),
                     ccc_sys_refseg_same=ccc([r['sys_t'] for r in rows], [r['sys_r'] for r in rows]),
                     ccc_dpmax_refseg_same=ccc([r['dpmax_t'] for r in rows], [r['dpmax_r'] for r in rows]))
    return rows, det_stats, est_rows


def wave(pc, rids, k0=0):
    k0 = max(k0, T0)
    ay = np.concatenate([np.stack([Z[f'{rid}_lvp'].astype(float)[k0:], pc[rid][k0:]]) for rid in rids], 1)
    per = {}
    for rid in rids:
        per.setdefault(META[rid]['animal'], []).append(np.abs(Z[f'{rid}_lvp'].astype(float) - pc[rid])[k0:])
    pd_ = [float(np.concatenate(v).mean()) for v in per.values()]
    return dict(mae=float(np.abs(ay[0] - ay[1]).mean()), r=float(np.corrcoef(ay[0], ay[1])[0, 1]),
                mae_dog_mean=float(np.mean(pd_)), mae_dog_sd=float(np.std(pd_)), n_recs=len(rids))


def tier(preds, scheme, rids, causal=False, detected=False, ci=True, keep=False, skip_cal=False, t0=0):
    """skip_cal: exclude the 2 s calibration window of every recording from the evaluation and
                 keep only recordings for which the prefix null predictor is defined (OKREC).
       t0      : exclude everything before sample t0 (start-up of streaming inference)."""
    pc, par = calibrate(preds, scheme, causal)
    k0 = max(K2 if skip_cal else 0, t0, T0)
    res = wave(pc, rids, k0)
    if detected:
        rows, ds, _ = beat_rows_detected(pc, rids, causal, t0=k0)
        res['detect'] = ds
    else:
        rows = beat_rows(pc, rids, causal)
    if k0:
        rows = [r for r in rows if r['pos'] >= k0]
    if skip_cal:
        rows = [r for r in rows if r['rid'] in OKREC]
    res['n_beats'] = len(rows)
    for k in ('sys', 'dia', 'dpmax', 'dpmin'):
        res[k] = agreement(rows, k, ci=ci and k in ('sys', 'dpmax'))
    if keep:
        res['_rows'] = rows; res['_pc'] = pc; res['_par'] = par
    return res


def strip(d):
    return {k: v for k, v in d.items() if not k.startswith('_')}


def save_rows(rows, name):
    with open(f'{OUT}/{name}', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def f1(x): return '%.1f' % x
def f2(x): return '%.2f' % x
def f3(x): return '%.3f' % x
def f0(x): return '%.0f' % x


# =====================================================================================
# A. calibration tiers (population ensemble, original pipeline)
# =====================================================================================
P0, n0 = ens_overlap('ue120')
assert P0 is not None
REF = {rid: Z[f'{rid}_lvp'].astype(float) for rid in ALL}
ref_rows = beat_rows(REF, ALL)
by_rec = {}
for b in ref_rows:
    by_rec.setdefault(b['rid'], []).append(b)
# a recording that serves as REFERENCE (anchor, baseline) contributes all its cycles; T0 limits scored cycles only
ref_rows_full = beat_rows(REF, ALL, t0=0)
by_rec_full = {}
for b in ref_rows_full:
    by_rec_full.setdefault(b['rid'], []).append(b)
AREC = sorted({ANCH[META[r]['animal']] for r in ALL})
# reference indices measured STRICTLY within the first 2 s of a recording: the trace is cut at
# 2 s before filtering and only cycles that end before 2 s are used.
PREFIX = {}
for rid in ALL:
    yl = lp30(REF[rid][:K2]); dy = np.gradient(yl, 1 / FS)
    # fiducials re-detected on the isolated prefix with the rule of prep.py (threshold from the prefix)
    pk, _ = find_peaks(dy, height=max(0.3 * np.percentile(dy, 98), 100.0), distance=int(0.25 * FS))
    vals = [(yl[s:e].max(), yl[s:e].min(), dy[s:e].max(), dy[s:e].min())
            for s, e in zip(pk[:-1], pk[1:]) if int(0.2 * FS) <= e - s <= int(1.5 * FS)]
    if vals:
        PREFIX[rid] = np.mean(np.array(vals), axis=0)
OKREC = set(PREFIX)
S['n_prefix_recs'] = len(OKREC)
S['eval_t0_s'] = T0 / FS; S['n_eval_beats_all'] = len(ref_rows); S['n_eval_beats_nonanchor'] = len([b for b in ref_rows if b['rid'] in NONANCH])
S['n_recs'] = len(ALL); S['n_dogs'] = len(dogs)
S['anchor_cycles'] = {a: len(by_rec_full.get(a, [])) for a in AREC}; S['n_anchor_cycles'] = int(sum(S['anchor_cycles'].values()))
print('recordings with >=1 complete reference cycle in the first 2 s:', len(OKREC), 'of', len(ALL), flush=True)
S['ens_seeds'] = n0
print('population ensemble seeds:', n0, flush=True)

T = {}
T['all_none'] = tier(P0, 'none', ALL)
T['all_rec_meansd'] = tier(P0, 'rec_meansd', ALL, keep=True)          # = submitted headline
T['all_rec_offset'] = tier(P0, 'rec_offset', ALL)
T['all_rec_sys1'] = tier(P0, 'rec_sys1', ALL)
T['all_rec_sysdia'] = tier(P0, 'rec_sysdia', ALL)
for sch in ['none', 'base_meansd_2s', 'base_meansd_full', 'base_offset_full', 'base_sysdia_full',
            'base_sysdia_2s', 'rec_meansd', 'rec_sys1', 'rec_sysdia']:
    T['na_' + sch] = tier(P0, sch, NONANCH, keep=(sch == 'base_meansd_full'))
    print('tier', sch, 'mae %.2f sysCCC %.3f dpCCC %.3f' % (T['na_' + sch]['mae'], T['na_' + sch]['sys']['ccc'], T['na_' + sch]['dpmax']['ccc']), flush=True)
save_rows(T['na_base_meansd_full']['_rows'], 'beats_baselinecal.csv')
save_rows(T['all_rec_meansd']['_rows'], 'beats_reccal.csv')

# --- evaluation that excludes the calibration window, and reference-only null models ---
for sch in ['rec_meansd', 'rec_sysdia', 'rec_sys1', 'rec_offset']:
    T['all_' + sch + '_post'] = tier(P0, sch, ALL, skip_cal=True)
    T['na_' + sch + '_post'] = tier(P0, sch, NONANCH, skip_cal=True)
T['all_none_post'] = tier(P0, 'none', ALL, skip_cal=True)


def null_rows(mode, rids):
    """Reference-only predictors that ignore the accelerometer.
    rec : the indices measured within the first 2 s of a recording (PREFIX; nothing after
          2 s is used) are carried forward to all beats starting after 2 s.
    base: the indices measured in the dog's baseline (anchor) recording are carried
          forward to every beat of its other recordings (assume-no-change)."""
    out = []
    for rid in rids:
        bb = by_rec.get(rid, [])
        if mode == 'rec':
            if rid not in PREFIX:
                continue
            vals = dict(zip(('sys', 'dia', 'dpmax', 'dpmin'), PREFIX[rid]))
            ev = [b for b in bb if b['pos'] >= K2]
        else:
            calb = by_rec_full.get(ANCH[META[rid]['animal']], [])
            if not calb:
                continue
            vals = {k: float(np.mean([c[f'{k}_t'] for c in calb])) for k in ('sys', 'dia', 'dpmax', 'dpmin')}
            ev = bb
        for b in ev:
            r = dict(b)
            for k in ('sys', 'dia', 'dpmax', 'dpmin'):
                r[f'{k}_p'] = float(vals[k])
            out.append(r)
    return out


def paired_diff(rows_m, rows_n, key):
    """model minus null on identical beats, dog-cluster bootstrap CI of the difference."""
    km = {(r['rid'], r['beat']): r for r in rows_m}
    pairs = [(km[(r['rid'], r['beat'])], r) for r in rows_n if (r['rid'], r['beat']) in km]
    t_ = np.array([a[f'{key}_t'] for a, _ in pairs]); pm = np.array([a[f'{key}_p'] for a, _ in pairs])
    pn = np.array([b[f'{key}_p'] for _, b in pairs]); an = np.array([a['animal'] for a, _ in pairs])
    dc = lambda m: ccc(t_[m], pm[m]) - ccc(t_[m], pn[m])
    dm = lambda m: float(np.abs(pm[m] - t_[m]).mean() - np.abs(pn[m] - t_[m]).mean())
    al = np.arange(len(t_))
    return dict(n=int(len(t_)), n_model=len(rows_m), n_null=len(rows_n), ccc_model=ccc(t_, pm), ccc_null=ccc(t_, pn),
                dccc=float(dc(al)), dccc_ci=boot_dogs(an, dc), mae_model=float(np.abs(pm - t_).mean()),
                mae_null=float(np.abs(pn - t_).mean()), dmae=dm(al), dmae_ci=boot_dogs(an, dm))


def null_tier(mode, rids):
    rows = null_rows(mode, rids)
    res = dict(n_beats=len(rows))
    for k in ('sys', 'dia', 'dpmax', 'dpmin'):
        res[k] = agreement(rows, k, ci=k in ('sys', 'dpmax'))
    return res


T['null_rec_all'] = null_tier('rec', ALL)
T['null_rec_na'] = null_tier('rec', NONANCH)
T['null_base_na'] = null_tier('base', NONANCH)
_post = tier(P0, 'rec_meansd', ALL, skip_cal=True, ci=False, keep=True)['_rows']
S['paired'] = dict(rec={k: paired_diff(_post, null_rows('rec', ALL), k) for k in ('sys', 'dpmax')},
                   base={k: paired_diff(T['na_base_meansd_full']['_rows'], null_rows('base', NONANCH), k) for k in ('sys', 'dpmax')})
for w_ in ('rec', 'base'):
    for k in ('sys', 'dpmax'):
        v_ = S['paired'][w_][k]
        print('paired', w_, k, 'n %d dCCC %.3f [%.3f, %.3f] dMAE %.2f [%.2f, %.2f]' % (v_['n'], v_['dccc'], *v_['dccc_ci'], v_['dmae'], *v_['dmae_ci']), flush=True)
for k_ in ('all_rec_meansd', 'all_rec_meansd_post', 'null_rec_all', 'null_base_na', 'na_rec_meansd_post', 'null_rec_na'):
    print(k_, 'sysCCC %.3f dpCCC %.3f sysMAE %.2f dpMAE %.0f' % (T[k_]['sys']['ccc'], T[k_]['dpmax']['ccc'], T[k_]['sys']['mae'], T[k_]['dpmax']['mae']), flush=True)

# personalised ensemble (fine-tuned on the dog's baseline recording(s)); NO further calibration
PP = {}; NPSEED = {}
for dog in dogs:
    sts = [np.load(f) for f in sorted(glob.glob(f'{D}/personal/{dog}_ue120_s[0-4]_stitched.npz'))]
    NPSEED[dog] = len(sts)
    if len(sts) >= 3:
        for rid in sts[0].files:
            PP[rid] = np.mean([s[rid].astype(float) for s in sts], axis=0)
PERS = sorted(PP)
T['pers_none'] = tier(PP, 'none', PERS, keep=True)
T['pers_rec_meansd'] = tier(PP, 'rec_meansd', PERS)
T['pop_on_pers_none'] = tier(P0, 'none', PERS)
T['pop_on_pers_base'] = tier(P0, 'base_meansd_full', PERS)
save_rows(T['pers_none']['_rows'], 'beats_personalised_nocal.csv')
S['pers_runs_per_dog'] = NPSEED; S['n_pers_recs'] = len(PERS); S['n_pers_dogs'] = len(set(META[r]['animal'] for r in PERS))
_nb = [sum(1 for r in idx if r['animal'] == d and r['interv'] == 'baseline') for d in dogs]
S['n_baseline_recs'] = dict(total=int(sum(_nb)), dogs_with_1=int(sum(x == 1 for x in _nb)), dogs_with_2=int(sum(x == 2 for x in _nb)), dogs_with_3=int(sum(x == 3 for x in _nb)))
S['n_nonanchor_recs'] = len(NONANCH)
S['anchor_is_baseline'] = int(sum(META[a]['interv'] == 'baseline' for a in ANCH.values()))
S['anchor_dur_s'] = [float(np.median([float(META[a]['dur_s']) for a in ANCH.values()])),
                     float(min(float(META[a]['dur_s']) for a in ANCH.values())),
                     float(max(float(META[a]['dur_s']) for a in ANCH.values()))]


def row_tier(lab, ref, t):
    return '%s & %s & %s & %s (%s to %s) & %s (%s--%s) & %s (%s--%s)\\\\' % (
        lab, ref, f2(t['mae']), f1(t['sys']['bias']), f1(t['sys']['loa_lo']), f1(t['sys']['loa_hi']),
        f3(t['sys']['ccc']), f2(t['sys']['ccc_ci'][0]), f2(t['sys']['ccc_ci'][1]),
        f3(t['dpmax']['ccc']), f2(t['dpmax']['ccc_ci'][0]), f2(t['dpmax']['ccc_ci'][1]))


L = [r'\begin{tabularx}{\textwidth}{>{\raggedright\arraybackslash}p{4.3cm}>{\raggedright\arraybackslash}p{3.3cm}YYYY}', r'\toprule',
     r'\textbf{Calibration tier} & \textbf{Invasive reference needed} & \textbf{Waveform MAE} & \textbf{Sys.\ LVP bias (95\% LoA)} & \textbf{Sys.\ LVP CCC (95\% CI)} & \textbf{dP/dt$_{max}$ CCC (95\% CI)}\\',
     r'\midrule',
     row_tier('Uncalibrated', 'none', T['na_none']),
     r'\midrule',
     r'\multicolumn{6}{l}{\emph{Once per dog (parameters frozen after the baseline recording)}}\\',
     row_tier('Baseline, mean and SD, first 2 s', 'LVP waveform, 2 s at baseline', T['na_base_meansd_2s']),
     row_tier('Baseline, mean and SD, whole recording', 'LVP waveform, one baseline recording', T['na_base_meansd_full']),
     row_tier('Baseline, peak and minimum LVP', 'two LVP values at baseline', T['na_base_sysdia_full']),
     r'\midrule',
     r'\multicolumn{6}{l}{\emph{Re-calibrated in every recording (first 2 s; requires the reference in every state)}}\\',
     row_tier('Mean and SD (submitted analysis)', 'LVP waveform, 2 s per recording', T['na_rec_meansd']),
     row_tier('Peak and minimum LVP', 'two LVP values per recording', T['na_rec_sysdia']),
     row_tier('Peak (systolic) LVP only', 'one LVP value per recording', T['na_rec_sys1']),
     r'\bottomrule', r'\end{tabularx}']
open(f'{OUT}/table_caltiers.tex', 'w').write('\n'.join(L) + '\n')

# per-state agreement under once-per-dog baseline calibration
rowsB = T['na_base_meansd_full']['_rows']
L = [r'\begin{tabularx}{\textwidth}{lYYYYY}', r'\toprule',
     r'\textbf{State} & \textbf{Beats} & \textbf{Dogs} & \textbf{Sys.\ LVP MAE} & \textbf{Sys.\ LVP CCC} & \textbf{dP/dt$_{max}$ CCC}\\', r'\midrule']
S['state_basecal'] = {}
for iv in IV:
    bb = [b for b in rowsB if b['interv'] == iv]
    if len(bb) < 30:
        continue
    a_s, a_d = agreement(bb, 'sys', ci=False), agreement(bb, 'dpmax', ci=False)
    S['state_basecal'][iv] = dict(beats=len(bb), dogs=len(set(b['animal'] for b in bb)), sys=a_s, dpmax=a_d)
    L.append('%s & %d & %d & %s & %s & %s \\\\' % (iv, len(bb), len(set(b['animal'] for b in bb)),
                                                 f1(a_s['mae']), f3(a_s['ccc']), f3(a_d['ccc'])))
L += [r'\bottomrule', r'\end{tabularx}']
open(f'{OUT}/table_interv_base.tex', 'w').write('\n'.join(L) + '\n')
rowsR = T['all_rec_meansd']['_rows']
S['state_reccal'] = {}
for iv in IV:
    bb = [b for b in rowsR if b['interv'] == iv]
    if len(bb) >= 30:
        S['state_reccal'][iv] = dict(beats=len(bb), dogs=len(set(b['animal'] for b in bb)),
                                     sys=agreement(bb, 'sys', ci=False), dpmax=agreement(bb, 'dpmax', ci=False))

# =====================================================================================
# B. changes from baseline (recording level)
# =====================================================================================
def rec_means(rows):
    out = {}
    for b in rows:
        out.setdefault(b['rid'], []).append((b['sys_t'], b['sys_p'], b['dpmax_t'], b['dpmax_p']))
    return {k: np.mean(np.array(v), axis=0) for k, v in out.items()}


def delta_stats(dl):
    an = np.array([d['animal'] for d in dl]); res = {'n_recs': len(dl), 'n_dogs': int(len(set(an)))}
    for key, zone in [('dsys', 5.0), ('ddp_pct', 10.0), ('ddp', 100.0)]:
        t = np.array([d[key + '_t'] for d in dl]); p = np.array([d[key + '_p'] for d in dl])
        big = np.abs(t) >= zone

        def conc(m):
            mm = m[big[m]]
            return float(np.mean(np.sign(t[mm]) == np.sign(p[mm]))) if len(mm) else None
        allm = np.arange(len(t))
        res[key] = dict(r=float(np.corrcoef(t, p)[0, 1]), r_ci=boot_dogs(an, lambda m: np.corrcoef(t[m], p[m])[0, 1]),
                        ccc=ccc(t, p), ccc_ci=boot_dogs(an, lambda m: ccc(t[m], p[m])),
                        slope=float(np.polyfit(t, p, 1)[0]), slope_ci=boot_dogs(an, lambda m: np.polyfit(t[m], p[m], 1)[0]),
                        mae=float(np.abs(p - t).mean()), mae_ci=boot_dogs(an, lambda m: np.abs(p[m] - t[m]).mean()),
                        dmae=float(np.abs(p - t).mean() - np.abs(t).mean()),
                        dmae_ci=boot_dogs(an, lambda m: np.abs(p[m] - t[m]).mean() - np.abs(t[m]).mean()),
                        bias=float((p - t).mean()), concordance=conc(allm), concordance_ci=boot_dogs(an, conc),
                        n_outside_zone=int(big.sum()), zone=zone,
                        meas_sd=float(t.std()), meas_absmean=float(np.abs(t).mean()))
    return res


def deltas_population(preds, scheme, causal=False, detected=False, t0=0, ta=0):
    """Recording-level change from the anchor recording.  With detected=True the estimated
    side averages ALL cycles detected in the estimate (no reference involved); the measured
    side always averages the reference cycles."""
    pc, _ = calibrate(preds, scheme, causal)
    t0 = max(t0, T0)
    if detected:
        est, tru = {}, {}
        for r in beat_rows_detected(pc, ALL, causal, t0=t0)[2]:
            if r['pos'] >= t0:
                est.setdefault(r['rid'], []).append((r['sys_p'], r['dpmax_p']))
        for r in ref_rows:
            if r['pos'] >= t0:
                tru.setdefault(r['rid'], []).append((r['sys_t'], r['dpmax_t']))
        rm = {}
        for rid in est:
            if rid in tru:
                e_, t_ = np.mean(np.array(est[rid]), axis=0), np.mean(np.array(tru[rid]), axis=0)
                rm[rid] = np.array([t_[0], e_[0], t_[1], e_[1]])
    else:
        rm = rec_means([r for r in beat_rows(pc, ALL, causal) if r['pos'] >= t0])
    # anchor reference: measured mean over ALL cycles of the anchor recording; estimated mean over all its
    # cycles for which an estimate exists (ta = start-up of streaming inference, 0 for offline inference)
    if detected:
        ea = {}
        for r in beat_rows_detected(pc, AREC, causal, t0=ta)[2]:
            ea.setdefault(r['rid'], []).append((r['sys_p'], r['dpmax_p']))
        ea = {k: np.mean(np.array(v), axis=0) for k, v in ea.items()}
    else:
        ea = {k: v[[1, 3]] for k, v in rec_means([r for r in beat_rows(pc, AREC, causal, t0=0) if r['pos'] >= ta]).items()}
    ma = {k: v[[0, 2]] for k, v in rec_means(ref_rows_full).items()}
    dl = []
    for rid in NONANCH:
        a = ANCH[META[rid]['animal']]
        if rid not in rm or a not in ea or a not in ma:
            continue
        R = rm[rid]; A = np.array([ma[a][0], ea[a][0], ma[a][1], ea[a][1]])
        dl.append(dict(animal=META[rid]['animal'], rid=rid, interv=META[rid]['interv'],
                       dsys_t=R[0] - A[0], dsys_p=R[1] - A[1], ddp_t=R[2] - A[2], ddp_p=R[3] - A[3],
                       ddp_pct_t=100 * (R[2] - A[2]) / A[2], ddp_pct_p=100 * (R[3] - A[3]) / A[3]))
    return dl


DL = {}
DL['pop_base'] = deltas_population(P0, 'base_meansd_full')
DL['pop_none'] = deltas_population(P0, 'none')
# Personalised models were fine-tuned on ALL baseline recordings of a dog, so their reference
# level is the measured mean over those recordings (the invasive reference that was available
# for fine-tuning); measured and estimated change are both taken relative to it.
rm_ref = rec_means(ref_rows_full)
rm_p = rec_means(T['pers_none']['_rows'])
rm_pop = rec_means(beat_rows(T['na_base_meansd_full']['_pc'], ALL))


def base_recs(dog):
    return [r['rid'] for r in idx if r['animal'] == dog and r['interv'] == 'baseline'] or [ANCH[dog]]


dl, dlm = [], []
for rid in PERS:
    dog = META[rid]['animal']
    A = np.mean([rm_ref[b] for b in base_recs(dog) if b in rm_ref], axis=0)
    R = rm_p[rid]
    dl.append(dict(animal=dog, rid=rid, interv=META[rid]['interv'],
                   dsys_t=R[0] - A[0], dsys_p=R[1] - A[0], ddp_t=R[2] - A[2], ddp_p=R[3] - A[2],
                   ddp_pct_t=100 * (R[2] - A[2]) / A[2], ddp_pct_p=100 * (R[3] - A[2]) / A[2]))
    # population model (baseline-calibrated) on the SAME recordings with the SAME estimand: measured
    # and estimated change both relative to the MEASURED mean over all baseline recordings
    Rp = rm_pop[rid]
    dlm.append(dict(animal=dog, rid=rid, interv=META[rid]['interv'],
                    dsys_t=Rp[0] - A[0], dsys_p=Rp[1] - A[0], ddp_t=Rp[2] - A[2], ddp_p=Rp[3] - A[2],
                    ddp_pct_t=100 * (Rp[2] - A[2]) / A[2], ddp_pct_p=100 * (Rp[3] - A[2]) / A[2]))
DL['pers'] = dl
DL['pop_matched'] = dlm
S['delta'] = {k: delta_stats(v) for k, v in DL.items()}
for k, v in DL.items():
    save_rows(v, f'delta_{k}.csv')
for k, v in S['delta'].items():
    print('delta', k, 'n', v['n_recs'], 'sys r %.2f conc %.2f | dp%% r %.2f conc %.2f slope %.2f' %
          (v['dsys']['r'], v['dsys']['concordance'], v['ddp_pct']['r'], v['ddp_pct']['concordance'], v['ddp_pct']['slope']), flush=True)


def sd1(x):
    return float(np.std(x, ddof=1)) if len(x) > 1 else float('nan')


def ms(x):
    return '$%.1f\\pm%.1f$' % (np.mean(x), sd1(x))


def ms0(x):
    return '$%.0f\\pm%.0f$' % (np.mean(x), sd1(x))


L = [r'\begin{tabularx}{\textwidth}{lYYYYYY}', r'\toprule',
     r' & & & \multicolumn{2}{c}{\textbf{$\Delta$ systolic LVP (mmHg)}} & \multicolumn{2}{c}{\textbf{$\Delta$ dP/dt$_{max}$ (\%)}}\\',
     r'\cmidrule(lr){4-5}\cmidrule(lr){6-7}',
     r'\textbf{State} & \textbf{Recordings} & \textbf{Dogs} & \textbf{Measured} & \textbf{Estimated} & \textbf{Measured} & \textbf{Estimated}\\', r'\midrule']
S['delta_by_state'] = {}
pers_by = {d['rid']: d for d in DL['pers']}
for iv in IV + ['all']:
    dd = [d for d in DL['pop_base'] if iv == 'all' or d['interv'] == iv]
    if len(dd) < 2:
        continue
    pp = [pers_by[d['rid']] for d in dd if d['rid'] in pers_by]
    ent = dict(n=len(dd), dogs=len(set(d['animal'] for d in dd)),
               dsys_t=[float(np.mean([d['dsys_t'] for d in dd])), sd1([d['dsys_t'] for d in dd])],
               dsys_p=[float(np.mean([d['dsys_p'] for d in dd])), sd1([d['dsys_p'] for d in dd])],
               ddp_t=[float(np.mean([d['ddp_pct_t'] for d in dd])), sd1([d['ddp_pct_t'] for d in dd])],
               ddp_p=[float(np.mean([d['ddp_pct_p'] for d in dd])), sd1([d['ddp_pct_p'] for d in dd])])
    if pp:
        ent['pers_n'] = len(pp)
        ent['dsys_pers'] = [float(np.mean([d['dsys_p'] for d in pp])), sd1([d['dsys_p'] for d in pp])]
        ent['ddp_pers'] = [float(np.mean([d['ddp_pct_p'] for d in pp])), sd1([d['ddp_pct_p'] for d in pp])]
        ent['dsys_t_pers'] = [float(np.mean([d['dsys_t'] for d in pp])), sd1([d['dsys_t'] for d in pp])]
        ent['ddp_t_pers'] = [float(np.mean([d['ddp_pct_t'] for d in pp])), sd1([d['ddp_pct_t'] for d in pp])]
    S['delta_by_state'][iv] = ent
    lab = 'baseline (repeat)' if iv == 'baseline' else ('All states' if iv == 'all' else iv)
    if iv == 'all':
        L.append(r'\midrule')
    L.append('%s & %d & %d & %s & %s & %s & %s\\\\' % (
        lab, len(dd), ent['dogs'], ms([d['dsys_t'] for d in dd]), ms([d['dsys_p'] for d in dd]),
        ms0([d['ddp_pct_t'] for d in dd]), ms0([d['ddp_pct_p'] for d in dd])))
L += [r'\bottomrule', r'\end{tabularx}']
open(f'{OUT}/table_delta.tex', 'w').write('\n'.join(L) + '\n')

# figure: estimated vs measured change from baseline
COL = dict(zip(IV, ['#777777', '#0072B2', '#56B4E9', '#009E73', '#F0E442', '#E69F00', '#D55E00', '#CC79A7', '#000000']))
fig, axs = plt.subplots(2, 2, figsize=(6.8, 6.0))
for i, (key, ttl) in enumerate([('pop_base', 'Population ensemble, once-per-dog baseline calibration'),
                                ('pers', 'Ensemble personalised on the baseline recordings')]):
    for j, (kk, lab) in enumerate([('dsys', '$\\Delta$ systolic LVP from baseline [mmHg]'),
                                   ('ddp_pct', '$\\Delta$ dP/dt$_{max}$ from baseline [%]')]):
        ax = axs[i, j]
        t = np.array([d[kk + '_t'] for d in DL[key]]); p = np.array([d[kk + '_p'] for d in DL[key]])
        for iv in IV:
            m = np.array([d['interv'] == iv for d in DL[key]])
            if m.any():
                ax.plot(t[m], p[m], 'o', ms=3.2, color=COL[iv], mec='k', mew=0.3,
                        label=('baseline (repeat)' if iv == 'baseline' else iv))
        lim = [min(t.min(), p.min()) * 1.08 - 1, max(t.max(), p.max()) * 1.08 + 1]
        ax.plot(lim, lim, 'k--', lw=0.6); ax.axhline(0, color='#bbbbbb', lw=0.5); ax.axvline(0, color='#bbbbbb', lw=0.5)
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel('Measured ' + lab); ax.set_ylabel('Estimated ' + lab)
        st = S['delta'][key][kk]
        ax.set_title('(%s) $r$ = %.2f, concordance %.0f%%' % ('abcd'[2 * i + j], st['r'], 100 * st['concordance']), fontsize=8)
    axs[i, 0].text(0.0, 1.13, ttl, transform=axs[i, 0].transAxes, fontsize=8, fontweight='bold')
h_, l_ = axs[0, 0].get_legend_handles_labels()
fig.legend(h_, l_, frameon=False, fontsize=6.5, loc='lower center', ncol=5)
fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(f'{FIG}/fig_delta.pdf'); fig.savefig(f'{FIG}/fig_delta.png', dpi=300); plt.close(fig)

# =====================================================================================
# C. real-time compatibility
# =====================================================================================
RT = []


def rt_row(label, prep, infer, look, preds, causal, detected):
    """All rows are scored on samples/beats at or after 4.096 s (t0 = WIN), i.e. after the
    start-up of streaming inference, so that offline and streaming rows share one subset."""
    if preds is None:
        return
    a = tier(preds, 'rec_meansd', ALL, causal, detected, t0=WIN)
    b = tier(preds, 'base_meansd_full', NONANCH, causal, detected, t0=WIN)
    u = tier(preds, 'none', ALL, causal, False, ci=False, t0=WIN)
    dl_ = delta_stats(deltas_population(preds, 'base_meansd_full', causal, detected, t0=WIN, ta=WIN if infer == 'streaming' else 0))
    e = dict(label=label, prep=prep, infer=infer, look=look, causal_lp=causal, detected=detected,
             uncal=strip(u), rec=strip(a), base=strip(b), delta=dl_)
    RT.append(e)
    print('RT', label, '| uncal %.2f | rec mae %.2f sys %.3f dp %.3f | base sys %.3f dp %.3f | d-sys r %.2f d-dp r %.2f' %
          (u['mae'], a['mae'], a['sys']['ccc'], a['dpmax']['ccc'], b['sys']['ccc'], b['dpmax']['ccc'],
           dl_['dsys']['r'], dl_['ddp_pct']['r']), flush=True)


sj_ = f'{OUT}/stream_ue120_seeds.json'
HOP = json.load(open(sj_)).get('hop', 128) if os.path.exists(sj_) else 16
S['stream_hop'] = HOP


def look_s(L_):
    return '%.2f--%.2f s' % (L_ / FS, (L_ + HOP - 1) / FS)


rt_row('submitted', 'zero-phase, per-recording', 'overlap-averaged', 'up to 4.1 s', P0, False, False)
for L_ in (0, 128, 256):
    rt_row(f'orig_stream_L{L_}', 'zero-phase, per-recording', 'streaming', look_s(L_), stream_preds('ue120', f'L{L_}'), False, False)
for pref, nm in [('ue120c', 'causal, expanding'), ('ue120b', 'causal, baseline-anchored')]:
    Pov, nseed = ens_overlap(pref)
    S[f'seeds_{pref}'] = nseed
    if Pov is None:
        print('no runs for', pref); continue
    rt_row(f'{pref}_overlap', nm, 'overlap-averaged', 'up to 4.1 s', Pov, False, False)
    for L_ in (0, 128, 256):
        sp = stream_preds(pref, f'L{L_}')
        rt_row(f'{pref}_stream_L{L_}', nm, 'streaming', look_s(L_), sp, False, False)
        rt_row(f'{pref}_stream_L{L_}_rt', nm, 'streaming', look_s(L_), sp, True, True)
# beats detected from the estimate for the submitted pipeline too (isolates Reviewer 3.3)
rt_row('submitted_detected', 'zero-phase, per-recording', 'overlap-averaged', 'up to 4.1 s', P0, False, True)
S['rt'] = RT
NEED = ['submitted', 'submitted_detected', 'orig_stream_L0', 'ue120c_overlap', 'ue120c_stream_L256', 'ue120c_stream_L128',
        'ue120c_stream_L0', 'ue120c_stream_L128_rt', 'ue120c_stream_L0_rt', 'ue120b_overlap', 'ue120b_stream_L128_rt']
S['complete'] = dict(missing_rt_rows=[l for l in NEED if l not in {e['label'] for e in RT}],
                     seeds_ue120c=S.get('seeds_ue120c', 0), seeds_ue120b=S.get('seeds_ue120b', 0))

L = [r'\begin{tabularx}{\textwidth}{>{\raggedright\arraybackslash}p{3.0cm}>{\raggedright\arraybackslash}p{2.1cm}YYYYYYY}', r'\toprule',
     r' & & & & \multicolumn{3}{c}{\textbf{Re-calibrated per recording}} & \multicolumn{2}{c}{\textbf{Once-per-dog baseline}}\\',
     r'\cmidrule(lr){5-7}\cmidrule(lr){8-9}',
     r'\textbf{Input conditioning} & \textbf{Inference} & \textbf{Look-ahead} & \textbf{Beats from} & \textbf{MAE} & \textbf{Sys.\ CCC} & \textbf{dP/dt$_{max}$ CCC} & \textbf{Sys.\ CCC} & \textbf{dP/dt$_{max}$ CCC}\\', r'\midrule']
for e in RT:
    L.append('%s & %s & %s & %s & %s & %s & %s & %s & %s\\\\ %% %s' % (
        e['prep'], e['infer'] + (', causal 30 Hz' if e['causal_lp'] else ''), e['look'],
        'estimate' if e['detected'] else 'reference', f2(e['rec']['mae']), f3(e['rec']['sys']['ccc']),
        f3(e['rec']['dpmax']['ccc']), f3(e['base']['sys']['ccc']), f3(e['base']['dpmax']['ccc']), e['label']))
L += [r'\bottomrule', r'\end{tabularx}']
open(f'{OUT}/table_rt_full.tex', 'w').write('\n'.join(L) + '\n')

# =====================================================================================
# D. ischaemia probe within the MK series only
# =====================================================================================
pc_ = f'{D}/analysis/cls_delta_preds.csv'
if os.path.exists(pc_):
    from sklearn.metrics import roc_auc_score
    pr = [r for r in csv.DictReader(open(pc_)) if r['mode'] == 'both']
    recs = {}
    for r in pr:
        recs.setdefault(r['rid'], []).append(r)
    data = [(rr[0]['fold'], int(rr[0]['interv'] in ISCH), float(np.mean([float(x['p_isch']) for x in rr])), rid)
            for rid, rr in recs.items()]
    an = np.array([d[0] for d in data]); yt = np.array([d[1] for d in data]); yp = np.array([d[2] for d in data])
    isc = {}
    isc['all'] = dict(auroc=float(roc_auc_score(yt, yp)), n_rec=int(len(yt)), n_pos=int(yt.sum()),
                      n_dogs=int(len(set(an))), n_pos_dogs=int(len(set(an[yt == 1]))))
    mk = np.array([a.startswith('MK') for a in an])
    rng = np.random.RandomState(0); bs = []
    ii = np.where(mk)[0]
    for _ in range(B):
        m = rng.choice(ii, len(ii), replace=True)
        if len(set(yt[m])) > 1:
            bs.append(roc_auc_score(yt[m], yp[m]))
    isc['mk_only'] = dict(auroc=float(roc_auc_score(yt[mk], yp[mk])), n_rec=int(mk.sum()), n_pos=int(yt[mk].sum()),
                          ci_rec_boot=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                          per_dog={d: (float(roc_auc_score(yt[an == d], yp[an == d])) if len(set(yt[an == d])) > 1 else None)
                                   for d in sorted(set(an[mk]))},
                          per_dog_n={d: [int((an == d).sum()), int(yt[an == d].sum())] for d in sorted(set(an[mk]))})
    # how separable are the two series for the same probe score?  (series confound check)
    neg = yt == 0
    isc['series_auc_among_negatives'] = float(roc_auc_score(mk[neg].astype(int), yp[neg])) if len(set(mk[neg])) > 1 else None
    isc['mean_p_neg_MK'] = float(yp[neg & mk].mean()); isc['mean_p_neg_MV'] = float(yp[neg & ~mk].mean())
    isc['mean_p_pos'] = float(yp[yt == 1].mean())
    isc['auroc_series_membership_only'] = float(roc_auc_score(yt, mk.astype(int)))
    S['ischaemia'] = isc
    print('ischaemia', json.dumps(isc), flush=True)

# =====================================================================================
# E. physiology-oriented descriptive statistics
# =====================================================================================
t = np.array([b['dpmax_t'] for b in rowsR]); p = np.array([b['dpmax_p'] for b in rowsR])
an_ = np.array([b['animal'] for b in rowsR])
q = np.percentile(t, [25, 50, 75])
comp = dict(slope=float(np.polyfit(t, p, 1)[0]), slope_ci=boot_dogs(an_, lambda m: np.polyfit(t[m], p[m], 1)[0]),
            quartile_edges=[float(x) for x in q], meas_min=float(t.min()), meas_max=float(t.max()))
for nm, m in [('q1', t <= q[0]), ('q2', (t > q[0]) & (t <= q[1])), ('q3', (t > q[1]) & (t <= q[2])), ('q4', t > q[2])]:
    comp[nm] = dict(n=int(m.sum()), meas_mean=float(t[m].mean()), bias=float((p[m] - t[m]).mean()),
                    bias_pct=float(100 * (p[m] - t[m]).mean() / t[m].mean()), mae=float(np.abs(p[m] - t[m]).mean()))
ts = np.array([b['sys_t'] for b in rowsR]); ps = np.array([b['sys_p'] for b in rowsR])
comp['sys_slope'] = float(np.polyfit(ts, ps, 1)[0])
S['dpmax_compression_reccal'] = comp
tb = np.array([b['dpmax_t'] for b in rowsB]); pb = np.array([b['dpmax_p'] for b in rowsB])
S['dpmax_compression_basecal'] = dict(slope=float(np.polyfit(tb, pb, 1)[0]),
                                      q4_bias_pct=float(100 * (pb[tb > np.percentile(tb, 75)] - tb[tb > np.percentile(tb, 75)]).mean() / tb[tb > np.percentile(tb, 75)].mean()))

# timing of the dP/dt_max fiducial relative to the onset of the pressure upstroke
ints = []
for rid in ALL:
    yl = lp30(Z[f'{rid}_lvp'].astype(float)); dy = np.gradient(yl, 1 / FS)
    for f_ in Z[f'{rid}_beats']:
        lo = max(0, f_ - int(0.2 * FS)); seg = dy[lo:f_ + 1]
        below = np.where(seg < 0.1 * dy[f_])[0]
        if len(below):
            ints.append((f_ - (lo + below[-1])) / FS * 1000)
S['upstroke_onset_to_fiducial_ms'] = dict(median=float(np.median(ints)), q25=float(np.percentile(ints, 25)),
                                          q75=float(np.percentile(ints, 75)), n=len(ints))

# within-recording versus between-recording variability of the measured indices
var = {}
for key in ('sys', 'dpmax'):
    by = {}
    for b in rowsR:
        by.setdefault(b['rid'], []).append((b[f'{key}_t'], b[f'{key}_p']))
    sd_w = [np.std([x[0] for x in v], ddof=1) for v in by.values() if len(v) >= 15]
    means = [np.mean([x[0] for x in v]) for v in by.values() if len(v) >= 15]
    rr = [np.corrcoef([x[0] for x in v], [x[1] for x in v])[0, 1] for v in by.values()
          if len(v) >= 15 and np.std([x[0] for x in v]) > 1e-6 and np.std([x[1] for x in v]) > 1e-6]
    var[key] = dict(within_sd_median=float(np.median(sd_w)), within_sd_iqr=[float(np.percentile(sd_w, 25)), float(np.percentile(sd_w, 75))],
                    between_rec_sd=float(np.std(means, ddof=1)), grand_mean=float(np.mean(means)),
                    within_cv_median_pct=float(100 * np.median([s / m for s, m in zip(sd_w, [np.mean([x[0] for x in v]) for v in by.values() if len(v) >= 15])])),
                    beat_r_median=float(np.median(rr)), beat_r_iqr=[float(np.percentile(rr, 25)), float(np.percentile(rr, 75))], n_rec=len(rr))
S['variability'] = var
# median duration / beats per recording
S['rec_dur_s'] = dict(median=float(np.median([float(r['dur_s']) for r in idx])), min=float(min(float(r['dur_s']) for r in idx)),
                      max=float(max(float(r['dur_s']) for r in idx)))

# relabelled saliency figure (dP/dt_max fiducial instead of "beat onset").
# eval_saliency.py zeroes NON-OVERLAPPING 128 ms segments whose centres lie at
# 128*k - 960 ms relative to the fiducial; saliency.json stores them in 50 ms bins, most of
# which are therefore empty.  Here the true segment centres and extents are restored.
sj = f'{D}/analysis/saliency.json'
if os.path.exists(sj):
    sal = json.load(open(sj))
    keep = [i for i, v in enumerate(sal['dsys']) if v is not None]
    ctr = np.array([128 * round((sal['phase_ms'][i] + 960) / 128) - 960 for i in keep], float)
    ds = np.array([sal['dsys'][i] for i in keep], float)
    dd = np.array([sal['ddp'][i] for i in keep], float)
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.4))
    for ax, v, c, yl_, tt in [(axs[0], ds, '#009E73', '$|\\Delta$ systolic LVP$|$ [mmHg]', '(a) Systolic LVP'),
                              (axs[1], dd, '#D55E00', '$|\\Delta$ dP/dt$_{max}|$ [mmHg/s]', '(b) dP/dt$_{max}$')]:
        ax.errorbar(ctr, v, xerr=64, fmt='o', ms=3.5, color=c, capsize=2, lw=1)
        ax.set_xlabel('Occluded segment rel. to measured dP/dt$_{max}$ fiducial [ms]')
        ax.set_ylabel(yl_); ax.axvline(0, color='#999999', lw=0.7, ls='--'); ax.set_title(tt, fontsize=8)
        ax.set_ylim(bottom=0)
    fig.tight_layout(); fig.savefig(f'{FIG}/fig_saliency.pdf'); fig.savefig(f'{FIG}/fig_saliency.png', dpi=300); plt.close(fig)
    S['saliency'] = dict(centre_ms=[float(x) for x in ctr], seg_ms=128.0, dsys=[float(x) for x in ds], ddp=[float(x) for x in dd],
                         n=[sal['n'][i] for i in keep],
                         peak_sys_centre_ms=float(ctr[np.argmax(ds)]), peak_dp_centre_ms=float(ctr[np.argmax(dd)]))

# amplitude-only reference: how much of the change from baseline is explained by the mere
# change of accelerometer amplitude relative to the dog's baseline recording?  (This
# information is removed by per-recording input standardisation.)  LODO linear fit.
rtz = f'{D}/prep/canine_rt.npz'
if os.path.exists(rtz):
    ZR = np.load(rtz)
    dl0 = DL['pop_base']
    la = np.array([np.log(np.sqrt((ZR[d['rid'] + '_b'] ** 2).mean())) for d in dl0])
    an0 = np.array([d['animal'] for d in dl0])
    amp = {'n': len(dl0)}
    for key in ('dsys', 'ddp_pct'):
        t = np.array([d[key + '_t'] for d in dl0]); p = np.zeros_like(t)
        for dg in np.unique(an0):
            tr = an0 != dg
            c = np.polyfit(la[tr], t[tr], 1)
            p[~tr] = np.polyval(c, la[~tr])
        zone = 5.0 if key == 'dsys' else 10.0
        big = np.abs(t) >= zone
        amp[key] = dict(r_logamp=float(np.corrcoef(la, t)[0, 1]),
                        r_logamp_ci=boot_dogs(an0, lambda m: np.corrcoef(la[m], t[m])[0, 1]),
                        lodo_r=float(np.corrcoef(t, p)[0, 1]), lodo_mae=float(np.abs(p - t).mean()),
                        null_mae=float(np.abs(t).mean()),
                        lodo_concordance=float(np.mean(np.sign(t[big]) == np.sign(p[big]))))
    amp['amp_ratio_by_state'] = {iv: float(np.exp(la[[d['interv'] == iv for d in dl0]]).mean())
                                 for iv in IV if any(d['interv'] == iv for d in dl0)}
    S['amplitude_only'] = amp
    print('amplitude-only', json.dumps({k: amp[k] for k in ('dsys', 'ddp_pct')}), flush=True)

# consistent main table: pooled AND per-dog statistics for every model (Reviewer 3.4;
# the submitted Table 1 mixed per-dog means for single models with pooled values for the ensemble)
def model_stats(preds):
    y = {rid: Z[f'{rid}_lvp'].astype(float)[T0:] for rid in ALL}; preds = {rid: preds[rid][T0:] for rid in ALL}
    ay = np.concatenate([np.stack([y[r], preds[r]]) for r in ALL], 1)
    pm, pr_ = [], []
    for dg in dogs:
        rr = [r for r in ALL if META[r]['animal'] == dg]
        a = np.concatenate([np.stack([y[r], preds[r]]) for r in rr], 1)
        pm.append(float(np.abs(a[0] - a[1]).mean())); pr_.append(float(np.corrcoef(a[0], a[1])[0, 1]))
    return dict(mae=float(np.abs(ay[0] - ay[1]).mean()), rmse=float(np.sqrt(((ay[0] - ay[1]) ** 2).mean())),
                r=float(np.corrcoef(ay[0], ay[1])[0, 1]), dog_mae=float(np.mean(pm)), dog_mae_sd=float(np.std(pm)),
                dog_r=float(np.mean(pr_)), dog_r_sd=float(np.std(pr_)),
                per_dog={dg: [pm[i], pr_[i]] for i, dg in enumerate(dogs)})   # PER-DOG-EXPORT


def single(prefix, seed=42):
    out = {}
    for dg in dogs:
        f = f'{RUNS}/{prefix}_acc_f{dg}_s{seed}/stitched.npz'
        if not os.path.exists(f):
            return None
        st = np.load(f)
        for r in ALL:
            if META[r]['animal'] == dg:
                out[r] = st[r].astype(float)
    return out


MT = {}
rd = [json.load(open(f'{RUNS}/ridge_f{dg}/metrics.json'))['test'] for dg in dogs if os.path.exists(f'{RUNS}/ridge_f{dg}/metrics.json')]
if len(rd) == len(dogs):
    n_ = np.array([x['n'] for x in rd], float)
    MT['ridge'] = dict(mae=float((n_ * [x['mae'] for x in rd]).sum() / n_.sum()),
                       rmse=float(np.sqrt((n_ * np.array([x['rmse'] for x in rd]) ** 2).sum() / n_.sum())), r=None,
                       dog_mae=float(np.mean([x['mae'] for x in rd])), dog_mae_sd=float(np.std([x['mae'] for x in rd])),
                       dog_r=float(np.mean([x['r'] for x in rd])), dog_r_sd=float(np.std([x['r'] for x in rd])))
for nm, pref in [('lstm', 'lstm'), ('unett', 'unett'), ('unet', 'unet'), ('uwd', 'uwd'), ('ue120', 'ue120')]:
    sp_ = single(pref)
    if sp_:
        MT[nm] = model_stats(sp_)
MT['ens'] = model_stats(P0)
S['main_table'] = MT
# OVERLAY-T0: traces of the ensemble for the dogs with the lowest, median and highest error scored from T0
_pd = MT['ens']['per_dog']; _o = sorted(_pd, key=lambda d: _pd[d][0]); _picks = [_o[0], _o[len(_o) // 2], _o[-1]]
fig, axs = plt.subplots(3, 1, figsize=(6.8, 4.2), sharex=True); S['overlay'] = []
for ax, dog in zip(axs, _picks):
    _rr = [r for r in ALL if META[r]['animal'] == dog]; _ok = [r for r in _rr if len(Z[f'{r}_lvp']) >= T0 + int(8 * FS)]
    rid = _ok[0] if _ok else max(_rr, key=lambda r: len(Z[f'{r}_lvp']))
    y = Z[f'{rid}_lvp'].astype(float); e = min(len(y), T0 + int(8 * FS)); t = T0 / FS + np.arange(e - T0) / FS
    ax.plot(t, y[T0:e], color='k', lw=0.9, label='measured'); ax.plot(t, P0[rid][T0:e], color='#0072B2', lw=0.9, label='estimated')
    ax.set_ylabel('LVP (mmHg)'); ax.set_title(f'{dog} (MAE {_pd[dog][0]:.1f} mmHg)', loc='right', fontsize=7, pad=2)
    S['overlay'].append(dict(dog=dog, rid=rid, interv=META[rid]['interv'], dog_mae=_pd[dog][0], t0_s=T0 / FS, t1_s=e / FS))
axs[0].legend(frameon=False, ncols=2, loc='lower left', bbox_to_anchor=(0, 1.0), borderaxespad=0); axs[-1].set_xlabel('Time in the recording (s)')
fig.tight_layout(); fig.savefig(f'{FIG}/fig_overlay_r2.pdf'); plt.close(fig)
LAB = [('ridge', 'Ridge (linear)'), ('lstm', 'LSTM'), ('unett', 'U-Net-T (attention variant)'), ('unet', 'U-Net (base width)'),
       ('uwd', 'U-Net, width $\\times$1.5'), ('ue120', 'U-Net (selected, 120 epochs)'), ('ens', 'Selected U-Net ensemble (%d seeds)' % n0)]
L = [r'\begin{tabularx}{\textwidth}{lYYYYY}', r'\toprule',
     r' & \multicolumn{3}{c}{\textbf{Pooled over all test samples}} & \multicolumn{2}{c}{\textbf{Per dog (mean $\pm$ SD)}}\\',
     r'\cmidrule(lr){2-4}\cmidrule(lr){5-6}',
     r'\textbf{Model} & \textbf{MAE (mmHg)} & \textbf{RMSE (mmHg)} & \textbf{Pearson $r$} & \textbf{MAE (mmHg)} & \textbf{Pearson $r$}\\', r'\midrule']
for k, lab in LAB:
    if k in MT:
        m = MT[k]
        L.append('%s & %s & %s & %s & %s $\\pm$ %s & %s $\\pm$ %s\\\\' % (
            lab, f2(m['mae']), f2(m['rmse']), f3(m['r']) if m['r'] is not None else '--',
            f2(m['dog_mae']), f2(m['dog_mae_sd']), f3(m['dog_r']), f3(m['dog_r_sd'])))
L += [r'\bottomrule', r'\end{tabularx}']
open(f'{OUT}/table_main.tex', 'w').write('\n'.join(L) + '\n')
print('main table', json.dumps(MT), flush=True)

# --- duplicated recording in the public dataset: MV2001_baseline is, from sample 291 on, bit-identical
# to MV1901_baseline in all channels.  (a) key statistics with both dog IDs removed from scoring;
# (b) the two affected folds re-trained with the twin removed from training and validation (uwdq).
DUP = ('MV19', 'MV20')
nd = [r for r in ALL if META[r]['animal'] not in DUP]; ndna = [r for r in NONANCH if META[r]['animal'] not in DUP]
sens = dict(n_recs=len(nd), rec=strip(tier(P0, 'rec_meansd', nd)), rec_post=strip(tier(P0, 'rec_meansd', nd, skip_cal=True, ci=False)),
            base=strip(tier(P0, 'base_meansd_full', ndna)),
            unc=strip(tier(P0, 'none', nd, ci=False)),
            delta=delta_stats([d for d in DL['pop_base'] if d['animal'] not in DUP]),
            null_rec={k: agreement([r for r in null_rows('rec', nd)], k, ci=False) for k in ('sys', 'dpmax')},
            null_base={k: agreement([r for r in null_rows('base', ndna)], k, ci=False) for k in ('sys', 'dpmax')})
S['sens_nodup'] = sens
# no-change null on the post-start-up beats of the real-time table (same subset as its rows)
S['null_base_t0'] = {k: agreement([r for r in null_rows('base', NONANCH) if r['pos'] >= WIN], k, ci=False) for k in ('sys', 'dpmax')}
dq = {}
for dg in DUP:
    fs_ = [f'{RUNS}/uwdq_acc_f{dg}_s{s}/stitched.npz' for s in SEEDS]
    if all(os.path.exists(f.replace('stitched.npz', 'metrics.json')) for f in fs_):
        sts = [np.load(f) for f in fs_]
        rr_ = [r for r in ALL if META[r]['animal'] == dg]
        Pq = {r: np.mean([s[r].astype(float) for s in sts], axis=0) for r in rr_}
        dq[dg] = dict(mae_orig=wave(P0, rr_)['mae'], mae_refit=wave(Pq, rr_)['mae'],
                      r_orig=wave(P0, rr_)['r'], r_refit=wave(Pq, rr_)['r'],
                      mae_cal_orig=wave(calibrate(P0, 'rec_meansd')[0], rr_)['mae'],
                      mae_cal_refit=wave(calibrate({**P0, **Pq}, 'rec_meansd')[0], rr_)['mae'])
S['dupfix'] = dq
print('dup sensitivity', json.dumps(dq), 'excl CCC %.3f %.3f base %.3f %.3f' % (sens['rec']['sys']['ccc'], sens['rec']['dpmax']['ccc'], sens['base']['sys']['ccc'], sens['base']['dpmax']['ccc']), flush=True)

# share of the variance of the measured beat indices that lies within recordings
vf = {}
for key in ('sys', 'dpmax'):
    allv = np.array([b[f'{key}_t'] for b in ref_rows]); byr = {}
    for b in ref_rows:
        byr.setdefault(b['rid'], []).append(b[f'{key}_t'])
    within = sum(((np.array(v) - np.mean(v)) ** 2).sum() for v in byr.values())
    vf[key] = float(100 * within / ((allv - allv.mean()) ** 2).sum())
S['within_recording_variance_pct'] = vf
tw = [json.load(open(f))['train_windows'] for f in glob.glob(f'{RUNS}/ue120_acc_fM*_s42/metrics.json') if 'MKall' not in f]
S['train_windows'] = dict(median=float(np.median(tw)), min=int(min(tw)), max=int(max(tw)), n=len(tw))
S['n_fiducials'] = int(sum(len(Z[f'{r}_beats']) for r in ALL)); S['n_intervals'] = int(sum(max(len(Z[f'{r}_beats']) - 1, 0) for r in ALL))

# Figure 1 redrawn with the correct unit of the distributed acceleration (g)
try:
    isc_r = next(r for r in idx if r['interv'] == 'ischemia')
    base_r = next(r for r in idx if r['interv'] == 'baseline' and r['animal'] == isc_r['animal'])
    fig, axs = plt.subplots(3, 2, figsize=(6.8, 3.8), sharex=True)
    for col, rr in enumerate([base_r, isc_r]):
        acc = Z[f"{rr['rid']}_acc"]; lvp = Z[f"{rr['rid']}_lvp"]; ecg = Z[f"{rr['rid']}_ecg"]
        s = int(2 * FS); e = s + int(6 * FS); tt = np.arange(e - s) / FS
        axs[0, col].plot(tt, acc[2, s:e], lw=0.5, color='#444444'); axs[0, col].set_title(f"{rr['animal']} - {rr['interv']}")
        axs[1, col].plot(tt, ecg[s:e], lw=0.5, color='#D55E00'); axs[2, col].plot(tt, lvp[s:e], lw=0.8, color='#0072B2')
        axs[2, col].set_xlabel('Time [s]')
    axs[0, 0].set_ylabel('acc$_z$ [g]'); axs[1, 0].set_ylabel('ECG [a.u.]'); axs[2, 0].set_ylabel('LVP [mmHg]')
    fig.tight_layout(); fig.savefig(f'{FIG}/fig_signals.pdf'); fig.savefig(f'{FIG}/fig_signals.png', dpi=300); plt.close(fig)
except StopIteration:
    pass

S['tiers'] = {k: strip(v) for k, v in T.items()}
json.dump(S, open(f'{OUT}/r1_summary.json', 'w'), indent=1)
print('R1 analysis done ->', OUT)
c_ = S['complete']
if c_['missing_rt_rows'] or c_['seeds_ue120c'] < len(SEEDS) or c_['seeds_ue120b'] < len(SEEDS):
    print('INCOMPLETE:', json.dumps(c_))
    sys.exit(0 if os.environ.get('R1_PREVIEW') else 3)
