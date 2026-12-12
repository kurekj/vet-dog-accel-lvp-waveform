"""Prepare canine cardiac accelerometer dataset (PhysioNet cardiac-accel-canine-porcine).

Loads all canine (MK, MV) JSON recordings, applies light preprocessing and
stores one consolidated NPZ + an index CSV used by the training scripts.

Only canine data are used in this study.
"""
import json, glob, os, csv
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

BASE = './data/cardiac-accel-canine-porcine/1.0.0/accelerometer_data'
OUT = './prep'
FS = 500.0

os.makedirs(OUT, exist_ok=True)


def hp(x, fc, fs=FS, order=2):
    b, a = butter(order, fc / (fs / 2), 'high')
    return filtfilt(b, a, x)


def lp(x, fc, fs=FS, order=4):
    b, a = butter(order, fc / (fs / 2), 'low')
    return filtfilt(b, a, x)


def beats_from_lvp(lvp, fs=FS):
    """dP/dt_max fiducials = peaks of dP/dt (isovolumic contraction upstroke)."""
    dp = np.gradient(lp(lvp, 30.0), 1.0 / fs)
    thr = 0.3 * np.percentile(dp, 98)
    pk, _ = find_peaks(dp, height=max(thr, 100.0), distance=int(0.25 * fs))
    return pk, dp


rows = []
arrays = {}
for series in ['MK', 'MV']:
    files = sorted(glob.glob(f'{BASE}/{series}/*/*/*.json')) + \
        sorted(glob.glob(f'{BASE}/{series}/*/*.json'))
    for f in files:
        try:
            d = json.load(open(f))
        except Exception as e:
            print('UNREADABLE (skipping):', f, e)
            continue
        rid = os.path.basename(f).replace('.json', '')
        parts = f.split('/')
        if parts[-2].startswith(('MK', 'MV')):      # flat layout (e.g. MV13)
            animal = parts[-2]
            interv = rid.split('_')[1]
        else:
            animal = parts[-3]
            interv = parts[-2]
        fs = float(d['sample_rate'])
        assert abs(fs - FS) < 1e-6, (f, fs)
        lvp = np.asarray(d['lvp'], dtype=np.float32)
        acc = np.stack([np.asarray(d[k], dtype=np.float32) for k in ('acc_x', 'acc_y', 'acc_z')])
        ecg = d.get('ecg', None)
        ecg = np.asarray(ecg, dtype=np.float32) if ecg is not None else np.zeros_like(lvp)
        n = min(len(lvp), acc.shape[1], len(ecg))
        lvp, acc, ecg = lvp[:n], acc[:, :n], ecg[:n]
        if n < int(4.5 * FS):
            print('skip short', rid, n)
            continue
        # light conditioning: remove accelerometer/ECG baseline drift only
        acc = np.stack([hp(a, 0.5).astype(np.float32) for a in acc])
        ecg_f = hp(ecg, 0.5).astype(np.float32) if np.std(ecg) > 0 else ecg
        pk, dp = beats_from_lvp(lvp.astype(float))
        arrays[f'{rid}_acc'] = acc
        arrays[f'{rid}_ecg'] = ecg_f
        arrays[f'{rid}_lvp'] = lvp
        arrays[f'{rid}_beats'] = pk.astype(np.int64)
        hr = 60.0 * FS / np.median(np.diff(pk)) if len(pk) > 2 else np.nan
        rows.append(dict(rid=rid, series=series, animal=animal, interv=interv,
                         n=n, dur_s=n / FS, n_beats=len(pk), hr=round(float(hr), 1),
                         lvp_max=round(float(np.percentile(lvp, 99)), 1),
                         has_ecg=int(np.std(ecg) > 0)))
        print(rows[-1])

np.savez_compressed(f'{OUT}/canine.npz', **arrays)
with open(f'{OUT}/index.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
print('recordings:', len(rows), 'dogs:', len(set(r["animal"] for r in rows)),
      'total_min: %.1f' % (sum(r["dur_s"] for r in rows) / 60))
