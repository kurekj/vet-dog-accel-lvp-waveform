"""Real-time-compatible (causal) input conditioning for the revision (R1).

Re-reads the raw canine JSON files and writes prep/canine_rt.npz with two causal
variants of the accelerometer input for every recording in prep/index.csv:

  {rid}_c : forward-only (causal) 0.5 Hz high-pass + EXPANDING-window standardisation
            (statistics of all samples seen so far; the first 2 s use the statistics
            of the first 2 s, i.e. a 2 s start-up period).
  {rid}_b : forward-only (causal) 0.5 Hz high-pass + standardisation with FIXED
            statistics taken from the dog's anchor (first baseline) recording, i.e. the
            sensor scale is frozen once at the start of monitoring.

Also writes prep/anchors.json: dog -> anchor recording id.
No information from the future of a sample is used (apart from the 2 s start-up in
variant c and the anchor recording itself in variant b).
"""
import csv, glob, json, os
import numpy as np
from scipy.signal import butter, lfilter, lfilter_zi

D = '.'
BASE = f'{D}/data/cardiac-accel-canine-porcine/1.0.0/accelerometer_data'
FS = 500.0
WARM = int(2 * FS)

idx = list(csv.DictReader(open(f'{D}/prep/index.csv')))
paths = {}
for series in ['MK', 'MV']:
    for f in glob.glob(f'{BASE}/{series}/*/*/*.json') + glob.glob(f'{BASE}/{series}/*/*.json'):
        paths[os.path.basename(f).replace('.json', '')] = f


def hp_causal(x, fc=0.5, order=2):
    b, a = butter(order, fc / (FS / 2), 'high')
    zi = lfilter_zi(b, a) * x[0]
    y, _ = lfilter(b, a, x, zi=zi)
    return y


def expanding_norm(x):
    """x: (C,N). mean/std over samples [0..t]; first WARM samples use stats of [0..WARM)."""
    n = x.shape[1]
    k = np.arange(1, n + 1, dtype=np.float64)
    c1 = np.cumsum(x, axis=1, dtype=np.float64)
    c2 = np.cumsum(x.astype(np.float64) ** 2, axis=1)
    mu = c1 / k
    var = np.maximum(c2 / k - mu ** 2, 0)
    w = min(WARM, n) - 1
    mu[:, :w] = mu[:, [w]]
    var[:, :w] = var[:, [w]]
    return (x - mu) / (np.sqrt(var) + 1e-6)


def anchor_of(dog):
    recs = sorted(r['rid'] for r in idx if r['animal'] == dog and r['interv'] == 'baseline')
    if not recs:
        recs = sorted(r['rid'] for r in idx if r['animal'] == dog)
    return recs[0]


dogs = sorted(set(r['animal'] for r in idx))
anchors = {d: anchor_of(d) for d in dogs}
json.dump(anchors, open(f'{D}/prep/anchors.json', 'w'), indent=1)

Z0 = np.load(f'{D}/prep/canine.npz')
hpc = {}
for r in idx:
    d = json.load(open(paths[r['rid']]))
    acc = np.stack([np.asarray(d[k], dtype=np.float64) for k in ('acc_x', 'acc_y', 'acc_z')])
    n = int(r['n'])
    acc = acc[:, :n]
    assert acc.shape[1] == Z0[f"{r['rid']}_lvp"].shape[0], r['rid']
    hpc[r['rid']] = np.stack([hp_causal(a) for a in acc])

out = {}
for r in idx:
    x = hpc[r['rid']]
    out[f"{r['rid']}_c"] = expanding_norm(x).astype(np.float32)
    xa = hpc[anchors[r['animal']]]
    mu = xa.mean(1, keepdims=True); sd = xa.std(1, keepdims=True) + 1e-6
    out[f"{r['rid']}_b"] = ((x - mu) / sd).astype(np.float32)
np.savez_compressed(f'{D}/prep/canine_rt.npz', **out)
sc = [float(out[f"{r['rid']}_b"].std()) for r in idx]
print('recordings', len(idx), 'anchored-scale std range %.2f..%.2f median %.2f' % (min(sc), max(sc), np.median(sc)))
