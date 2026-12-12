"""Screen the canine recordings of the PhysioNet data set for shared pressure segments.
Each distinct window is attributed to the first recording in which it occurs; a pair is reported when a later
recording contains a window of an earlier one.
1. Every non-constant run of 250 consecutive pressure samples is looked up among the runs seen so far.
2. Constant runs are skipped. For each reported pair, the identical segment around the first shared
   run is extended in both directions, and the sample values of all five channels are compared (numerical equality).
Usage: python check_duplicates.py [data_directory] > duplicate_scan.txt"""
import glob, json, os, sys
import numpy as np

BASE = sys.argv[1] if len(sys.argv) > 1 else './data/cardiac-accel-canine-porcine/1.0.0/accelerometer_data'
CH = ['acc_x', 'acc_y', 'acc_z', 'lvp', 'ecg']; W = 250
rec = {}
for series in ['MK', 'MV']:
    for f in sorted(glob.glob(f'{BASE}/{series}/*/*/*.json')) + sorted(glob.glob(f'{BASE}/{series}/*/*.json')):
        d = json.load(open(f))
        rec[os.path.basename(f)[:-5]] = {c: np.asarray(d[c], dtype=np.float64) for c in CH if c in d}
print('recordings', len(rec), '| window', W, 'pressure samples')
seen, pairs = {}, {}
for name, d in rec.items():
    x = d['lvp']
    if len(x) < W:
        continue
    v = np.lib.stride_tricks.sliding_window_view(x, W)
    for i in range(len(v)):
        if v[i].min() == v[i].max():
            continue                                    # constant run, not informative
        h = v[i].tobytes()
        if h in seen and seen[h][0] != name:
            pairs.setdefault((seen[h][0], name), []).append((seen[h][1], i))
        else:
            seen.setdefault(h, (name, i))
print('pairs of recordings that share a window:', len(pairs))
for (a, b), hits in pairs.items():
    ia, ib = hits[0]; xa, xb = rec[a]['lvp'], rec[b]['lvp']
    while ia > 0 and ib > 0 and xa[ia - 1] == xb[ib - 1]:
        ia -= 1; ib -= 1
    n = 0
    while ia + n < len(xa) and ib + n < len(xb) and xa[ia + n] == xb[ib + n]:
        n += 1
    same = {c: bool(c in rec[a] and c in rec[b] and np.array_equal(rec[a][c][ia:ia + n], rec[b][c][ib:ib + n])) for c in CH}
    print(f'{a} [{ia}:{ia + n}] == {b} [{ib}:{ib + n}] | shared windows {len(hits)} | identical samples {n} '
          f'({n / 500:.1f} s) | lengths {len(xa)} and {len(xb)} | identical by channel {same}')
