"""Streaming (real-time-compatible) inference for the revision (R1).

For every recording of every test dog, the fold's model(s) are applied to the most
recent 4.1 s window every HOP samples (default 16 = 32 ms) and the HOP output samples
that end L samples before the window end are emitted.  Every emitted sample therefore
depends on accelerometer samples no later than L + HOP - 1 samples after it (and at
least L samples after it): with L = 0 the look-ahead is at most 30 ms.
Start-up: no full window exists before 4.096 s; the estimate for the first window is
taken from that window in one piece (i.e. it becomes available at 4.096 s) and is
EXCLUDED from the streaming scores by analyze_r1.py.  End of recording: the last L
samples are taken from the final window and thus have less than L look-ahead.
Seed models are averaged (deep ensemble).

Usage: eval_stream.py --prefix ue120c --rt c        (causal inputs, expanding norm)
       eval_stream.py --prefix ue120b --rt b        (causal inputs, anchored norm)
       eval_stream.py --prefix ue120                (original inputs; inference-only ablation)
Writes analysis_r1/stream_{prefix}.npz with keys {rid}_L{L} and {rid}_ov (standard
overlap-averaged stitching of the same ensemble, for reference).
"""
import argparse, csv, os
import numpy as np
import torch

import models

P = argparse.ArgumentParser()
P.add_argument('--prefix', required=True)
P.add_argument('--rt', default=None, choices=['c', 'b'])
P.add_argument('--width', type=float, default=1.0)
P.add_argument('--seeds', default='42,43,44,45,46')
P.add_argument('--hop', type=int, default=16)
P.add_argument('--look', default='0,128,256')
A = P.parse_args()

D = '.'
WIN = 2048
dev = 'cuda'
OUT = f'{D}/analysis_r1'
os.makedirs(OUT, exist_ok=True)
idx = list(csv.DictReader(open(f'{D}/prep/index.csv')))
Z = np.load(f'{D}/prep/canine.npz')
ZR = np.load(f'{D}/prep/canine_rt.npz') if A.rt else None
dogs = sorted(set(r['animal'] for r in idx))
LOOK = [int(x) for x in A.look.split(',')]
SEEDS = [int(s) for s in A.seeds.split(',')]


def rec_input(rid):
    if A.rt:
        return ZR[f'{rid}_{A.rt}'].astype(np.float32)
    acc = Z[f'{rid}_acc']
    mu = acc.mean(1, keepdims=True); sd = acc.std(1, keepdims=True) + 1e-6
    return ((acc - mu) / sd).astype(np.float32)


def predict_windows(model, x, starts):
    out = []
    with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
        for i in range(0, len(starts), 128):
            xb = torch.from_numpy(np.stack([x[:, s:s + WIN] for s in starts[i:i + 128]])).to(dev)
            out.append(model(xb).float().cpu().numpy())
    return np.concatenate(out)


def stream_all(model, x):
    """one forward pass over all window positions, then assemble every look-ahead."""
    n = x.shape[1]
    ends = list(range(WIN, n + 1, A.hop))
    if ends[-1] != n:
        ends.append(n)
    pw = predict_windows(model, x, [e - WIN for e in ends])
    res_ = {}
    for L in LOOK:
        out = np.zeros(n); filled = 0
        for e, p in zip(ends, pw):
            hi = n if e == n else e - L
            if hi > filled:
                out[filled:hi] = p[filled - (e - WIN):hi - (e - WIN)]
                filled = hi
        assert filled == n
        res_[L] = out
    return res_


def overlap(model, x):
    n = x.shape[1]; step = WIN // 4
    starts = list(range(0, max(1, n - WIN + 1), step))
    if starts[-1] != n - WIN:
        starts.append(n - WIN)
    pw = predict_windows(model, x, starts)
    acc = np.zeros(n); w = np.zeros(n)
    for s, p in zip(starts, pw):
        acc[s:s + WIN] += p; w[s:s + WIN] += 1
    return acc / np.maximum(w, 1e-9)


res = {}
nseed = {}
for dog in dogs:
    ms = []
    for s in SEEDS:
        ck = f'{D}/runs/{A.prefix}_acc_f{dog}_s{s}/best.pt'
        if os.path.exists(ck) and os.path.exists(os.path.dirname(ck) + '/metrics.json'):
            m = models.build('unet', 3, width=A.width).to(dev)
            m.load_state_dict(torch.load(ck)); m.eval()
            ms.append(m)
    if not ms:
        print(dog, 'no checkpoints'); continue
    nseed[dog] = len(ms)
    for r in idx:
        if r['animal'] != dog:
            continue
        x = rec_input(r['rid'])
        sa = [stream_all(m, x) for m in ms]
        for L in LOOK:
            res[f"{r['rid']}_L{L}"] = np.mean([s_[L] for s_ in sa], axis=0).astype(np.float32)
        res[f"{r['rid']}_ov"] = np.mean([overlap(m, x) for m in ms], axis=0).astype(np.float32)
    print(dog, 'seeds', len(ms), flush=True)
    del ms
np.savez_compressed(f'{OUT}/stream_{A.prefix}.npz', **res)
import json
json.dump(dict(seeds=nseed, hop=A.hop, look=LOOK, win=WIN), open(f'{OUT}/stream_{A.prefix}_seeds.json', 'w'))
print('saved', f'{OUT}/stream_{A.prefix}.npz', 'min seeds', min(nseed.values()), 'max', max(nseed.values()))
