"""Eval-only robustness sweep for trained folds (noise SNR + drift)."""
import argparse, csv, json, os
import numpy as np
import torch

import models

_P = argparse.ArgumentParser()
_P.add_argument('--prefix', default='unet')
_P.add_argument('--width', type=float, default=1.0)
_A = _P.parse_args()

D = '.'
FS = 500.0
WIN = 2048
dev = 'cuda'
idx = list(csv.DictReader(open(f'{D}/prep/index.csv')))
Z = np.load(f'{D}/prep/canine.npz')
dogs = sorted(set(r['animal'] for r in idx))


def rec_tensor(rid):
    acc = Z[f'{rid}_acc']
    mu = acc.mean(1, keepdims=True); sd = acc.std(1, keepdims=True) + 1e-6
    return ((acc - mu) / sd).astype(np.float32), Z[f'{rid}_lvp'].astype(np.float32)


def stitch(model, x):
    n = x.shape[1]
    step = WIN // 4
    acc_p = np.zeros(n); acc_w = np.zeros(n)
    starts = list(range(0, max(1, n - WIN + 1), step))
    if n >= WIN and starts[-1] != n - WIN:
        starts.append(n - WIN)
    with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
        for i in range(0, len(starts), 128):
            bs = starts[i:i + 128]
            xb = torch.from_numpy(np.stack([x[:, s:s + WIN] for s in bs])).to(dev)
            p = model(xb).float().cpu().numpy()
            for s, pi in zip(bs, p):
                acc_p[s:s + WIN] += pi; acc_w[s:s + WIN] += 1
    return acc_p / np.maximum(acc_w, 1e-9)


conds = [('clean', None, None)] + [(f'snr{s}', s, None) for s in (20, 10, 5, 0)] + \
    [(f'drift{d}', None, d) for d in (1.0, 3.0)]
errs = {c[0]: [] for c in conds}
for dog in dogs:
    ckpt = f'{D}/runs/{_A.prefix}_acc_f{dog}_s42/best.pt'
    if not os.path.exists(ckpt):
        continue
    model = models.build('unet', 3, width=_A.width).to(dev)
    model.load_state_dict(torch.load(ckpt))
    model.eval()
    for r in idx:
        if r['animal'] != dog:
            continue
        x0, y = rec_tensor(r['rid'])
        for name, snr, drift in conds:
            x = x0.copy()
            if snr is not None:
                pw = (x ** 2).mean(); npow = pw / (10 ** (snr / 10))
                x = x + np.random.RandomState(0).randn(*x.shape).astype(np.float32) * np.sqrt(npow)
            if drift is not None:
                t = np.arange(x.shape[1]) / FS
                x = x + (drift * np.sin(2 * np.pi * 0.3 * t)).astype(np.float32)[None]
            p = stitch(model, x)
            errs[name].append(np.abs(p - y))
res = {k: float(np.concatenate(v).mean()) for k, v in errs.items() if v}
os.makedirs(f'{D}/analysis', exist_ok=True)
json.dump(res, open(f'{D}/analysis/robust_{_A.prefix}.json', 'w'), indent=1)
print(res)
