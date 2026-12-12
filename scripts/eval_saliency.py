"""Occlusion saliency vs cardiac phase: which part of the accelerometer beat drives
the systolic-LVP / dP/dt_max estimate. Uses unet_acc_f{dog}_s42 checkpoints."""
import csv, json, os
import numpy as np
import torch
from scipy.signal import butter, filtfilt

import models

D = '.'
FS = 500.0
WIN = 2048
SEG = 64            # 128 ms occlusion segments
dev = 'cuda'
idx = list(csv.DictReader(open(f'{D}/prep/index.csv')))
Z = np.load(f'{D}/prep/canine.npz')
dogs = sorted(set(r['animal'] for r in idx))


def lp30t(p):
    b, a = butter(4, 30.0 / (FS / 2), 'low')
    return filtfilt(b, a, p)


phase_bins = np.arange(-200, 601, 50)   # ms relative to the dP/dt_max fiducial
acc_sys = [[] for _ in range(len(phase_bins) - 1)]
acc_dp = [[] for _ in range(len(phase_bins) - 1)]

for dog in dogs:
    ck = f'{D}/runs/unet_acc_f{dog}_s42/best.pt'
    if not os.path.exists(ck):
        continue
    model = models.build('unet', 3).to(dev)
    model.load_state_dict(torch.load(ck))
    model.eval()
    n_done = 0
    for r in idx:
        if r['animal'] != dog or n_done > 40:
            continue
        acc = Z[f"{r['rid']}_acc"]
        mu = acc.mean(1, keepdims=True); sd = acc.std(1, keepdims=True) + 1e-6
        x = ((acc - mu) / sd).astype(np.float32)
        pk = Z[f"{r['rid']}_beats"]
        for bi in range(1, len(pk) - 1):
            on = int(pk[bi]); nxt = int(pk[bi + 1])
            st = on - 512
            if st < 0 or st + WIN > x.shape[1] or nxt - on < 100 or nxt - on > 750:
                continue
            xw = x[:, st:st + WIN]
            xb = [xw]
            offs = []
            for s0 in range(0, WIN - SEG + 1, SEG):
                xo = xw.copy(); xo[:, s0:s0 + SEG] = 0
                xb.append(xo)
                offs.append(s0 + SEG // 2)
            with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
                p = model(torch.from_numpy(np.stack(xb)).to(dev)).float().cpu().numpy()
            b0, b1 = 512, 512 + (nxt - on)
            base = lp30t(p[0]); bsys = base[b0:b1].max()
            bdp = np.gradient(base, 1 / FS)[b0:b1].max()
            for k, off in enumerate(offs):
                ph = (off - 512) / FS * 1000.0
                j = np.searchsorted(phase_bins, ph) - 1
                if 0 <= j < len(acc_sys):
                    po = lp30t(p[k + 1])
                    acc_sys[j].append(abs(po[b0:b1].max() - bsys))
                    acc_dp[j].append(abs(np.gradient(po, 1 / FS)[b0:b1].max() - bdp))
            n_done += 1
    print(dog, 'beats used', n_done, flush=True)

out = dict(phase_ms=[float(0.5 * (phase_bins[i] + phase_bins[i + 1])) for i in range(len(phase_bins) - 1)],
           dsys=[float(np.median(v)) if v else None for v in acc_sys],
           ddp=[float(np.median(v)) if v else None for v in acc_dp],
           n=[len(v) for v in acc_sys])
os.makedirs(f'{D}/analysis', exist_ok=True)
json.dump(out, open(f'{D}/analysis/saliency.json', 'w'), indent=1)
print('saved saliency.json')
