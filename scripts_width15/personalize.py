"""One-recording personalisation: fine-tune the LODO model of a test dog on that
dog's baseline recording(s), evaluate on its remaining recordings.

Tiers reported: frozen vs personalised, each raw and with 2-s affine calibration.
Uses the plain U-Net LODO checkpoints (unet_acc_f{dog}_s42).
"""
import argparse, csv, json, os
import numpy as np
import torch
from scipy.signal import butter, filtfilt

import models

P = argparse.ArgumentParser()
P.add_argument('--dog', required=True)
P.add_argument('--epochs', type=int, default=40)
P.add_argument('--lr', type=float, default=1e-4)
P.add_argument('--win', type=int, default=2048)
P.add_argument('--out', default='./personal')
P.add_argument('--prefix', default='unet')
P.add_argument('--width', type=float, default=1.0)
P.add_argument('--seed', type=int, default=0)
P.add_argument('--ckpt', default=None, help='override checkpoint path')
P.add_argument('--adapt-frac', type=float, default=1.0, help='fraction of adaptation windows used')
A = P.parse_args()

D = '.'
FS = 500.0
torch.manual_seed(P.parse_known_args()[0].seed); np.random.seed(P.parse_known_args()[0].seed)
dev = 'cuda'
os.makedirs(A.out, exist_ok=True)

idx = list(csv.DictReader(open(f'{D}/prep/index.csv')))
Z = np.load(f'{D}/prep/canine.npz')
recs = [r for r in idx if r['animal'] == A.dog]
adapt = [r for r in recs if r['interv'] == 'baseline']
if not adapt:
    adapt = [sorted(recs, key=lambda r: r['rid'])[0]]
adapt_ids = {r['rid'] for r in adapt}
test = [r for r in recs if r['rid'] not in adapt_ids]
if not test:
    print(A.dog, 'no test recordings after holding out adaptation set'); raise SystemExit


def rec_tensor(rid):
    acc = Z[f'{rid}_acc']
    mu = acc.mean(1, keepdims=True); sd = acc.std(1, keepdims=True) + 1e-6
    return ((acc - mu) / sd).astype(np.float32), Z[f'{rid}_lvp'].astype(np.float32)


def lp30(x):
    b, a = butter(4, 30.0 / (FS / 2), 'low')
    return filtfilt(b, a, x)


def stitch(model, x):
    n = x.shape[1]; step = A.win // 4
    acc_p = np.zeros(n); acc_w = np.zeros(n)
    starts = list(range(0, max(1, n - A.win + 1), step))
    if n >= A.win and starts[-1] != n - A.win:
        starts.append(n - A.win)
    with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
        for i in range(0, len(starts), 128):
            bs = starts[i:i + 128]
            xb = torch.from_numpy(np.stack([x[:, s:s + A.win] for s in bs])).to(dev)
            p = model(xb).float().cpu().numpy()
            for s, pi in zip(bs, p):
                acc_p[s:s + A.win] += pi; acc_w[s:s + A.win] += 1
    return acc_p / np.maximum(acc_w, 1e-9)


def evaluate(model, cal):
    samp = []; beats = []
    for r in test:
        x, y = rec_tensor(r['rid'])
        p = stitch(model, x)
        if cal:
            k = int(2 * FS)
            g = float(np.clip((y[:k].std() + 1e-6) / (p[:k].std() + 1e-6), 0.33, 3.0))
            p = (p - p[:k].mean()) * g + y[:k].mean()
        samp.append(np.stack([y.astype(float), p]))
        pk = Z[f"{r['rid']}_beats"]
        yl, pl = lp30(y.astype(float)), lp30(p)
        dpy, dpp = np.gradient(yl, 1 / FS), np.gradient(pl, 1 / FS)
        for b in range(len(pk) - 1):
            s0, e0 = pk[b], pk[b + 1]
            if e0 - s0 < int(0.2 * FS) or e0 - s0 > int(1.5 * FS):
                continue
            beats.append(dict(rid=r['rid'], animal=A.dog, interv=r['interv'],
                              sys_t=float(yl[s0:e0].max()), sys_p=float(pl[s0:e0].max()),
                              dia_t=float(yl[s0:e0].min()), dia_p=float(pl[s0:e0].min()),
                              dpmax_t=float(dpy[s0:e0].max()), dpmax_p=float(dpp[s0:e0].max()),
                              dpmin_t=float(dpy[s0:e0].min()), dpmin_p=float(dpp[s0:e0].min())))
    ay = np.concatenate(samp, 1)
    met = dict(mae=float(np.abs(ay[0] - ay[1]).mean()), r=float(np.corrcoef(ay[0], ay[1])[0, 1]))
    return met, beats


ck = A.ckpt or f'{D}/runs/{A.prefix}_acc_f{A.dog}_s42/best.pt'
model = models.build('unet', 3, width=A.width).to(dev)
model.load_state_dict(torch.load(ck))
model.eval()

res = {'adapt_recs': sorted(adapt_ids), 'n_test_recs': len(test)}
res['frozen'], beats_f = evaluate(model, cal=False)
res['frozen_cal'], _ = evaluate(model, cal=True)

# fine-tune on adaptation recordings
xs, ys = [], []
for r in adapt:
    x, y = rec_tensor(r['rid'])
    for s in range(0, x.shape[1] - A.win + 1, 256):
        xs.append(x[:, s:s + A.win]); ys.append(y[s:s + A.win])
if not xs:
    print(A.dog, 'adaptation recording too short'); raise SystemExit
if A.adapt_frac < 1.0:
    keep = max(4, int(round(A.adapt_frac * len(xs))))
    xs, ys = xs[:keep], ys[:keep]
Xa = torch.from_numpy(np.stack(xs)); Ya = torch.from_numpy(np.stack(ys))
res['n_adapt_windows'] = int(len(Xa))
opt = torch.optim.AdamW(model.parameters(), lr=A.lr, weight_decay=1e-4)
model.train()
for ep in range(A.epochs):
    perm = torch.randperm(len(Xa))
    for i in range(0, len(perm), 32):
        j = perm[i:i + 32]
        xb = Xa[j].to(dev); yb = Ya[j].to(dev)
        gain = (0.9 + 0.2 * torch.rand(xb.size(0), xb.size(1), 1, device=dev))
        with torch.autocast('cuda', torch.bfloat16):
            p = model(xb * gain)
            l1 = (p.float() - yb).abs().mean()
            ld = ((p[:, 1:] - p[:, :-1]) - (yb[:, 1:] - yb[:, :-1])).abs().mean()
            loss = l1 + 5.0 * ld
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
model.eval()
res['personal'], beats_p = evaluate(model, cal=False)
res['personal_cal'], beats_pc = evaluate(model, cal=True)

suffix = '' if (A.prefix == 'unet' and A.seed == 0) else f'_{A.prefix}_s{A.seed}'
if A.adapt_frac < 1.0:
    suffix += f'_af{A.adapt_frac}'
if A.epochs != 40:
    suffix += f'_ep{A.epochs}'
json.dump(res, open(f'{A.out}/{A.dog}{suffix}.json', 'w'), indent=1)
stit = {}
for r in test:
    x, _ = rec_tensor(r['rid'])
    stit[r['rid']] = stitch(model, x).astype(np.float32)
np.savez_compressed(f'{A.out}/{A.dog}{suffix}_stitched.npz', **stit)
with open(f'{A.out}/{A.dog}{suffix}_beats_personal_cal.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(beats_pc[0].keys()))
    w.writeheader(); w.writerows(beats_pc)
with open(f'{A.out}/{A.dog}{suffix}_beats_frozen.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(beats_f[0].keys()))
    w.writeheader(); w.writerows(beats_f)
print(A.dog, {k: (round(v['mae'], 2) if isinstance(v, dict) and 'mae' in v else v)
              for k, v in res.items() if k.endswith(('frozen', 'cal', 'personal'))}, flush=True)
