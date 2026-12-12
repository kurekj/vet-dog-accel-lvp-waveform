"""Train/evaluate LVP waveform estimation from epicardial accelerometer (one LODO fold).

Variant trained in units of the anchor recording of each dog.  Usage: train_rel.py --model unet --rt b --fold MV06 --seed 42 --tag <tag> [--amp] [--norm bn] ...
Writes <out>/<tag>/metrics.json, beats.csv, stitched.npz
"""
import argparse, csv, json, os, time
import numpy as np
import torch
import torch.nn as nn
from scipy.signal import butter, filtfilt

import sys
_n = [a for i, a in enumerate(sys.argv) if i > 0 and sys.argv[i - 1] == '--norm']
os.environ['MODEL_NORM'] = _n[0] if _n else 'gn'
import models

P = argparse.ArgumentParser()
P.add_argument('--model', default='unett')
P.add_argument('--fold', required=True, help='test dog id, e.g. MV06; or "MKall" for cross-series')
P.add_argument('--inputs', default='acc', choices=['acc', 'acc_ecg', 'ax', 'ay', 'az'])
P.add_argument('--seed', type=int, default=42)
P.add_argument('--win', type=int, default=2048)
P.add_argument('--stride', type=int, default=512)
P.add_argument('--frac', type=float, default=1.0, help='fraction of training dogs data')
P.add_argument('--epochs', type=int, default=60)
P.add_argument('--batch', type=int, default=64)
P.add_argument('--lr', type=float, default=None)
P.add_argument('--out', default='./runs')
P.add_argument('--tag', default=None)
P.add_argument('--noise-eval', action='store_true')
P.add_argument('--kernel', type=int, default=7)
P.add_argument('--width', type=float, default=1.0)
P.add_argument('--jerk', action='store_true', help='append derivative channels')
P.add_argument('--stft', type=float, default=0.0, help='spectral loss weight')
P.add_argument('--hetero', action='store_true', help='Laplace NLL head (mu, log-b)')
P.add_argument('--ema', type=float, default=0.0, help='EMA decay for eval weights, e.g. 0.999')
P.add_argument('--init', default=None, help='path to SSL-pretrained state dict')
P.add_argument('--exclude', default='', help='comma-separated dog ids removed from training and validation (sensitivity analysis)')
P.add_argument('--rt', default=None, choices=['c', 'b'],
               help='causal input conditioning from prep/canine_rt.npz: c=expanding norm, b=baseline-anchored norm')
P.add_argument('--tnorm', default='anchor', choices=['anchor', 'none'],
               help='anchor: the target is LVP in units of the dog\'s anchor (baseline) recording, '
                    '(lvp - mean_anchor) / sd_anchor; the network output is mapped back with the same two numbers, '
                    'i.e. one invasive calibration per dog')
P.add_argument('--gain-aug', type=float, default=0.0, help='half-range of the random input gain (train_lvp.py used 0.2 per channel)')
P.add_argument('--norm', default='gn', choices=['gn', 'bn'], help='normalisation layers of the U-Net')
P.add_argument('--amp', action='store_true',
               help='amplitude pathway: output = shape * exp(g) + o, with (g, o) from the log-RMS of the raw input window')
P.add_argument('--wd', type=float, default=5.0, help='weight of the first-difference loss term')
A = P.parse_args()
assert A.rt == 'b', 'train_rel.py requires baseline-anchored inputs (--rt b)'

FS = 500.0
PREP = './prep'
torch.manual_seed(A.seed); np.random.seed(A.seed)
dev = 'cuda'

tag = A.tag or f'{A.model}_{A.inputs}_f{A.fold}_s{A.seed}' + \
    (f'_w{A.win}' if A.win != 2048 else '') + (f'_fr{A.frac}' if A.frac != 1.0 else '')
outdir = os.path.join(A.out, tag)
os.makedirs(outdir, exist_ok=True)

# ---------------- data ----------------
idx = list(csv.DictReader(open(f'{PREP}/index.csv')))
Z = np.load(f'{PREP}/canine.npz')
ZR = np.load(f'{PREP}/canine_rt.npz') if A.rt else None
dogs = sorted(set(r['animal'] for r in idx))

if A.fold == 'MKall':
    test_dogs = [d for d in dogs if d.startswith('MK')]
    pool = [d for d in dogs if d.startswith('MV')]
else:
    assert A.fold in dogs, (A.fold, dogs)
    test_dogs = [A.fold]
    pool = [d for d in dogs if d not in test_dogs]
pool = [d for d in pool if d not in A.exclude.split(',')]
val_dog = pool[(pool.index(sorted(pool)[0]) + (dogs.index(test_dogs[0]) % len(pool)))]
train_dogs = [d for d in pool if d != val_dog]
if A.frac < 1.0:
    rng = np.random.RandomState(1234)
    k = max(2, int(round(A.frac * len(train_dogs))))
    train_dogs = sorted(rng.choice(train_dogs, size=k, replace=False).tolist())

CH = dict(acc=[0, 1, 2], acc_ecg=[0, 1, 2, 3], ax=[0], ay=[1], az=[2])[A.inputs]
cin = len(CH) * (2 if A.jerk else 1)


import json as _json
ANCH = _json.load(open(f'{PREP}/anchors.json'))
META = {r['rid']: r for r in idx}
TN = {}
for _d, _a in ANCH.items():              # offset and gain of the dog: mean and SD of its anchor recording
    _y = Z[f'{_a}_lvp'].astype(np.float64)
    TN[_d] = (float(_y.mean()), float(_y.std()) + 1e-6) if A.tnorm == 'anchor' else (0.0, 1.0)


def rec_tensor(rid):
    if A.rt:                             # causal, baseline-anchored accelerometer input
        assert A.inputs == 'acc' and not A.jerk
        mu_a, sd_a = TN[META[rid]['animal']]
        return ZR[f'{rid}_{A.rt}'].astype(np.float32), ((Z[f'{rid}_lvp'].astype(np.float64) - mu_a) / sd_a).astype(np.float32)
    acc = Z[f'{rid}_acc']
    ecg = Z[f'{rid}_ecg'][None]
    x = np.concatenate([acc, ecg], 0)  # 4,N
    mu = x.mean(1, keepdims=True); sd = x.std(1, keepdims=True) + 1e-6
    x = ((x - mu) / sd)[CH]
    if A.jerk:
        j = np.gradient(x, axis=1)
        j = j / (j.std(1, keepdims=True) + 1e-6)
        x = np.concatenate([x, j], 0)
    y = Z[f'{rid}_lvp']
    return x.astype(np.float32), y.astype(np.float32)


def windows_for(dogset):
    xs, ys = [], []
    for r in idx:
        if r['animal'] not in dogset:
            continue
        x, y = rec_tensor(r['rid'])
        n = x.shape[1]
        for s in range(0, n - A.win + 1, A.stride):
            xs.append(x[:, s:s + A.win]); ys.append(y[s:s + A.win])
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))


Xtr, Ytr = windows_for(set(train_dogs))
Xva, Yva = windows_for({val_dog})
print(f'train {Xtr.shape} val {Xva.shape} test_dogs {test_dogs} val_dog {val_dog}', flush=True)



class AmpWrap(nn.Module):
    """U-Net (shape) with a scalar gain/offset predicted from the amplitude of the un-normalised input.
    The input is in units of the dog's baseline recording, so the features are log-ratios to baseline."""

    def __init__(self, net, cin):
        super().__init__()
        self.net = net
        self.mlp = nn.Sequential(nn.Linear(2 * cin + 2, 32), nn.SiLU(), nn.Linear(32, 2))
        nn.init.zeros_(self.mlp[-1].weight); nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x):
        x = x.float()
        d = x[:, :, 1:] - x[:, :, :-1]
        f = torch.cat([torch.log(x.std(2) + 1e-4), torch.log(d.std(2) + 1e-4),
                       torch.log(x.pow(2).sum(1).mean(1, keepdim=True).sqrt() + 1e-4),
                       torch.log(d.pow(2).sum(1).mean(1, keepdim=True).sqrt() + 1e-4)], 1)
        go = self.mlp(f)
        return self.net(x) * torch.exp(go[:, :1].clamp(-2, 2)) + go[:, 1:]


model = models.build(A.model, cin, k=A.kernel, width=A.width, out=(2 if A.hetero else 1))
if A.amp:
    model = AmpWrap(model, cin)
model = model.to(dev)
if A.init:
    sd_init = torch.load(A.init, map_location='cpu')
    own = model.state_dict()
    keep = {k: v for k, v in sd_init.items() if k in own and own[k].shape == v.shape}
    model.load_state_dict(keep, strict=False)
    print(f'init: loaded {len(keep)}/{len(own)} tensors from {A.init}', flush=True)
ema_model = None
if A.ema > 0:
    import copy
    ema_model = copy.deepcopy(model)
    for p_ in ema_model.parameters():
        p_.requires_grad_(False)
lr = A.lr or (5e-4 if A.model == 'unett' else 1e-3)
opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
steps = max(1, (len(Xtr) + A.batch - 1) // A.batch)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=A.epochs * steps)


def mu_of(h):
    return h[:, 0] if A.hetero else h


def loss_fn(h, y):
    if A.hetero:
        p, b = h[:, 0], h[:, 1].clamp(-6, 6)
        l1 = ((p - y).abs() * torch.exp(-b) + b).mean()
    else:
        p = h
        l1 = (p - y).abs().mean()
    ld = ((p[:, 1:] - p[:, :-1]) - (y[:, 1:] - y[:, :-1])).abs().mean()
    loss = l1 + A.wd * ld
    if A.stft > 0:
        w = torch.hann_window(256, device=p.device)
        sp = torch.stft(p.float(), 256, hop_length=64, window=w, return_complex=True).abs()
        sy = torch.stft(y.float(), 256, hop_length=64, window=w, return_complex=True).abs()
        loss = loss + A.stft * (sp - sy).abs().mean()
    return loss


def eval_net():
    return ema_model if ema_model is not None else model


def run_val():
    m = eval_net(); m.eval(); errs = []
    with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
        for i in range(0, len(Xva), 256):
            xb = Xva[i:i + 256].to(dev); yb = Yva[i:i + 256].to(dev)
            p = mu_of(m(xb))
            errs.append((p.float() - yb).abs().mean().item() * len(xb))
    return sum(errs) / len(Xva)


best = 1e9; t0 = time.time()
for ep in range(A.epochs):
    model.train()
    perm = torch.randperm(len(Xtr))
    for i in range(0, len(perm), A.batch):
        j = perm[i:i + A.batch]
        xb = Xtr[j].to(dev); yb = Ytr[j].to(dev)
        if A.gain_aug > 0:
            gain = (1 - A.gain_aug + 2 * A.gain_aug * torch.rand(xb.size(0), xb.size(1), 1, device=dev))
            xb = xb * gain
        with torch.autocast('cuda', torch.bfloat16):
            h = model(xb)
            loss = loss_fn(h.float(), yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if ema_model is not None:
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(A.ema).add_(pm, alpha=1 - A.ema)
                for be, bm in zip(ema_model.buffers(), model.buffers()):
                    be.copy_(bm)
    v = run_val()
    if v < best:
        best = v
        torch.save(eval_net().state_dict(), f'{outdir}/best.pt')
    if ep % 10 == 0 or ep == A.epochs - 1:
        print(f'ep {ep} val_mae {v:.3f} best {best:.3f} {time.time()-t0:.0f}s', flush=True)

model.load_state_dict(torch.load(f'{outdir}/best.pt'))
model.eval()


def lp30(x):
    b, a = butter(4, 30.0 / (FS / 2), 'low')
    return filtfilt(b, a, x)


def stitch(x):
    """Full-recording prediction: slide win with stride win//4, average overlaps."""
    n = x.shape[1]
    step = A.win // 4
    acc_p = np.zeros(n); acc_w = np.zeros(n); acc_s = np.zeros(n)
    starts = list(range(0, max(1, n - A.win + 1), step))
    if starts[-1] != n - A.win and n >= A.win:
        starts.append(n - A.win)
    with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
        for i in range(0, len(starts), 128):
            bs = starts[i:i + 128]
            xb = torch.from_numpy(np.stack([x[:, s:s + A.win] for s in bs])).to(dev)
            h = model(xb).float().cpu().numpy()
            for s, hi in zip(bs, h):
                if A.hetero:
                    acc_p[s:s + A.win] += hi[0]
                    acc_s[s:s + A.win] += np.exp(np.clip(hi[1], -6, 6))
                else:
                    acc_p[s:s + A.win] += hi
                acc_w[s:s + A.win] += 1
    mu = acc_p / np.maximum(acc_w, 1e-9)
    if A.hetero:
        return mu, acc_s / np.maximum(acc_w, 1e-9)
    return mu


def eval_dogs(noise_snr=None, drift=None):
    samp, beats = [], []
    stitched = {}
    for r in idx:
        if r['animal'] not in test_dogs:
            continue
        x, y = rec_tensor(r['rid'])
        y = Z[f"{r['rid']}_lvp"].astype(np.float32)          # scored in mmHg
        if noise_snr is not None:
            pw = (x ** 2).mean(); npow = pw / (10 ** (noise_snr / 10))
            x = x + np.random.RandomState(0).randn(*x.shape).astype(np.float32) * np.sqrt(npow)
        if drift is not None:
            t = np.arange(x.shape[1]) / FS
            x = x + (drift * np.sin(2 * np.pi * 0.3 * t)).astype(np.float32)[None]
        p = stitch(x)
        assert not A.hetero
        mu_a, sd_a = TN[r['animal']]
        p = p * sd_a + mu_a                                   # back to mmHg with the dog's baseline offset and gain
        if A.hetero:
            p, sig = p
            stitched[r['rid'] + '_sigma'] = sig.astype(np.float32)
        stitched[r['rid']] = p.astype(np.float32)
        samp.append(np.stack([y, p]))
        pk = Z[f"{r['rid']}_beats"]
        yl = lp30(y.astype(float)); pl = lp30(p)
        dpy = np.gradient(yl, 1 / FS); dpp = np.gradient(pl, 1 / FS)
        for b in range(len(pk) - 1):
            s, e = pk[b], pk[b + 1]
            if e - s < int(0.2 * FS) or e - s > int(1.5 * FS):
                continue
            beats.append(dict(rid=r['rid'], animal=r['animal'], interv=r['interv'], beat=b,
                              sys_t=float(yl[s:e].max()), sys_p=float(pl[s:e].max()),
                              dia_t=float(yl[s:e].min()), dia_p=float(pl[s:e].min()),
                              dpmax_t=float(dpy[s:e].max()), dpmax_p=float(dpp[s:e].max()),
                              dpmin_t=float(dpy[s:e].min()), dpmin_p=float(dpp[s:e].min())))
    allyp = np.concatenate(samp, axis=1)
    mae = float(np.abs(allyp[0] - allyp[1]).mean())
    rmse = float(np.sqrt(((allyp[0] - allyp[1]) ** 2).mean()))
    r_p = float(np.corrcoef(allyp[0], allyp[1])[0, 1])
    return dict(mae=mae, rmse=rmse, r=r_p, n_samples=int(allyp.shape[1]), n_beats=len(beats)), beats, stitched


mets, beats, stitched = eval_dogs()
with open(f'{outdir}/beats.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(beats[0].keys())); w.writeheader(); w.writerows(beats)
np.savez_compressed(f'{outdir}/stitched.npz', **stitched)

res = dict(vars(A), val_dog=val_dog, train_dogs=train_dogs, best_val=best,
           test=mets, train_windows=int(len(Xtr)),
           params=sum(p.numel() for p in model.parameters()))
if A.noise_eval:
    for snr in [20, 10, 5, 0]:
        m, _, _ = eval_dogs(noise_snr=snr)
        res[f'test_snr{snr}'] = m
    for dr in [1.0, 3.0]:
        m, _, _ = eval_dogs(drift=dr)
        res[f'test_drift{dr}'] = m
json.dump(res, open(f'{outdir}/metrics.json', 'w'), indent=1)
print('TEST', mets, flush=True)
