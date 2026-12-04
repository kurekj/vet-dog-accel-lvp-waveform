"""Self-supervised masked-reconstruction pretraining on accelerometer (LODO-clean).

Trains UNet(cin=3, out=3) to reconstruct masked accelerometer segments using all
recordings EXCEPT the held-out test dog. Saves encoder-compatible weights.
"""
import argparse, csv, os
import numpy as np
import torch

import models

P = argparse.ArgumentParser()
P.add_argument('--fold', required=True)
P.add_argument('--epochs', type=int, default=40)
P.add_argument('--win', type=int, default=2048)
P.add_argument('--out', default='./ssl')
A = P.parse_args()

PREP = './prep'
torch.manual_seed(0); np.random.seed(0)
dev = 'cuda'
os.makedirs(A.out, exist_ok=True)
ck = f'{A.out}/ssl_f{A.fold}.pt'
if os.path.exists(ck):
    print('exists', ck); raise SystemExit

idx = list(csv.DictReader(open(f'{PREP}/index.csv')))
Z = np.load(f'{PREP}/canine.npz')
xs = []
for r in idx:
    if r['animal'] == A.fold:
        continue
    acc = Z[f"{r['rid']}_acc"]
    mu = acc.mean(1, keepdims=True); sd = acc.std(1, keepdims=True) + 1e-6
    x = (acc - mu) / sd
    for s in range(0, x.shape[1] - A.win + 1, 512):
        xs.append(x[:, s:s + A.win])
X = torch.from_numpy(np.stack(xs).astype(np.float32))
print('ssl windows', X.shape, flush=True)

model = models.build('unet', 3, out=3).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
steps = max(1, len(X) // 64)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=A.epochs * steps)

for ep in range(A.epochs):
    model.train()
    perm = torch.randperm(len(X))
    tot = 0.0
    for i in range(0, len(perm) - 63, 64):
        xb = X[perm[i:i + 64]].to(dev)
        mask = torch.zeros_like(xb[:, :1])
        for _ in range(8):                       # 8 chunks x 100 samples ~ 39% masked
            st = torch.randint(0, A.win - 100, (xb.size(0),), device=dev)
            for b in range(xb.size(0)):
                mask[b, 0, st[b]:st[b] + 100] = 1
        xin = xb * (1 - mask)
        with torch.autocast('cuda', torch.bfloat16):
            rec = model(xin)
            loss = ((rec - xb).abs() * mask).sum() / (mask.sum() * 3 + 1e-6)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        tot += loss.item()
    if ep % 10 == 0 or ep == A.epochs - 1:
        print(f'ep {ep} loss {tot / steps:.4f}', flush=True)

sd_ = {k: v for k, v in model.state_dict().items() if not k.startswith('head.')}
torch.save(sd_, ck)
print('saved', ck)
