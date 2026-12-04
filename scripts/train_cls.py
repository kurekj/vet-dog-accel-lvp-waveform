"""Intervention-state recognition from epicardial accelerometer windows (LODO fold).

Binary clinical target: acute ischemia (ischemia / lbbbisc) vs non-ischemic states,
plus full multiclass over intervention labels present in the training set.
"""
import argparse, csv, json, os, time
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, f1_score

import models

P = argparse.ArgumentParser()
P.add_argument('--fold', required=True)
P.add_argument('--seed', type=int, default=42)
P.add_argument('--win', type=int, default=2048)
P.add_argument('--stride', type=int, default=512)
P.add_argument('--epochs', type=int, default=50)
P.add_argument('--batch', type=int, default=64)
P.add_argument('--out', default='./runs')
A = P.parse_args()

PREP = './prep'
torch.manual_seed(A.seed); np.random.seed(A.seed)
dev = 'cuda'
idx = list(csv.DictReader(open(f'{PREP}/index.csv')))
Z = np.load(f'{PREP}/canine.npz')
dogs = sorted(set(r['animal'] for r in idx))
assert A.fold in dogs
pool = [d for d in dogs if d != A.fold]
val_dog = pool[dogs.index(A.fold) % len(pool)]
train_dogs = [d for d in pool if d != val_dog]

CLASSES = sorted(set(r['interv'] for r in idx))
ISCH = {'ischemia', 'lbbbisc'}


def wins(dogset):
    xs, ym, yb, meta = [], [], [], []
    for r in idx:
        if r['animal'] not in dogset:
            continue
        acc = Z[f"{r['rid']}_acc"]
        mu = acc.mean(1, keepdims=True); sd = acc.std(1, keepdims=True) + 1e-6
        x = (acc - mu) / sd
        n = x.shape[1]
        for s in range(0, n - A.win + 1, A.stride):
            xs.append(x[:, s:s + A.win])
            ym.append(CLASSES.index(r['interv']))
            yb.append(int(r['interv'] in ISCH))
            meta.append((r['rid'], r['animal'], r['interv']))
    return (torch.from_numpy(np.stack(xs).astype(np.float32)),
            torch.tensor(ym), torch.tensor(yb), meta)


Xtr, Mtr, Btr, _ = wins(set(train_dogs))
Xva, Mva, Bva, _ = wins({val_dog})
Xte, Mte, Bte, meta_te = wins({A.fold})
print(f'train {Xtr.shape} val {Xva.shape} test {Xte.shape}', flush=True)

model = models.Classifier(cin=3, nclass=len(CLASSES) + 1).to(dev)  # +1: last logit = binary ischemia
opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
steps = max(1, (len(Xtr) + A.batch - 1) // A.batch)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=5e-4, total_steps=A.epochs * steps)
ce = nn.CrossEntropyLoss()
bce = nn.BCEWithLogitsLoss()


def evaluate(X, M, B):
    model.eval(); logits = []
    with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
        for i in range(0, len(X), 256):
            logits.append(model(X[i:i + 256].to(dev)).float().cpu())
    L = torch.cat(logits)
    mc = L[:, :len(CLASSES)].argmax(1)
    pb = torch.sigmoid(L[:, -1])
    out = dict(bal_acc=float(balanced_accuracy_score(M, mc)),
               macro_f1=float(f1_score(M, mc, average='macro')))
    if len(set(B.tolist())) > 1:
        out['auroc_isch'] = float(roc_auc_score(B, pb))
    return out, mc.numpy(), pb.numpy()


best = -1; t0 = time.time()
for ep in range(A.epochs):
    model.train()
    perm = torch.randperm(len(Xtr))
    for i in range(0, len(perm), A.batch):
        j = perm[i:i + A.batch]
        xb = Xtr[j].to(dev)
        gain = (0.8 + 0.4 * torch.rand(xb.size(0), xb.size(1), 1, device=dev))
        xb = xb * gain
        with torch.autocast('cuda', torch.bfloat16):
            L = model(xb)
            loss = ce(L[:, :len(CLASSES)], Mtr[j].to(dev)) + bce(L[:, -1], Btr[j].float().to(dev))
        opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
    vm, _, _ = evaluate(Xva, Mva, Bva)
    score = vm['macro_f1']
    if score > best:
        best = score
        torch.save(model.state_dict(), f'/tmp/cls_{A.fold}_{A.seed}.pt')

model.load_state_dict(torch.load(f'/tmp/cls_{A.fold}_{A.seed}.pt'))
tm, mc, pb = evaluate(Xte, Mte, Bte)
outdir = os.path.join(A.out, f'cls_f{A.fold}_s{A.seed}')
os.makedirs(outdir, exist_ok=True)
with open(f'{outdir}/preds.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['rid', 'animal', 'interv', 'true_mc', 'pred_mc', 'p_isch', 'true_isch'])
    for (rid, an, iv), t, p, pi, tb in zip(meta_te, Mte.tolist(), mc.tolist(), pb.tolist(), Bte.tolist()):
        w.writerow([rid, an, iv, t, p, round(float(pi), 4), tb])
json.dump(dict(vars(A), classes=CLASSES, val_dog=val_dog, val_best=best, test=tm,
               n_test=len(Xte)), open(f'{outdir}/metrics.json', 'w'), indent=1)
print('TEST', tm, flush=True)
