"""Classical baseline: ridge regression from lagged accelerometer context to LVP sample."""
import argparse, csv, json, os
import numpy as np
from sklearn.linear_model import Ridge

P = argparse.ArgumentParser()
P.add_argument('--fold', required=True)
P.add_argument('--ctx', type=int, default=125, help='half-context samples (0.25 s)')
P.add_argument('--ds', type=int, default=5, help='lag downsample step')
P.add_argument('--out', default='./runs')
A = P.parse_args()

PREP = './prep'
idx = list(csv.DictReader(open(f'{PREP}/index.csv')))
Z = np.load(f'{PREP}/canine.npz')
dogs = sorted(set(r['animal'] for r in idx))
test_dogs = [d for d in dogs if d.startswith('MK')] if A.fold == 'MKall' else [A.fold]
train_dogs = [d for d in dogs if d not in test_dogs]

lags = np.arange(-A.ctx, A.ctx + 1, A.ds)


def feats(rid, sub=4):
    acc = Z[f'{rid}_acc']
    mu = acc.mean(1, keepdims=True); sd = acc.std(1, keepdims=True) + 1e-6
    acc = (acc - mu) / sd
    y = Z[f'{rid}_lvp']
    n = acc.shape[1]
    pos = np.arange(A.ctx, n - A.ctx, sub)
    F = np.empty((len(pos), 3 * len(lags)), np.float32)
    for j, L in enumerate(lags):
        F[:, j::len(lags)] = acc[:, pos + L].T
    return F, y[pos]

Xtr, Ytr = [], []
for r in idx:
    if r['animal'] in train_dogs:
        f, y = feats(r['rid'], sub=8)
        Xtr.append(f); Ytr.append(y)
Xtr = np.concatenate(Xtr); Ytr = np.concatenate(Ytr)
reg = Ridge(alpha=10.0).fit(Xtr, Ytr)

samp = []
for r in idx:
    if r['animal'] in test_dogs:
        f, y = feats(r['rid'], sub=1)
        p = reg.predict(f)
        samp.append(np.stack([y, p]))
allyp = np.concatenate(samp, axis=1)
mets = dict(mae=float(np.abs(allyp[0] - allyp[1]).mean()),
            rmse=float(np.sqrt(((allyp[0] - allyp[1]) ** 2).mean())),
            r=float(np.corrcoef(allyp[0], allyp[1])[0, 1]), n=int(allyp.shape[1]))
outdir = os.path.join(A.out, f'ridge_f{A.fold}')
os.makedirs(outdir, exist_ok=True)
json.dump(dict(fold=A.fold, test=mets), open(f'{outdir}/metrics.json', 'w'), indent=1)
print(A.fold, mets, flush=True)
