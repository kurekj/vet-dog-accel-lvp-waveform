"""Does the trained network respond to the amplitude of its input?  (R1b)
For every fold model of a prefix (seed 42) the accelerometer input of the test dog's recordings is
multiplied by k and the change of the estimate is measured:  ratio of the SD of the output (k vs 1)
and shift of its mean.  A network that cannot see amplitude returns ~1 and ~0 for every k."""
import argparse, csv, json, os, sys
import numpy as np, torch
P = argparse.ArgumentParser()
P.add_argument('--prefix', required=True); P.add_argument('--rt', default=None); P.add_argument('--norm', default='gn')
P.add_argument('--seed', type=int, default=42); P.add_argument('--out', default='./analysis_r1b')
A = P.parse_args()
os.environ['MODEL_NORM'] = A.norm
import models
D = '.'; WIN = 2048
idx = list(csv.DictReader(open(f'{D}/prep/index.csv')))
Z = np.load(f'{D}/prep/canine.npz'); ZR = np.load(f'{D}/prep/canine_rt.npz') if A.rt else None
dogs = sorted(set(r['animal'] for r in idx)); KS = [0.5, 0.71, 1.0, 1.41, 2.0]
def inp(rid):
    if A.rt:
        return ZR[f'{rid}_{A.rt}'].astype(np.float32)
    x = Z[f'{rid}_acc']; return ((x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)).astype(np.float32)
res = {k: [] for k in KS}
for d in dogs:
    m = models.build('unet', 3, k=7, width=1.5, out=1).cuda()
    m.load_state_dict(torch.load(f'{D}/runs/{A.prefix}_acc_f{d}_s{A.seed}/best.pt')); m.eval()
    for r in idx:
        if r['animal'] != d:
            continue
        x = inp(r['rid']); n = x.shape[1]
        xb = torch.from_numpy(np.stack([x[:, s:s + WIN] for s in range(0, n - WIN + 1, WIN // 2)])).cuda()
        with torch.no_grad():
            o = {k: m(xb * k).float().cpu().numpy() for k in KS}
        for k in KS:
            res[k].append((float(o[k].std() / (o[1.0].std() + 1e-9)), float((o[k].mean() - o[1.0].mean()) / (o[1.0].std() + 1e-9))))
S = dict(prefix=A.prefix, norm=A.norm, n_recs=len(res[1.0]))
for k in KS:
    a = np.array(res[k]); S['k%.2f' % k] = dict(sd_ratio_median=float(np.median(a[:, 0])), sd_ratio_iqr=[float(np.percentile(a[:, 0], 25)), float(np.percentile(a[:, 0], 75))],
                                                mean_shift_median=float(np.median(a[:, 1])))
    print(A.prefix, 'k=%.2f' % k, 'output SD ratio median %.3f (IQR %.3f-%.3f), mean shift %.3f SD' % (np.median(a[:, 0]), *S['k%.2f' % k]['sd_ratio_iqr'], np.median(a[:, 1])))
json.dump(S, open(f'{A.out}/amp_sens_{A.prefix}.json', 'w'), indent=1)
