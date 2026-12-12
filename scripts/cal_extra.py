"""Post-hoc 2-point calibrated metrics: (a) per-model LODO, (b) cross-series MKall."""
import csv, json, os
import numpy as np

D = '.'
FS = 500.0
idx = list(csv.DictReader(open(f'{D}/prep/index.csv')))
Z = np.load(f'{D}/prep/canine.npz')
dogs = sorted(set(r['animal'] for r in idx))


def cal_metrics(rec_pred_pairs):
    samp = []
    for y, p in rec_pred_pairs:
        k = int(2 * FS)
        g = float(np.clip((y[:k].std() + 1e-6) / (p[:k].std() + 1e-6), 0.33, 3.0))
        p = (p - p[:k].mean()) * g + y[:k].mean()
        samp.append(np.stack([y, p]))
    ay = np.concatenate(samp, 1)
    return dict(mae=float(np.abs(ay[0] - ay[1]).mean()),
                r=float(np.corrcoef(ay[0], ay[1])[0, 1]))


out = {}
# (a) LODO calibrated per model
for model in ['unet', 'unett', 'lstm', 'ue120']:
    pairs = []
    for r in idx:
        f = f"{D}/runs/{model}_acc_f{r['animal']}_s42/stitched.npz"
        if not os.path.exists(f):
            continue
        st = np.load(f)
        if r['rid'] in st:
            pairs.append((Z[f"{r['rid']}_lvp"].astype(float), st[r['rid']].astype(float)))
    if pairs:
        out[f'lodo_{model}'] = cal_metrics(pairs)
        print('lodo', model, out[f'lodo_{model}'])

# (b) cross-series calibrated
for model in ['unet', 'unett', 'lstm', 'ue120']:
    f = f'{D}/runs/{model}_acc_fMKall_s42/stitched.npz'
    if not os.path.exists(f):
        continue
    st = np.load(f)
    pairs = [(Z[f"{r['rid']}_lvp"].astype(float), st[r['rid']].astype(float))
             for r in idx if r['rid'] in st]
    if pairs:
        out[f'cross_{model}'] = cal_metrics(pairs)
        print('cross', model, out[f'cross_{model}'])

json.dump(out, open(f'{D}/analysis/cal_extra.json', 'w'), indent=1)
