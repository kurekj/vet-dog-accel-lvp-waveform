import csv, os
import numpy as np
from scipy.signal import butter, filtfilt

D = "."
FS = 500.0
idx = list(csv.DictReader(open(f"{D}/prep/index.csv")))
Z = np.load(f"{D}/prep/canine.npz")


def lp30(x):
    b, a = butter(4, 30.0 / (FS / 2), "low")
    return filtfilt(b, a, x)


def ccc(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return 2 * ((x - x.mean()) * (y - y.mean())).mean() / (x.var() + y.var() + (x.mean() - y.mean()) ** 2 + 1e-12)


for model in ["unet", "unett", "lstm"]:
    samp = []
    sys_t, sys_p, dp_t, dp_p = [], [], [], []
    for r in idx:
        tag = f"{model}_acc_f{r['animal']}_s42"
        f = f"{D}/runs/{tag}/stitched.npz"
        if not os.path.exists(f):
            continue
        st = np.load(f)
        if r["rid"] not in st:
            continue
        y = Z[f"{r['rid']}_lvp"].astype(float)
        p = st[r["rid"]].astype(float)
        k = int(2 * FS)
        g = np.clip((y[:k].std() + 1e-6) / (p[:k].std() + 1e-6), 0.33, 3.0)
        p = (p - p[:k].mean()) * g + y[:k].mean()
        samp.append(np.stack([y, p]))
        pk = Z[f"{r['rid']}_beats"]
        yl, pl = lp30(y), lp30(p)
        dpy, dpp = np.gradient(yl, 1 / FS), np.gradient(pl, 1 / FS)
        for b in range(len(pk) - 1):
            s0, e0 = pk[b], pk[b + 1]
            if e0 - s0 < int(0.2 * FS) or e0 - s0 > int(1.5 * FS):
                continue
            sys_t.append(yl[s0:e0].max()); sys_p.append(pl[s0:e0].max())
            dp_t.append(dpy[s0:e0].max()); dp_p.append(dpp[s0:e0].max())
    ay = np.concatenate(samp, 1)
    print(model, "cal-affine mae=%.2f r=%.3f sysCCC=%.3f dpmaxCCC=%.3f" %
          (np.abs(ay[0] - ay[1]).mean(), np.corrcoef(ay[0], ay[1])[0, 1],
           ccc(sys_t, sys_p), ccc(dp_t, dp_p)))
