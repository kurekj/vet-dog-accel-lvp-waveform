"""Control analyses (post hoc with respect to the main results; the protocol of the controls was fixed before their own results were seen).
A. anchor choice: once-per-dog calibration of the ue120 ensemble with the dog's anchor baseline drawn
   at random among all its baseline recordings (500 draws); no-change null scored identically.
B. feature model of delta_feat.py (same CV, ridge and gbr) with feature subsets:
   all / period (cycle length only) / noperiod (all but period, acpk).
C. the predictions of B scored on all non-anchor recordings and without dobutamine+lbbbdob
   (scoring only, training unchanged); within-dog permutation p of r (5000; one-sided).
"""
import sys, json, csv
import numpy as np
# ANCHOR-FULL (a recording used as anchor contributes all its cycles).  T0 = 2048: first scored sample of every recording (same evaluation set as analyze_r1.py)
SRC = open('./delta_feat.py').read().split("KINDS = ['amp'")[0]
OUT = './analysis_r1c'
sys.argv = ['delta_feat', '--out', OUT] + sys.argv[1:]
exec(SRC)
R = {'excluded': sorted(EXC)}
NAME = {'all': FN, 'period': ['period'], 'noperiod': [k for k in FN if k not in ('period', 'acpk')]}
NA = [r for d in dogs for r in recs_of[d] if r != ANCH[d]]
an = np.array([META[r]['animal'] for r in NA]); iv = np.array([META[r]['interv'] for r in NA])
g = lambda q: np.array([TR[r][q] for r in NA]); ga = lambda q: np.array([TRF[ANCH[d]][q] for d in an])
truth_d = {'dp': 100 * (g('dp') / ga('dp') - 1), 'sys': g('sys') - ga('sys')}
keep = {'all_recs': np.arange(len(NA)), 'no_dobutamine': np.where(~np.isin(iv, ['dobutamine', 'lbbbdob']))[0]}
def score(t, p, a):
    al = np.arange(len(t))
    r = lambda m: np.corrcoef(t[m], p[m])[0, 1] if p[m].std() > 0 and t[m].std() > 0 else None
    dm = lambda m: float(np.abs(p[m] - t[m]).mean() - np.abs(t[m]).mean())
    rng = np.random.RandomState(1); r0 = r(al); c = 0
    for _ in range(5000):
        q = p.copy()
        for d in np.unique(a):
            m = np.where(a == d)[0]; q[m] = p[rng.permutation(m)]
        c += np.corrcoef(t, q)[0, 1] >= r0
    return dict(n=len(t), r=float(r0), r_ci=boot(a, r), perm_p=(c + 1) / 5001, mae=float(np.abs(p - t).mean()),
                mae_null=float(np.abs(t).mean()), dmae=dm(al), dmae_ci=boot(a, dm))
for sub, names in NAME.items():
    ix = [FN.index(n) for n in names]
    for kind in ('ridge', 'gbr'):
        PR = {}
        for d in dogs:
            X, Y1, Y2, G = train_pairs([x for x in dogs if x != d]); a, te = test_pairs(d)
            if not te: continue
            Xt = np.array([t[1] for t in te])[:, ix]
            p1 = fit_predict(kind, X[:, ix], Y1, G, Xt); p2 = fit_predict(kind, X[:, ix], Y2, G, Xt)
            for t, u, v in zip(te, p1, p2): PR[t[0]] = (u, v)
        pd = {'dp': 100 * (np.exp([PR[r][0] for r in NA]) - 1), 'sys': ga('sys') * (np.exp([PR[r][1] for r in NA]) - 1)}
        for s, m in keep.items():
            for q in ('dp', 'sys'):
                R[f'B_{sub}_{kind}_{s}_{q}'] = score(truth_d[q][m], pd[q][m], an[m])
# A
runs = './runs'
raw = {}; stat = {}; RAWF = {}
for d in dogs:
    zs = [np.load(f'{runs}/ue120_acc_f{d}_s{s}/stitched.npz') for s in (42, 43, 44, 45, 46)]
    for r in recs_of[d]:
        p = np.mean([z[r].astype(float) for z in zs], 0); y = Z[f'{r}_lvp'].astype(float)
        stat[r] = (y.mean(), y.std(), p.mean(), p.std()); pl = lp(p, 30.0); dy = np.gradient(pl, 1 / FS)
        pk = Z[f'{r}_beats']; o = []
        for s, e in zip(pk[:-1], pk[1:]):
            if int(.2 * FS) <= e - s <= int(1.5 * FS): o.append((pl[s:e].max(), dy[s:e].max(), s))
        o = np.array(o); raw[r] = o[o[:, 2] >= 2048, :2]; RAWF[r] = o[:, :2]
bl = {d: [r for r in recs_of[d] if META[r]['interv'] == 'baseline'] for d in dogs}
def anch_eval(anc):
    T, P, N, dt, dp = [], [], [], [], []
    for d in dogs:
        a = anc[d]; ym, ys, pm, ps = stat[a]; k = float(np.clip(ys / ps, .33, 3)); b = ym - k * pm
        ref = TRF[a]['beats'][:, :2].mean(0); pa = (RAWF[a] * k + [b, 0]).mean(0)
        for r in recs_of[d]:
            if r == a: continue
            t = TR[r]['beats'][:, :2]; p = raw[r] * k + [b, 0]
            T.append(t); P.append(p); N.append(np.tile(ref, (len(t), 1)))
            dt.append([t[:, 0].mean() - ref[0], 100 * (t[:, 1].mean() / ref[1] - 1)]); dp.append([p[:, 0].mean() - pa[0], 100 * (p[:, 1].mean() / pa[1] - 1)])
    T, P, N, dt, dp = map(lambda v: np.concatenate(v) if np.ndim(v[0]) == 2 else np.array(v), (T, P, N, dt, dp))
    return [ccc(T[:, 0], P[:, 0]), ccc(T[:, 0], N[:, 0]), ccc(T[:, 1], P[:, 1]), ccc(T[:, 1], N[:, 1]),
            np.corrcoef(dt[:, 0], dp[:, 0])[0, 1], np.corrcoef(dt[:, 1], dp[:, 1])[0, 1]]
LAB = ['sys_ccc', 'sys_null', 'dp_ccc', 'dp_null', 'r_sys', 'r_dp']
R['A_default'] = dict(zip(LAB, map(float, anch_eval(ANCH))))
rng = np.random.RandomState(0)
V = np.array([anch_eval({d: bl[d][rng.randint(len(bl[d]))] for d in dogs}) for _ in range(500)])
R['A_random'] = {l: dict(median=float(np.median(V[:, i])), p2=float(np.percentile(V[:, i], 2.5)), p97=float(np.percentile(V[:, i], 97.5))) for i, l in enumerate(LAB)}
R['A_random']['frac_sys_above_null'] = float((V[:, 0] > V[:, 1]).mean()); R['A_random']['frac_dp_above_null'] = float((V[:, 2] > V[:, 3]).mean())
R['A_dogs_multi_baseline'] = sum(len(v) > 1 for v in bl.values())
json.dump(R, open(f'{OUT}/controls{SFX}.json', 'w'), indent=1)
for k, v in R.items(): print(k, v)
