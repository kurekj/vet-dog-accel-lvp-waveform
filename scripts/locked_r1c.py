"""Post hoc within-dog trending re-analysis (plan written before the re-trained networks were scored; post hoc with respect to earlier results).
17 dogs (no MV19, MV20); anchor = first baseline (anchors.json); primary set = intervention recordings (non-baseline);
repeat baselines scored separately. Change = estimate minus MEASURED anchor (sys mmHg; dP/dtmax % of measured anchor).
Candidate: ridge, 19 features (all of delta_feat except acpk), anchor->recording pairs only, equal total weight per dog,
alpha by inner leave-one-dog-out with in-fold scaling and equal-dog MAE. Comparators: no change; cycle-length ridge;
frozen-anchor network (ensemble of the main configuration of this directory). PRIMARY endpoint: dP/dtmax MAE minus no-change, dog bootstrap."""
import sys, json, os
import numpy as np
# ANCHOR-FULL (the anchor recording contributes all its cycles).  T0 = 2048: first scored sample of every recording (same evaluation set as analyze_r1.py)
SRC = open('./delta_feat.py').read().split("KINDS = ['amp'")[0]
OUT = './analysis_r1c'
sys.argv = ['delta_feat', '--out', OUT, '--exclude', 'MV19,MV20']
exec(SRC)
RUNS = './runs'
F19 = [k for k in FN if k != 'acpk']; SETS = {'ridge19': F19, 'cycle': ['period']}
NA = [r for d in dogs for r in recs_of[d] if r != ANCH[d]]
an = np.array([META[r]['animal'] for r in NA]); iv = np.array([META[r]['interv'] for r in NA])
def anchor_pairs(dl, names):
    ix = [FN.index(n) for n in names]; X, Y1, Y2, G = [], [], [], []
    for d in dl:
        for r in recs_of[d]:
            if r == ANCH[d]: continue
            x, y1, y2 = pair(ANCH[d], r); X.append(x[ix]); Y1.append(y1); Y2.append(y2); G.append(d)
    return np.array(X), np.array(Y1), np.array(Y2), np.array(G)
def fit(Xa, ya, G, al):
    w = np.array([1.0 / np.sum(G == g) for g in G]); w *= len(w) / w.sum()
    sc = StandardScaler(with_mean=False).fit(Xa)
    return sc, Ridge(alpha=al, fit_intercept=False).fit(sc.transform(Xa), ya, sample_weight=w)
def choose(X, y, G):
    best, ba = 1e18, ALPHAS[0]
    for al in ALPHAS:
        e = []
        for g in np.unique(G):
            m = G != g; sc, md = fit(X[m], y[m], G[m], al); e.append(np.abs(md.predict(sc.transform(X[~m])) - y[~m]).mean())
        if np.mean(e) < best: best, ba = np.mean(e), al
    return ba
P = {}
for nm, names in SETS.items():
    ix = [FN.index(n) for n in names]; pr = {}
    for d in dogs:
        X, Y1, Y2, G = anchor_pairs([x for x in dogs if x != d], names)
        te = [r for r in recs_of[d] if r != ANCH[d]]
        if not te: continue
        Xt = np.array([pair(ANCH[d], r)[0][ix] for r in te])
        for q, y in (('dp', Y1), ('sys', Y2)):
            sc, md = fit(X, y, G, choose(X, y, G))
            for r, v in zip(te, md.predict(sc.transform(Xt))): pr.setdefault(r, {})[q] = float(np.exp(v))
    P[nm] = {r: (TRF[ANCH[META[r]['animal']]]['sys'] * pr[r]['sys'], TRF[ANCH[META[r]['animal']]]['dp'] * pr[r]['dp']) for r in pr}
# network: frozen-anchor calibration, recording means over reference beats; also clean-vs-original waveform comparison
def ens(prefix):
    o = {}
    for d in dogs:
        zs = [np.load(f'{RUNS}/{prefix}_acc_f{d}_s{s}/stitched.npz') for s in (42, 43, 44, 45, 46)]
        for r in recs_of[d]: o[r] = np.mean([z[r].astype(float) for z in zs], 0)
    return o
def beats(p, r, t0=2048):
    pl = lp(p, 30.0); dy = np.gradient(pl, 1 / FS); pk = Z[f'{r}_beats']
    return np.array([(pl[s:e].max(), dy[s:e].max(), s) for s, e in zip(pk[:-1], pk[1:]) if s >= t0 and int(.2 * FS) <= e - s <= int(1.5 * FS)])
def cal(y, p): 
    k = float(np.clip((y.std() + 1e-6) / (p.std() + 1e-6), .33, 3)); return k, float(y.mean() - k * p.mean())
W = {}; NN = {}; BEATS = {}
for pre in ('ue120', 'ue120'):
    E = ens(pre); Y = {r: Z[f'{r}_lvp'].astype(float) for r in E}
    per = {d: (np.abs(np.concatenate([E[r] - Y[r] for r in recs_of[d]])).mean(),
               np.corrcoef(np.concatenate([E[r] for r in recs_of[d]]), np.concatenate([Y[r] for r in recs_of[d]]))[0, 1]) for d in dogs}
    ab = {d: cal(Y[ANCH[d]], E[ANCH[d]]) for d in dogs}; NN[pre] = {}; T, Q, A_, Te, Pr, Ae = [], [], [], [], [], []
    for r in E:
        d = META[r]['animal']; k, b = ab[d]; B = beats(k * E[r] + b, r); t = TR[r]['beats']
        Bn = beats(k * E[r] + b, r, 0) if r == ANCH[d] else B
        NN[pre][r] = (Bn[:, 0].mean(), Bn[:, 1].mean())
        if r != ANCH[d]: T.append(t[:, :2]); Q.append(B[:, :2]); A_ += [d] * len(t)
        k2, b2 = cal(Y[r][:1000], E[r][:1000]); C = beats(k2 * E[r] + b2, r); m = C[:, 2] >= 1000
        Te.append(t[m, :2]); Pr.append(C[m, :2]); Ae += [d] * int(m.sum())
    T, Q, A_ = np.concatenate(T), np.concatenate(Q), np.array(A_); Te, Pr, Ae = np.concatenate(Te), np.concatenate(Pr), np.array(Ae)
    W[pre] = dict(dog_mae=float(np.mean([v[0] for v in per.values()])), dog_mae_sd=float(np.std([v[0] for v in per.values()])),
                  dog_r=float(np.mean([v[1] for v in per.values()])), dog_r_sd=float(np.std([v[1] for v in per.values()])),
                  per={d: list(map(float, v)) for d, v in per.items()},
                  base_sys=ccc(T[:, 0], Q[:, 0]), base_dp=ccc(T[:, 1], Q[:, 1]),
                  base_sys_ci=boot(A_, lambda m: ccc(T[m, 0], Q[m, 0])), base_dp_ci=boot(A_, lambda m: ccc(T[m, 1], Q[m, 1])),
                  rec_sys=ccc(Te[:, 0], Pr[:, 0]), rec_dp=ccc(Te[:, 1], Pr[:, 1]))
P['network'] = {r: NN['ue120'][r] for r in NA}; P['nochange'] = {r: (TRF[ANCH[META[r]['animal']]]['sys'], TRF[ANCH[META[r]['animal']]]['dp']) for r in NA}
# native definition of the network's change (estimate minus ESTIMATED anchor), declared sensitivity
NATIVE = {r: (NN['ue120'][r][0] - NN['ue120'][ANCH[META[r]['animal']]][0] + TRF[ANCH[META[r]['animal']]]['sys'],
              TRF[ANCH[META[r]['animal']]]['dp'] * NN['ue120'][r][1] / NN['ue120'][ANCH[META[r]['animal']]][1]) for r in NA}
P['network_native'] = NATIVE
ga = np.array([[TRF[ANCH[d]]['sys'], TRF[ANCH[d]]['dp']] for d in an]); gt = np.array([[TR[r]['sys'], TR[r]['dp']] for r in NA])
def ch(v): return v[:, 0] - ga[:, 0], 100 * (v[:, 1] / ga[:, 1] - 1)
ts, td = ch(gt); SETR = {'intervention': iv != 'baseline', 'repeat_baseline': iv == 'baseline', 'intervention_nodob': (iv != 'baseline') & ~np.isin(iv, ['dobutamine', 'lbbbdob'])}
S = {'waveform': W, 'n': {k: int(v.sum()) for k, v in SETR.items()}}
for nm, pp in P.items():
    es, ed = ch(np.array([pp[r] for r in NA]))
    for sn, mask in SETR.items():
        for q, t0, p0 in (('sys', ts, es), ('dp', td, ed)):
            t, p, a = t0[mask], p0[mask], an[mask]; al = np.arange(len(t))
            dm = lambda m: float(np.abs(p[m] - t[m]).mean() - np.abs(t[m]).mean())
            eq = lambda m: float(np.mean([np.abs(p[m][a[m] == d] - t[m][a[m] == d]).mean() - np.abs(t[m][a[m] == d]).mean() for d in np.unique(a[m])]))
            rr = lambda m: np.corrcoef(t[m], p[m])[0, 1] if p[m].std() > 0 else None
            S[f'{nm}_{sn}_{q}'] = dict(mae=float(np.abs(p - t).mean()), mae_null=float(np.abs(t).mean()), dmae=dm(al), dmae_ci=boot(a, dm), dmae_eqdog=eq(al),
                r=None if p.std() < 1e-9 else float(rr(al)), r_ci=None if p.std() < 1e-9 else boot(a, rr), slope=float(np.polyfit(t, p, 1)[0]))
json.dump(S, open(f'{OUT}/locked.json', 'w'), indent=1)
for k, v in S.items():
    print(k, v if k != 'waveform' else {p: {q: w for q, w in x.items() if q != 'per'} for p, x in v.items()})
