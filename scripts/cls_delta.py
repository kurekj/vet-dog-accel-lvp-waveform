"""Reference-relative state recognition: linear probe on encoder embeddings expressed
as deltas from each dog's own baseline prototype. LODO over dogs; per-fold embeddings
come from that fold's regression model (which never saw the test dog).

Controls: identical probe on raw (absolute) embeddings.
Outputs window-level and recording-level metrics + per-window predictions.
"""
import csv, json, os
import numpy as np
import torch
import argparse
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
_A = argparse.ArgumentParser(); _A.add_argument('--clf', default='lr'); _A = _A.parse_args()
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

import models

D = '.'
FS = 500.0
WIN, STRIDE = 2048, 512
dev = 'cuda'
torch.manual_seed(0); np.random.seed(0)

idx = list(csv.DictReader(open(f'{D}/prep/index.csv')))
Z = np.load(f'{D}/prep/canine.npz')
dogs = sorted(set(r['animal'] for r in idx))
CLASSES = sorted(set(r['interv'] for r in idx))
ISCH = {'ischemia', 'lbbbisc'}


def windows_of(rid):
    acc = Z[f'{rid}_acc']
    mu = acc.mean(1, keepdims=True); sd = acc.std(1, keepdims=True) + 1e-6
    x = ((acc - mu) / sd).astype(np.float32)
    return [x[:, s:s + WIN] for s in range(0, x.shape[1] - WIN + 1, STRIDE)]


# window table: (dog, rid, interv, win_index_in_rec)
table = []
for r in idx:
    for wi, _ in enumerate(windows_of(r['rid'])):
        table.append((r['animal'], r['rid'], r['interv'], wi))
print('windows:', len(table))


def embed_all(model):
    embs = {}
    model.eval()
    for r in idx:
        ws = windows_of(r['rid'])
        if not ws:
            continue
        X = torch.from_numpy(np.stack(ws))
        out = []
        with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
            for i in range(0, len(X), 256):
                z = model.backbone_encode(X[i:i + 256].to(dev)) if hasattr(model, 'backbone_encode') \
                    else model.encode(X[i:i + 256].to(dev))
                out.append(z.float().mean(-1).cpu().numpy())
        embs[r['rid']] = np.concatenate(out)
    return embs


def proto_split(dog, embs):
    """Baseline prototype = first half of the dog's baseline windows; rest classifiable."""
    brs = sorted(r['rid'] for r in idx if r['animal'] == dog and r['interv'] == 'baseline')
    if not brs:
        brs = sorted(r['rid'] for r in idx if r['animal'] == dog)[:1]
    pool = [(rid, wi) for rid in brs for wi in range(len(embs[rid]))]
    half = max(1, len(pool) // 2)
    proto_ids = set(pool[:half])
    proto = np.mean([embs[rid][wi] for rid, wi in proto_ids], axis=0)
    return proto, proto_ids, set(brs)


EMB_CACHE = {}


def fold_embs(fold):
    if fold not in EMB_CACHE:
        ck = f'{D}/runs/ue120_acc_f{fold}_s42/best.pt'
        model = models.build('unet', 3, width=1.0).to(dev)
        model.load_state_dict(torch.load(ck))
        EMB_CACHE[fold] = embed_all(model)
        del model
    return EMB_CACHE[fold]


res = {}
rows_out = []
for feat_mode in ['delta', 'raw', 'both']:
    yt_all, yp_all, isch_t, isch_p, meta = [], [], [], [], []
    for fold in dogs:
        embs = fold_embs(fold)
        protos, proto_ids, base_rids = {}, {}, {}
        for d0 in dogs:
            protos[d0], proto_ids[d0], base_rids[d0] = proto_split(d0, embs)

        def feats(dog0, rid, wi):
            e = embs[rid][wi]
            if feat_mode == 'delta':
                return e - protos[dog0]
            if feat_mode == 'both':
                return np.concatenate([e, e - protos[dog0]])
            return e

        Xtr, ytr, Xte, yte, mte = [], [], [], [], []
        for dog0, rid, interv, wi in table:
            if (rid, wi) in proto_ids[dog0]:
                continue
            f = feats(dog0, rid, wi)
            lab = CLASSES.index(interv)
            if dog0 == fold:
                Xte.append(f); yte.append(lab); mte.append((rid, interv))
            else:
                Xtr.append(f); ytr.append(lab)
        sc = StandardScaler().fit(Xtr)
        if _A.clf == 'gbm':
            clf = HistGradientBoostingClassifier(max_iter=300, class_weight='balanced').fit(sc.transform(Xtr), ytr)
        else:
            clf = LogisticRegression(max_iter=2000, C=1.0, class_weight='balanced').fit(sc.transform(Xtr), ytr)
        P = clf.predict_proba(sc.transform(Xte))
        cols = clf.classes_
        pred = cols[P.argmax(1)]
        p_isch = P[:, [i for i, c in enumerate(cols) if CLASSES[c] in ISCH]].sum(1)
        yt_all += yte; yp_all += list(pred)
        isch_t += [int(CLASSES[l] in ISCH) for l in yte]
        isch_p += list(p_isch)
        for (rid, interv), pr, pi in zip(mte, pred, p_isch):
            rows_out.append(dict(mode=feat_mode, fold=fold, rid=rid, interv=interv,
                                 pred=CLASSES[pr], p_isch=round(float(pi), 4)))
        print(feat_mode, fold, 'n_test', len(yte), flush=True)

    m = dict(bal_acc=float(balanced_accuracy_score(yt_all, yp_all)),
             macro_f1=float(f1_score(yt_all, yp_all, average='macro')),
             n=len(yt_all))
    if len(set(isch_t)) > 1:
        m['auroc_isch'] = float(roc_auc_score(isch_t, isch_p))
    # recording-level aggregation (majority / mean prob)
    recs = {}
    for row in rows_out:
        if row['mode'] != feat_mode:
            continue
        recs.setdefault(row['rid'], []).append(row)
    rt, rp, rit, rip = [], [], [], []
    for rid, rr in recs.items():
        labs = [r0['pred'] for r0 in rr]
        rp.append(max(set(labs), key=labs.count))
        rt.append(rr[0]['interv'])
        rit.append(int(rr[0]['interv'] in ISCH))
        rip.append(float(np.mean([r0['p_isch'] for r0 in rr])))
    m['rec_bal_acc'] = float(balanced_accuracy_score(rt, rp))
    m['rec_macro_f1'] = float(f1_score(rt, rp, average='macro'))
    if len(set(rit)) > 1:
        m['rec_auroc_isch'] = float(roc_auc_score(rit, rip))
    m['n_rec'] = len(rt)
    res[feat_mode] = m
    print(feat_mode, m, flush=True)

json.dump(res, open(f'{D}/analysis/cls_delta.json' if _A.clf == 'lr' else f'{D}/analysis/cls_delta_gbm.json', 'w'), indent=1)
with open(f'{D}/analysis/cls_delta_preds.csv' if _A.clf == 'lr' else f'{D}/analysis/cls_delta_gbm_preds.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys()))
    w.writeheader(); w.writerows(rows_out)
print('saved cls_delta.json')
