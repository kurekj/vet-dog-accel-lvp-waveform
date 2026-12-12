"""R2, optional: the 120-epoch configuration (validation winner of the 17-dog sweep) in the same run families as the
width-1.5 configuration, so that either can serve as the main model. Seed 42 of ue120 comes from the sweep."""
import csv
D = '.'; PY = 'python'
dogs = sorted({r['animal'] for r in csv.DictReader(open(f'{D}/prep/index.csv'))})
SEEDS = (42, 43, 44, 45, 46); q1, q2 = [], []
def lvp(tag, args, script='train_lvp.py'): q1.append(f'runs/{tag}/metrics.json|{tag}|{PY} {script} {args} --epochs 120 --tag {tag}')
for s in SEEDS:
    for d in dogs: lvp(f'ue120_acc_f{d}_s{s}', f'--model unet --fold {d} --seed {s}')
for s in SEEDS:
    for v in 'cb':
        for d in dogs: lvp(f'ue120{v}_acc_f{d}_s{s}', f'--model unet --fold {d} --seed {s} --rt {v}')
for pre, extra in (('ue120r', ''), ('ue120a', '--amp'), ('ue120n', '--norm bn')):
    for s in SEEDS:
        for d in dogs: lvp(f'{pre}_acc_f{d}_s{s}', f'--model unet --fold {d} --seed {s} --rt b {extra}', 'train_rel.py')
def pers(d, args, suffix): q2.append(f'personal/{d}{suffix}.json|pers_{d}{suffix}|{PY} personalize.py --dog {d} --prefix ue120 {args}')
for s in range(5):
    for d in dogs: pers(d, f'--seed {s}', f'_ue120_s{s}')
for af in (0.25, 0.5):
    for d in dogs: pers(d, f'--seed 0 --adapt-frac {af}', f'_ue120_s0_af{af}')
for d in dogs: pers(d, '--seed 0 --epochs 10', '_ue120_s0_ep10')
for n, q in (('queue_e120_1.txt', q1), ('queue_e120_2.txt', q2)):
    assert len({l.split('|')[0] for l in q}) == len(q)
    open(f'{D}/{n}', 'w').write('\n'.join(q) + '\n'); print(n, len(q))
