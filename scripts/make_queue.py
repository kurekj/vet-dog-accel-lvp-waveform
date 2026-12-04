"""Generate priority-ordered task lists for the two GPUs + CPU ridge queue."""
import csv

PREP = './prep'
PY = 'python'
D = '.'
idx = list(csv.DictReader(open(f'{PREP}/index.csv')))
dogs = sorted(set(r['animal'] for r in idx))
print('dogs:', dogs)

tasks = []  # (priority, cmd)
for d in dogs:
    tasks.append((0, f'{PY} {D}/train_lvp.py --model unett --fold {d} --seed 42 --noise-eval'))
for d in dogs:
    tasks.append((1, f'{PY} {D}/train_lvp.py --model unet --fold {d} --seed 42'))
    tasks.append((1, f'{PY} {D}/train_lvp.py --model lstm --fold {d} --seed 42'))
for d in dogs:
    tasks.append((2, f'{PY} {D}/train_cls.py --fold {d} --seed 42'))
for s in (43, 44):
    for d in dogs:
        tasks.append((3, f'{PY} {D}/train_lvp.py --model unett --fold {d} --seed {s}'))
for d in dogs:
    tasks.append((4, f'{PY} {D}/train_lvp.py --model unett --fold {d} --seed 42 --inputs acc_ecg'))
tasks.append((4, f'{PY} {D}/train_lvp.py --model unett --fold MKall --seed 42'))
tasks.append((4, f'{PY} {D}/train_lvp.py --model unet --fold MKall --seed 42'))
tasks.append((4, f'{PY} {D}/train_lvp.py --model lstm --fold MKall --seed 42'))
for inp in ('ax', 'ay', 'az'):
    for d in dogs:
        tasks.append((5, f'{PY} {D}/train_lvp.py --model unett --fold {d} --seed 42 --inputs {inp} --epochs 40'))
for w, st in ((1024, 256), (4096, 1024)):
    for d in dogs:
        tasks.append((6, f'{PY} {D}/train_lvp.py --model unett --fold {d} --seed 42 --win {w} --stride {st} --epochs 40'))
for fr in (0.25, 0.5):
    for d in dogs:
        tasks.append((7, f'{PY} {D}/train_lvp.py --model unett --fold {d} --seed 42 --frac {fr} --epochs 40'))

tasks.sort(key=lambda t: t[0])
half = [[], []]
for i, (p, c) in enumerate(tasks):
    half[i % 2].append(c)
for g in (0, 1):
    with open(f'{D}/queue_gpu{g}.txt', 'w') as fh:
        fh.write('\n'.join(half[g]) + '\n')
with open(f'{D}/queue_cpu.txt', 'w') as fh:
    for d in dogs + ['MKall']:
        fh.write(f'{PY} {D}/train_ridge.py --fold {d}\n')
print('gpu0:', len(half[0]), 'gpu1:', len(half[1]))
