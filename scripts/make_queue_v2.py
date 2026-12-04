"""Stage-1 v2 queues: variant sweep + SSL + personalisation + saliency."""
import csv

D = '.'
PY = 'python'
dogs = sorted(set(r['animal'] for r in csv.DictReader(open(f'{D}/prep/index.csv'))))

VAR = {
    'uk15':   '--kernel 15',
    'uwd':    '--width 1.5',
    'ue120':  '--epochs 120',
    'ujk':    '--jerk',
    'ust':    '--stft 0.3',
    'uht':    '--hetero',
    'uem':    '--ema 0.999',
    'uk15em': '--kernel 15 --ema 0.999',
}
tasks = []
for pref, args in VAR.items():
    for d in dogs:
        tasks.append(f'{PY} {D}/train_lvp.py --model unet --fold {d} --seed 42 {args} --tag {pref}_acc_f{d}_s42')
for d in dogs:
    tasks.append(f'{PY} {D}/ssl_pretrain.py --fold {d} && {PY} {D}/train_lvp.py --model unet --fold {d} --seed 42 --init {D}/ssl/ssl_f{d}.pt --tag ussl_acc_f{d}_s42')
for d in dogs:
    tasks.append(f'{PY} {D}/personalize.py --dog {d}')

shards = [[], [], [], []]
for i, t in enumerate(tasks):
    shards[i % 4].append(t)
shards[0].append(f'{PY} {D}/eval_saliency.py')
for i, s in enumerate(shards):
    open(f'{D}/queue_v2_{i}.txt', 'w').write('\n'.join(s) + '\n')
    print('v2 shard', i, len(s))
