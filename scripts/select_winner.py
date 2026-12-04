"""Pick the sweep winner by mean VALIDATION MAE (never test), write winner.json
and a seeds queue for the winning configuration."""
import glob, json, os
import numpy as np

D = '.'
PY = 'python'

VARIANTS = {
    'unet':   '',
    'uk15':   '--kernel 15',
    'uwd':    '--width 1.5',
    'ue120':  '--epochs 120',
    'ujk':    '--jerk',
    'ust':    '--stft 0.3',
    'uht':    '--hetero',
    'uem':    '--ema 0.999',
    'uk15em': '--kernel 15 --ema 0.999',
    'ussl':   'SSL',   # handled specially
}

dogs = sorted({os.path.basename(p).split('_f')[1].split('_s')[0]
               for p in glob.glob(f'{D}/runs/unet_acc_f*_s42') if 'MKall' not in p})

stats = {}
for pref in VARIANTS:
    vals = []
    for d in dogs:
        mj = f'{D}/runs/{pref}_acc_f{d}_s42/metrics.json'
        if os.path.exists(mj):
            try:
                vals.append(json.load(open(mj))['best_val'])
            except Exception:
                pass
    if len(vals) >= 15:
        stats[pref] = (float(np.mean(vals)), len(vals))
        print(pref, 'val %.3f (n=%d)' % stats[pref])

base = stats.get('unet', (1e9, 0))[0]
winner = min(stats, key=lambda k: stats[k][0])
if stats[winner][0] > base - 0.3:   # parsimony: require a clear win
    winner = 'unet'
print('WINNER:', winner, stats.get(winner))

json.dump(dict(winner=winner, args=VARIANTS[winner], stats={k: v[0] for k, v in stats.items()}),
          open(f'{D}/winner.json', 'w'), indent=1)

lines = []
for s in (43, 44, 45, 46):
    for d in dogs:
        if os.path.exists(f'{D}/runs/{winner}_acc_f{d}_s{s}/metrics.json'):
            continue
        if winner == 'unet':
            cmd = f'{PY} {D}/train_lvp.py --model unet --fold {d} --seed {s}'
        elif winner == 'ussl':
            cmd = (f'{PY} {D}/train_lvp.py --model unet --fold {d} --seed {s} '
                   f'--init {D}/ssl/ssl_f{d}.pt --tag ussl_acc_f{d}_s{s}')
        else:
            cmd = (f'{PY} {D}/train_lvp.py --model unet --fold {d} --seed {s} '
                   f'{VARIANTS[winner]} --tag {winner}_acc_f{d}_s{s}')
        lines.append(cmd)
half = [lines[0::2], lines[1::2]]
for i, h in enumerate(half):
    open(f'{D}/queue_seedw{i}.txt', 'w').write('\n'.join(h) + '\n')
print('seed queue:', len(lines), 'tasks')
