"""R2, first stage: trainings and GPU evaluations with the width x1.5 configuration as main model, regenerated for the dogs listed in prep/index.csv (17).
Commands are those of the historical queue files of paper4/ (queue_gpu*, queue_unetseeds, queue_unetabl, queue_v2_*,
queue_seedw*, queue_v3, queue_v4, queue_v5, queue_r1, queue_r1b_*), in a priority order that finishes the width x1.5
configuration (prefix uwd, the main model of this first stage) first. Line format: marker|logname|command ; a task is skipped when its marker file exists."""
import csv
D = '.'; PY = 'python'
dogs = sorted({r['animal'] for r in csv.DictReader(open(f'{D}/prep/index.csv'))})
SEEDS = (42, 43, 44, 45, 46)
q1, q2, qc = [], [], []
def lvp(tag, args, script='train_lvp.py', q=q1):
    q.append(f'runs/{tag}/metrics.json|{tag}|{PY} {script} {args} --tag {tag}')
# P0 width x1.5 configuration (main model of this stage), 5 seeds
for s in SEEDS:
    for d in dogs: lvp(f'uwd_acc_f{d}_s{s}', f'--model unet --fold {d} --seed {s} --width 1.5')
# P1 causal-input variants, 5 seeds
for s in SEEDS:
    for v in 'cb':
        for d in dogs: lvp(f'uwd{v}_acc_f{d}_s{s}', f'--model unet --width 1.5 --fold {d} --seed {s} --rt {v}')
# P2 model families, seed 42, and the classifier
for d in dogs:
    lvp(f'unet_acc_f{d}_s42', f'--model unet --fold {d} --seed 42')
    lvp(f'unett_acc_f{d}_s42', f'--model unett --fold {d} --seed 42 --noise-eval')
    lvp(f'lstm_acc_f{d}_s42', f'--model lstm --fold {d} --seed 42')
    q1.append(f'runs/cls_f{d}_s42/metrics.json|cls_f{d}_s42|{PY} train_cls.py --fold {d} --seed 42')
# P3 amplitude-aware networks (exploratory), 5 seeds
for pre, extra in (('uwdr', ''), ('uwda', '--amp'), ('uwdn', '--norm bn')):
    for s in SEEDS:
        for d in dogs: lvp(f'{pre}_acc_f{d}_s{s}', f'--model unet --width 1.5 --fold {d} --seed {s} --rt b {extra}', 'train_rel.py')
# P4 design sweep (seed 42), SSL, width 2.0, cross-series
VAR = {'uk15': '--kernel 15', 'ue120': '--epochs 120', 'ujk': '--jerk', 'ust': '--stft 0.3', 'uht': '--hetero',
       'uem': '--ema 0.999', 'uk15em': '--kernel 15 --ema 0.999', 'uw20': '--width 2.0'}
for pre, args in VAR.items():
    for d in dogs: lvp(f'{pre}_acc_f{d}_s42', f'--model unet --fold {d} --seed 42 {args}')
for d in dogs:
    t = f'ussl_acc_f{d}_s42'
    q1.append(f'runs/{t}/metrics.json|{t}|{PY} ssl_pretrain.py --fold {d} && {PY} train_lvp.py --model unet --fold {d} --seed 42 --init {D}/ssl/ssl_f{d}.pt --tag {t}')
for m in ('unett', 'unet', 'lstm'): lvp(f'{m}_acc_fMKall_s42', f'--model {m} --fold MKall --seed 42')
lvp('uwd_acc_fMKall_s42', '--model unet --fold MKall --seed 42 --width 1.5')
# P5 seeds 43, 44 of the model families
for m in ('unet', 'unett', 'lstm'):
    for s in (43, 44):
        for d in dogs: lvp(f'{m}_acc_f{d}_s{s}', f'--model {m} --fold {d} --seed {s}')
# P6 ablations (default tags of train_lvp.py)
for m in ('unett', 'unet'):
    for d in dogs:
        ep = '' if m == 'unett' else ' --epochs 40'
        lvp(f'{m}_acc_ecg_f{d}_s42', f'--model {m} --fold {d} --seed 42 --inputs acc_ecg{ep}')
        for inp in ('ax', 'ay', 'az'): lvp(f'{m}_{inp}_f{d}_s42', f'--model {m} --fold {d} --seed 42 --inputs {inp} --epochs 40')
        for w, st in ((1024, 256), (4096, 1024)): lvp(f'{m}_acc_f{d}_s42_w{w}', f'--model {m} --fold {d} --seed 42 --win {w} --stride {st} --epochs 40')
        for fr in (0.25, 0.5): lvp(f'{m}_acc_f{d}_s42_fr{fr}', f'--model {m} --fold {d} --seed 42 --frac {fr} --epochs 40')
for d in dogs: lvp(f'utrtune_acc_f{d}_s42', f'--model unett --fold {d} --seed 42 --lr 2e-4 --epochs 120')
# ---- stage 2: needs checkpoints of stage 1
def pers(d, args, suffix): q2.append(f'personal/{d}{suffix}.json|pers_{d}{suffix}|{PY} personalize.py --dog {d} {args}')
for d in dogs: pers(d, '', '')
for s in range(5):
    for d in dogs: pers(d, f'--prefix uwd --width 1.5 --seed {s}', f'_uwd_s{s}')
for af in (0.25, 0.5):
    for d in dogs: pers(d, f'--prefix uwd --width 1.5 --seed 0 --adapt-frac {af}', f'_uwd_s0_af{af}')
for d in dogs: pers(d, '--prefix uwd --width 1.5 --seed 0 --epochs 10', '_uwd_s0_ep10')
for d in [x for x in dogs if x.startswith('MK')]:
    pers(d, f'--ckpt {D}/runs/uwd_acc_fMKall_s42/best.pt --prefix uwdx --width 1.5 --seed 0', '_uwdx_s0')
for d in dogs:
    t = f'usslq_acc_f{d}_s42_fr0.25'
    lvp(t, f'--model unet --fold {d} --seed 42 --frac 0.25 --epochs 40 --init {D}/ssl/ssl_f{d}.pt', q=q2)
q2 += [f'analysis/saliency.json|eval_saliency|{PY} eval_saliency.py',
       f'analysis/robust_unet.json|eval_noise_unet|{PY} eval_noise.py --prefix unet',
       f'analysis/robust_uwd.json|eval_noise_uwd|{PY} eval_noise.py --prefix uwd --width 1.5',
       f'analysis/cls_delta.json|cls_delta_lr|{PY} cls_delta.py',
       f'analysis/cls_delta_gbm.json|cls_delta_gbm|{PY} cls_delta.py --clf gbm']
for d in dogs + ['MKall']: qc.append(f'runs/ridge_f{d}/metrics.json|ridge_f{d}|{PY} train_ridge.py --fold {d}')
for n, q in (('queue_r2_1.txt', q1), ('queue_r2_2.txt', q2), ('queue_r2_cpu.txt', qc)):
    assert len({l.split('|')[0] for l in q}) == len(q), 'duplicate marker in ' + n
    assert all(l.count('|') == 2 for l in q)
    open(f'{D}/{n}', 'w').write('\n'.join(q) + '\n'); print(n, len(q))
