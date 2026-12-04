"""Rebuild remaining queue -> 4 shards, skipping tasks whose metrics.json already exists."""
import os, re, sys

D = '.'


def tag_of(cmd):
    def a(flag, default=None):
        m = re.search(flag + r' (\S+)', cmd)
        return m.group(1) if m else default
    if 'train_ridge' in cmd:
        return 'ridge_f' + a('--fold')
    if 'train_cls' in cmd:
        return f"cls_f{a('--fold')}_s{a('--seed', '42')}"
    model = a('--model'); fold = a('--fold'); seed = a('--seed', '42')
    inputs = a('--inputs', 'acc'); win = a('--win', '2048'); frac = a('--frac', '1.0')
    tag = f'{model}_{inputs}_f{fold}_s{seed}'
    if win != '2048':
        tag += f'_w{win}'
    if frac != '1.0':
        tag += f'_fr{frac}'
    return tag


lines = []
for q in ['queue_gpu0.txt', 'queue_gpu1.txt']:
    lines += [l.strip() for l in open(f'{D}/{q}') if l.strip()]
rem = [l for l in lines if not os.path.exists(f'{D}/runs/{tag_of(l)}/metrics.json')]
print(f'total {len(lines)} remaining {len(rem)}')
shards = [[], [], [], []]
for i, l in enumerate(rem):
    shards[i % 4].append(l)
for i, s in enumerate(shards):
    open(f'{D}/queue_shard{i}.txt', 'w').write('\n'.join(s) + '\n')
    print('shard', i, len(s))
