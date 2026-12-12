import json, time
import numpy as np
import torch
import models

D = '.'
res = {}
for dev_name in ['cuda', 'cpu']:
    dev = torch.device(dev_name)
    m = models.build('unet', 3).to(dev).eval()
    x = torch.randn(1, 3, 2048, device=dev)
    with torch.no_grad():
        for _ in range(10):
            m(x)
        if dev_name == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(100):
            m(x)
        if dev_name == 'cuda':
            torch.cuda.synchronize()
        res[dev_name] = (time.perf_counter() - t0) / 100 * 1000
torch.set_num_threads(1)
m = models.build('unet', 3).eval()
x = torch.randn(1, 3, 2048)
with torch.no_grad():
    for _ in range(5):
        m(x)
    t0 = time.perf_counter()
    for _ in range(20):
        m(x)
    res['cpu_1thread'] = (time.perf_counter() - t0) / 20 * 1000
res['params_M'] = sum(p.numel() for p in m.parameters()) / 1e6
json.dump(res, open(f'{D}/analysis/latency.json', 'w'), indent=1)
print(res)
