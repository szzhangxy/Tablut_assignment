"""Does a bigger batch actually save time?  Measures forward cost vs batch size.

The training loop is forced to use ``batch = --envs``: one step can only feed the
states that all running games are in.  So "filling the batch" means raising
``--envs``, and the question is whether the fixed per-call overhead is large
enough to pay for it.

Also measures the Python-side cost (legal_mask), which grows linearly with the
number of games and does *not* get cheaper with a bigger batch.

    python -m tools.rl.batch_scaling
"""

import argparse
import time

import numpy as np
import torch

from .env import BatchEnv
from .model import TablutNet


def measure_forward(net, device, batch, reps=50):
    obs = torch.randn(batch, 16, 9, 9, device=device)
    mask = torch.ones(batch, 2592, dtype=torch.bool, device=device)
    ev = torch.cuda.Event(enable_timing=True) if device.type == 'cuda' else None
    with torch.no_grad():
        for _ in range(10):
            net(obs)
        times = []
        for _ in range(reps):
            if ev:
                ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
                ev0.record()
                net(obs)
                ev1.record()
                torch.cuda.synchronize()
                times.append(ev0.elapsed_time(ev1))
            else:
                t0 = time.perf_counter()
                net(obs)
                times.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(times))


def measure_mask(envs, reps=20):
    env = BatchEnv(envs)
    for _ in range(5):
        env.legal_mask()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        env.legal_mask()
        times.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(times))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--batches', type=int, nargs='+', default=[32, 64, 128, 256, 512])
    args = ap.parse_args(argv)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = TablutNet().to(device).eval()
    print('device:', device)
    print('\n--- forward: total vs per-sample ---')
    print('%8s %10s %12s %12s %8s' % ('batch', 'forward ms', 'us/sample', 'speedup', 'VRAM MB'))
    base = None
    for b in args.batches:
        ms = measure_forward(net, device, b)
        per = ms * 1e3 / b
        if base is None:
            base = per
        vram = torch.cuda.memory_allocated() / 1e6 if device.type == 'cuda' else 0.0
        print('%8d %10.2f %12.1f %11.2fx %8.0f'
              % (b, ms, per, base / per, vram))

    print('\n--- legal_mask (pure Python, grows with games) ---')
    print('%8s %12s %12s' % ('envs', 'mask ms', 'us/game'))
    first = None
    for b in args.batches:
        ms = measure_mask(b)
        per = ms * 1e3 / b
        if first is None:
            first = per
        print('%8d %12.2f %12.1f' % (b, ms, per))

    print('\n--- projected cost of one collection step (forward + mask + engine) ---')
    print('%8s %10s %12s %14s %14s' % ('envs', 'fwd ms', 'mask ms', 'total ms/step', 'us per half-move'))
    for b in args.batches:
        fwd = measure_forward(net, device, b)
        mask = measure_mask(b)
        engine = 0.87 * b / 64.0            # scales with games
        total = fwd + mask + engine
        print('%8d %10.2f %12.2f %14.2f %14.1f' % (b, fwd, mask, total, total * 1e3 / b))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
