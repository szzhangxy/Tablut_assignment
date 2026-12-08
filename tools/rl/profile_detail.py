"""Fine-grained timing of one PPO iteration, on an idle GPU.

Splits the two dominant stages into their sub-parts so the cost can be named:

* ``legal_mask``  -> buffer allocation, ``Engine.gen_moves``, index mapping
* ``forward``     -> trunk, policy head, value head (CUDA events per segment)
* ``update``      -> minibatch loop: forward, backward, Adam step, bookkeeping

    python -m tools.rl.profile_detail --envs 64 --steps 40 --iters 4
"""

import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F

from .env import ACTION_N, N_SQUARES, PAIR_TO_ACT, BatchEnv
from .model import TablutNet
from .opponents import make_bot
from .train_ppo import PPOTrainer, add_common_args


def cuda_timer(device):
    if device.type != 'cuda':
        return None
    return (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))


def span(ev, fn):
    """Run ``fn`` between two CUDA events and return seconds."""
    if ev is None:
        t0 = time.perf_counter()
        out = fn()
        return time.perf_counter() - t0, out
    ev[0].record()
    out = fn()
    ev[1].record()
    torch.cuda.synchronize()
    return ev[0].elapsed_time(ev[1]) / 1e3, out


def profile_legal_mask(env, reps=40):
    """Break the mask into allocation, move generation and index mapping."""
    dev_t, gen_t, map_t = 0.0, 0.0, 0.0
    n = env.n_envs
    for _ in range(5):                                   # warm up
        env.legal_mask()
    for _ in range(reps):
        t0 = time.perf_counter()
        mask = np.zeros((n, ACTION_N), dtype=bool)
        t1 = time.perf_counter()

        move_sets = []
        for i in range(n):
            if env.done[i]:
                move_sets.append(())
                continue
            move_sets.append(env.engines[i].gen_moves(bool(env.attacker_to_move[i])))
        t2 = time.perf_counter()

        for i in range(n):
            row = mask[i]
            for sr, t in move_sets[i]:
                row[PAIR_TO_ACT[sr * N_SQUARES + t]] = True
        t3 = time.perf_counter()

        dev_t += t1 - t0
        gen_t += t2 - t1
        map_t += t3 - t2
    return {'allocate': dev_t / reps, 'gen_moves': gen_t / reps,
            'index_map': map_t / reps}


def profile_forward(net, device, obs, reps=50):
    """Per-segment cost of the network forward pass (batch of envs)."""
    ev = cuda_timer(device)
    with torch.no_grad():
        for _ in range(10):
            net(obs)
        trunk_t, pol_t, val_t = 0.0, 0.0, 0.0
        for _ in range(reps):
            dt, h = span(ev, lambda: net.trunk(obs))
            trunk_t += dt
            dt, logits = span(ev, lambda: net.pol2(F.silu(net.pol1(h))).permute(0, 2, 3, 1).reshape(h.shape[0], -1))
            pol_t += dt
            dt, v = span(ev, lambda: torch.tanh(net.val3(F.silu(net.val2(F.silu(net.val1(h)).flatten(1))))))
            val_t += dt
    return {'trunk (stem + 4 resblocks)': trunk_t / reps,
            'policy head (2x1x1 conv + flatten)': pol_t / reps,
            'value head (1x1 conv + 2 linear)': val_t / reps}


def profile_update(trainer, buf, reps=3):
    """Cost split inside the gradient update."""
    cfg = trainer.cfg
    data = buf.compressed()
    n = data['action'].shape[0]
    obs, mask, act = data['obs'], data['mask'], data['action']
    order = torch.randperm(n, device=trainer.device)
    mb = cfg.minibatch
    ev = cuda_timer(trainer.device)

    fwd_t = bwd_t = opt_t = 0.0
    steps = 0
    trainer.net.train()
    for _ in range(reps):
        for start in range(0, n, mb):
            sel = order[start:start + mb]
            if sel.numel() < 2:
                continue
            dt, (logp, entropy, value) = span(
                ev, lambda: trainer.net.evaluate_actions(obs[sel], mask[sel], act[sel]))
            fwd_t += dt
            adv = torch.zeros_like(logp)
            loss = (-logp.mean() + 0.5 * F.mse_loss(value, torch.zeros_like(value))
                    - 0.01 * entropy.mean())
            trainer.opt.zero_grad(set_to_none=True)
            dt, _ = span(ev, loss.backward)
            bwd_t += dt
            dt, _ = span(ev, trainer.opt.step)
            opt_t += dt
            steps += 1
    return {'forward (fwd pass on 512)': fwd_t / steps,
            'backward': bwd_t / steps,
            'Adam step': opt_t / steps}, steps


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument('--steps', type=int, default=40)
    ap.add_argument('--reps', type=int, default=40)
    args = ap.parse_args(argv)
    args.iters = max(1, args.iters)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('device:', device)

    cfg = type('C', (), {k: v for k, v in vars(args).items()})()
    trainer = PPOTrainer(cfg)
    env = trainer.env
    net = trainer.net.eval()

    mask_parts = profile_legal_mask(env, reps=args.reps)
    total = sum(mask_parts.values())
    print('\n--- legal_mask: %.2f ms per step for %d games ---' % (total * 1e3, env.n_envs))
    for k, v in sorted(mask_parts.items(), key=lambda kv: -kv[1]):
        print('  %-12s %6.3f ms  %5.1f%%' % (k, v * 1e3, 100 * v / total))

    obs = torch.from_numpy(env.observe()).to(device)
    fwd_parts = profile_forward(net, device, obs)
    total = sum(fwd_parts.values())
    print('\n--- forward: %.2f ms per step (batch %d) ---' % (total * 1e3, env.n_envs))
    for k, v in sorted(fwd_parts.items(), key=lambda kv: -kv[1]):
        print('  %-34s %6.3f ms  %5.1f%%' % (k, v * 1e3, 100 * v / total))

    buf = trainer.collect()
    upd_parts, steps = profile_update(trainer, buf, reps=2)
    total = sum(upd_parts.values())
    print('\n--- update internals: %.2f ms per minibatch (x%d per iteration) ---'
          % (total * 1e3, steps))
    for k, v in sorted(upd_parts.items(), key=lambda kv: -kv[1]):
        print('  %-28s %6.3f ms  %5.1f%%' % (k, v * 1e3, 100 * v / total))

    bot = make_bot('greedy1')
    import random
    rng = random.Random(0)
    for _ in range(10):
        bot.act(env.engines[0], True, rng)
    t0 = time.perf_counter()
    for i in range(30):
        bot.act(env.engines[i % env.n_envs], bool(i % 2), rng)
    print('\n--- opponent bot ---')
    print('  greedy1 per move %.3f ms' % ((time.perf_counter() - t0) / 30 * 1e3))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
