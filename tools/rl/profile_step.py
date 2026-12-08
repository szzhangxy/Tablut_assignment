"""Where does one PPO iteration actually spend its time?

Run this while nothing else uses the GPU.  The earlier attempt in this project
was measured while training was running and every number came out ~10x too slow.

    python -m tools.rl.profile_step --run ppo-fixed --iters 5
"""

import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import symmetry as S
from .env import BatchEnv
from .model import TablutNet
from .opponents import make_bot
from .train_ppo import PPOTrainer, add_common_args


def synced():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def profile_collect(env, net, device, steps, use_d4=True, warmup=20):
    """Replays the collect loop with per-stage timers (no gradient, no buffer).

    GPU stages are timed with CUDA events: timing them with the host clock
    measures the synchronisation, not the kernel.
    """
    B = env.n_envs
    sq_inv = torch.as_tensor(S.SQ_PERM_INV, device=device)
    act_inv = torch.as_tensor(S.ACT_PERM_INV, device=device)
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)] if device.type == 'cuda' else None

    def run(n, record=None):
        acc = {k: 0.0 for k in ('observe', 'legal_mask', 'host_to_gpu', 'd4_transform',
                                'forward_sample', 'gpu_to_host', 'env_step', 'reset')}
        for _ in range(n):
            t0 = time.perf_counter()
            obs_np = env.observe()
            t1 = time.perf_counter()
            mask_np = env.legal_mask()
            t2 = time.perf_counter()
            obs = torch.from_numpy(obs_np).to(device)
            mask = torch.from_numpy(mask_np).to(device)
            t3 = time.perf_counter()

            orient = None
            if use_d4:
                orient = torch.randint(S.N_SYMMETRIES, (B,), device=device)
                obs = obs.reshape(B, 16, 81).gather(
                    2, sq_inv[orient][:, None, :].expand(-1, 16, -1)).reshape(B, 16, 9, 9)
                mask = mask.gather(1, act_inv[orient])
            t4 = time.perf_counter()

            if ev:
                ev[0].record()
            with torch.no_grad():
                logits, value = net(obs)
                logp = F.log_softmax(TablutNet.masked_logits(logits, mask), dim=1)
                act = torch.multinomial(logp.exp(), 1).squeeze(1)
            if ev:
                ev[1].record()
                torch.cuda.synchronize()
                gpu_ms = ev[0].elapsed_time(ev[1]) / 1e3
            else:
                gpu_ms = time.perf_counter() - t4
            t5 = time.perf_counter()

            action = act_inv[orient, act] if use_d4 else act
            host_actions = action.cpu().numpy().copy()
            t6 = time.perf_counter()

            env.step(host_actions)
            t7 = time.perf_counter()
            done = np.flatnonzero(env.done)
            if done.size:
                env.reset(done)
            t8 = time.perf_counter()

            if record is not None:
                acc['observe'] += t1 - t0
                acc['legal_mask'] += t2 - t1
                acc['host_to_gpu'] += t3 - t2
                acc['d4_transform'] += t4 - t3
                acc['forward_sample'] += gpu_ms
                acc['gpu_to_host'] += t6 - t5
                acc['env_step'] += t7 - t6
                acc['reset'] += t8 - t7
        return acc

    run(warmup)                      # let cuDNN pick kernels before timing
    acc = run(steps, record=True)
    return {k: v / steps for k, v in acc.items()}


def profile_bots(env, moves=20):
    """Cost of one greedy opponent move, which runs inside the collect loop."""
    bot = make_bot('greedy1')
    import random
    rng = random.Random(0)
    t0 = time.perf_counter()
    for i in range(moves):
        bot.act(env.engines[i % env.n_envs], True, rng)
    return (time.perf_counter() - t0) / moves


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    train_ppo_args = add_common_args(ap)
    ap.add_argument('--steps', type=int, default=40,
                    help='half-move steps timed inside one collect')
    ap.add_argument('--no-d4', dest='d4', action='store_false', default=True)
    args = ap.parse_args(argv)
    args.iters = max(1, getattr(args, 'iters', 2))

    cfg = type('C', (), {k: v for k, v in vars(args).items()})()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('device:', device)

    env = BatchEnv(args.envs, max_plies=args.max_plies)
    net = TablutNet().to(device).eval()

    stage = profile_collect(env, net, device, args.steps, use_d4=args.d4)
    total = sum(stage.values())
    print('\n--- collect: one half-move step for %d games (avg of %d steps) ---'
          % (args.envs, args.steps))
    for k, v in sorted(stage.items(), key=lambda kv: -kv[1]):
        print('  %-16s %7.3f ms  %5.1f%%' % (k, v * 1e3, 100 * v / total))
    print('  %-16s %7.3f ms  -> %.0f half-moves/s' %
          ('STEP TOTAL', total * 1e3, args.envs / total))

    bot_ms = profile_bots(env, moves=20)
    print('\n--- opponent bots ---')
    print('  greedy1 per move   %7.3f ms' % (bot_ms * 1e3))
    rule_share = 0.40
    print('  weighted (%.0f%% of steps) %7.3f ms/step' % (rule_share * 100, bot_ms * 1e3 * args.envs * rule_share))

    trainer = PPOTrainer(cfg)
    c_times, u_times = [], []
    for _ in range(args.iters):
        synced(); t0 = time.perf_counter()
        buf = trainer.collect()
        synced(); t1 = time.perf_counter()
        trainer.update(buf)
        synced(); t2 = time.perf_counter()
        c_times.append(t1 - t0)
        u_times.append(t2 - t1)
    print('\n--- whole iteration (real trainer, %d iterations) ---' % args.iters)
    print('  collect  %.3f s' % np.mean(c_times))
    print('  update   %.3f s' % np.mean(u_times))
    print('  total    %.3f s' % (np.mean(c_times) + np.mean(u_times)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
