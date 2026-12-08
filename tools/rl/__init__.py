"""Tablut reinforcement-learning pipeline (JC4004).

Modules
-------
``rules``      frozen v5 engine, imported as the only source of truth
``env``        lock-step BatchEnv, 2592-action space, 16 observation planes
``symmetry``   D4 board/action permutations used for augmentation
``model``      ResNet-tiny policy/value net (+ stage-3 OpponentEncoder)
``opponents``  rule-based and snapshot opponents for the training pool
``train_ppo``  stage 1 self-play PPO
``train_styles`` stage 2 reward-shaping style variants
``train_counter`` stage 3 opponent profiling + counter-play
``eval_gate``  staged evaluation (random / 1-ply / v4-depth1 / v4-depth2)
``export_bot`` emit a standalone ``TeamXX.py`` plus weights

Run everything with the GPU interpreter::

    F:\\software\\anaconda3\\envs\\AI\\python.exe -m tools.rl.check_referee ...
"""

__all__ = ['rules', 'env', 'symmetry', 'model']
