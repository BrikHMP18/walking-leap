"""Model-free baselines (TD3, SAC, PPO) on the world-model task, for a controlled comparison.

Each baseline reuses ``wm.trainer``'s simulator, keyboard commands, clip goals, reward
(``wm.state.reward``), sensors, actor input, replay buffer and evaluation; only the way the
actor's gradient is obtained changes. See the COMP 765 project's ``experiment.md``.
"""
