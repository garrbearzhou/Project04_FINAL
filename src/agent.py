"""Tabular Q-learning for the five-county allocation environment."""


from collections import defaultdict


import numpy as np




def reward_for(info: dict, mode: str) -> float:
    if mode == "utilitarian":
        return float(info["delivered"])
    before = info["ratios_before"]
    after = info["ratios_after"]
    # The max term is the fairness objective. The mean term gives a learning
    # signal on steps when several counties are tied for worst.
    return float(
        (before.max() - after.max())
        + 0.35 * (before.mean() - after.mean())
    )




class QAgent:
    def __init__(self, actions: int, seed: int):
        self.actions = actions
        self.rng = np.random.default_rng(seed)
        self.q = defaultdict(lambda: np.zeros(actions))
        self.alpha = 0.15
        self.gamma = 0.90
        self.epsilon = 1.0


    def choose(self, state: tuple, valid: np.ndarray, explore: bool) -> int:
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.choice(valid))
        values = self.q[state][valid]
        best = valid[np.flatnonzero(values >= values.max() - 1e-12)]
        return int(self.rng.choice(best))


    def update(self, state, action, reward, next_state, next_valid, done) -> None:
        future = 0.0
        if not done and len(next_valid) > 0:
            future = float(self.q[next_state][next_valid].max())
        current = self.q[state][action]
        self.q[state][action] = current + self.alpha * (reward + self.gamma * future - current)


