"""
MemoryLab — Q-learning

Learns a study policy purely from interacting with the simulator, without
access to the transition probabilities:

    Q(s, a) <- Q(s, a) + alpha * [ r + gamma * max_a' Q(s', a') - Q(s, a) ]

Design choices:
  * epsilon-greedy exploration, epsilon decaying linearly from 1.0 to 0.05
  * learning rate alpha = 1 / visits(s, a)^0.6, so every state-action pair
    starts with large updates that shrink as it is visited more
  * exploring starts: each training session begins in a random state, so all
    45 states get visited (sessions starting at (0, 0, 2) rarely reach some)
  * the 30-step session limit is a time limit, not a true end state, so the
    update keeps bootstrapping from s' on the final step. Q-learning therefore
    estimates the same discounted values as value iteration.

Run:  python3 q_learning.py     (about 30 seconds)
"""

from __future__ import annotations

import numpy as np

from baselines import run_sessions, summarize, table_policy
from environment import (N_STATES, PROFILES, RewardWeights, StudentProfile,
                         build_mdp)
from value_iteration import GAMMA, value_iteration

SESSION_LENGTH = 30


def q_learning(profile: StudentProfile, episodes: int = 20_000, gamma: float = GAMMA,
               weights: RewardWeights = RewardWeights(), eps_end: float = 0.05,
               decay_frac: float = 0.8, alpha_power: float = 0.6,
               eval_every: int = 500, seed: int = 0):
    """Train a tabular Q-learning agent. Returns (Q, learning curve).
    The curve holds (episode, mean session reward of the greedy policy)."""
    P, R = build_mdp(profile, weights)
    cum = np.cumsum(P, axis=2)
    cum[:, :, -1] = 1.0
    rng = np.random.default_rng(seed)

    Q = np.zeros((N_STATES, 3))
    visits = np.zeros((N_STATES, 3))
    curve = []
    decay_episodes = int(episodes * decay_frac)

    for ep in range(1, episodes + 1):
        eps = max(eps_end, 1.0 - (1.0 - eps_end) * ep / decay_episodes)
        s = int(rng.integers(N_STATES))                   # exploring start
        for _ in range(SESSION_LENGTH):
            if rng.random() < eps:
                a = int(rng.integers(3))
            else:
                q = Q[s]
                a = int(rng.choice(np.flatnonzero(q == q.max())))
            s2 = int(np.searchsorted(cum[s, a], rng.random(), side="right"))
            r = R[s, a, s2]
            visits[s, a] += 1
            alpha = visits[s, a] ** -alpha_power
            Q[s, a] += alpha * (r + gamma * Q[s2].max() - Q[s, a])
            s = s2
        if ep % eval_every == 0:
            # same test sessions (seed and size) as the value-iteration reference line
            res = run_sessions(profile, table_policy(Q.argmax(axis=1)), n=2000, weights=weights, seed=1)
            curve.append((ep, float(res["cumulative_reward"].mean())))
    return Q, curve


def compare_with_vi(profile: StudentProfile, Q: np.ndarray, weights: RewardWeights = RewardWeights()):
    """How close is the learned policy to value iteration's optimal policy?"""
    P, R = build_mdp(profile, weights)
    vi = value_iteration(P, R)
    q_pol = Q.argmax(axis=1)
    # Count a state as agreeing if Q-learning's action is optimal or within 1e-3 of it
    # (several actions can be equally good, e.g. at full mastery).
    near_opt = vi.Q[np.arange(N_STATES), q_pol] >= vi.Q.max(axis=1) - 1e-3
    return {
        "vi": vi,
        "agreement": float(near_opt.mean()),
        "value_error": float(np.abs(Q.max(axis=1) - vi.V).mean()),
    }


if __name__ == "__main__":
    print(f"{'profile':<26}{'agree w/ VI':>12}{'mean |V err|':>14}{'Q-learning':>12}{'VI optimal':>12}")
    for name, prof in PROFILES.items():
        Q, curve = q_learning(prof)
        cmp = compare_with_vi(prof, Q)
        q_reward = summarize(run_sessions(prof, table_policy(Q.argmax(axis=1))))["cumulative_reward"][0]
        vi_reward = summarize(run_sessions(prof, table_policy(cmp["vi"].policy)))["cumulative_reward"][0]
        print(f"{name + ' ' + prof.label:<26}{cmp['agreement']:>12.0%}{cmp['value_error']:>14.3f}"
              f"{q_reward:>12.2f}{vi_reward:>12.2f}")
    print("\nRewards are mean cumulative reward over 2000 sessions of 30 steps.")
