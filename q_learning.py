"""
MemoryLab — Q-learning (learning a study policy by trial and error)

Q-learning never looks at the transition model. It only calls env.step(),
watches the reward, and improves its estimate of how good each action is:

    Q(s, a) <- Q(s, a) + alpha * [ r + max_a' Q(s', a') - Q(s, a) ]

We train two tutors and compare both against the value-iteration ceiling:

  1. FULL-STATE tutor   — state = (time, true mastery, fatigue).
     It peeks at hidden mastery, so it should approach the ceiling. This
     checks that the Q-learning code is correct.

  2. BELIEF-STATE tutor — state = (time, belief about mastery, fatigue).
     It never sees mastery. A Bayesian knowledge-tracing filter (an HMM
     forward filter) turns the history of right/wrong answers into a
     probability distribution over mastery, and Q-learning acts on that.
     This is the realistic tutor — the one MemoryLab would actually use.

Note: the filter uses the learner model's parameters to interpret answers.
In real knowledge-tracing systems these parameters are fitted from data.

Run:  python3 q_learning.py        (about 30-60 seconds)
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass

import numpy as np

from environment import (
    ACTIONS, ACTION_NAMES, MAX_FATIGUE, MAX_MASTERY, PROFILES, RECALL,
    MemoryLabEnv, fatigue_aware_policy, fixed_cycle_policy,
)
from value_iteration import simulate_policy, solve

N_M = MAX_MASTERY + 1
N_F = MAX_FATIGUE + 1
N_BELIEF = 2 * MAX_MASTERY + 1   # expected mastery in steps of 0.5 -> 9 bins


# ---------------------------------------------------------------------------
# Knowledge tracing: Bayesian belief over hidden mastery
# ---------------------------------------------------------------------------

class BeliefTracker:
    """Exact HMM forward filter over mastery levels 0..MAX_MASTERY."""

    def __init__(self, env: MemoryLabEnv):
        self.env = env
        # Precompute the transition model once (it never changes during a run).
        self.model = {(m, f, a): env.transition_model(m, f, a)
                      for m in range(N_M) for f in range(N_F) for a in ACTIONS}
        self.reset()

    def reset(self) -> None:
        # The tutor knows the concept is new, so it starts certain of mastery 0.
        self.b = np.zeros(N_M)
        self.b[self.env.start_mastery] = 1.0

    def update(self, fatigue: int, action: int, correct, next_fatigue: int) -> None:
        """Bayes update after seeing the answer (and the new fatigue level)."""
        new = np.zeros(N_M)
        for m, pm in enumerate(self.b):
            if pm == 0:
                continue
            for p, m2, f2, c in self.model[(m, fatigue, action)]:
                if c == correct and f2 == next_fatigue:
                    new[m2] += pm * p
        total = new.sum()
        # total can only be 0 for impossible observations; fall back to prediction.
        self.b = new / total if total > 0 else self.b

    @property
    def expected(self) -> float:
        return float(self.b @ np.arange(N_M))

    @property
    def bucket(self) -> int:
        return int(round(self.expected * 2))


# ---------------------------------------------------------------------------
# Q-learning
# ---------------------------------------------------------------------------

@dataclass
class QConfig:
    episodes: int = 30_000
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_frac: float = 0.7    # fraction of training over which epsilon decays
    alpha_power: float = 0.6       # alpha = 1 / visits^power  (decays per state-action)
    alpha_min: float = 0.01
    eval_every: int = 1_000
    eval_episodes: int = 300
    seed: int = 0


class QAgent:
    """Tabular, time-indexed Q-learning agent. mode = 'full' or 'belief'."""

    def __init__(self, env: MemoryLabEnv, mode: str = "belief"):
        assert mode in ("full", "belief")
        self.env, self.mode = env, mode
        n_know = N_M if mode == "full" else N_BELIEF
        self.Q = np.zeros((env.horizon + 1, n_know, N_F, len(ACTIONS)))
        self.visits = np.zeros_like(self.Q)
        self.tracker = BeliefTracker(env)

    def knowledge(self) -> int:
        return self.env.mastery if self.mode == "full" else self.tracker.bucket

    def state(self):
        return (self.env.t, self.knowledge(), self.env.fatigue)

    def act(self, s, epsilon: float, rng) -> int:
        if rng.random() < epsilon:
            return int(rng.integers(len(ACTIONS)))
        q = self.Q[s]
        return int(rng.choice(np.flatnonzero(q == q.max())))  # random tie-break

    def run_episode(self, epsilon: float, rng, seed: int, learn: bool) -> float:
        env = self.env
        env.reset(seed=seed)
        self.tracker.reset()
        total, done = 0.0, False
        while not done:
            s = self.state()
            a = self.act(s, epsilon, rng)
            f_before = env.fatigue
            obs, r, done, _ = env.step(a)
            self.tracker.update(f_before, a, obs["correct"], obs["fatigue"])
            total += r
            if learn:
                s2 = self.state()
                target = r if done else r + self.Q[s2].max()
                self.visits[s + (a,)] += 1
                alpha = max(self.cfg.alpha_min, self.visits[s + (a,)] ** -self.cfg.alpha_power)
                self.Q[s + (a,)] += alpha * (target - self.Q[s + (a,)])
        return total

    def evaluate(self, episodes: int = 1000, seed: int = 12345) -> tuple[float, float]:
        """Greedy performance on a fixed set of test sessions."""
        rng = np.random.default_rng(seed)
        scores = [self.run_episode(0.0, rng, seed=seed + i, learn=False) for i in range(episodes)]
        return float(np.mean(scores)), float(np.std(scores) / np.sqrt(episodes))

    def train(self, cfg: QConfig = QConfig(), verbose: bool = True):
        self.cfg = cfg
        rng = np.random.default_rng(cfg.seed)
        curve = []  # (episode, greedy mean reward)
        decay_eps = max(1, int(cfg.episodes * cfg.eps_decay_frac))
        for ep in range(1, cfg.episodes + 1):
            frac = min(1.0, ep / decay_eps)
            epsilon = cfg.eps_start + frac * (cfg.eps_end - cfg.eps_start)
            self.run_episode(epsilon, rng, seed=int(rng.integers(1e9)), learn=True)
            if ep % cfg.eval_every == 0:
                mean, _ = self.evaluate(cfg.eval_episodes)
                curve.append((ep, mean))
                if verbose:
                    print(f"    episode {ep:>6}   greedy reward {mean:6.2f}   epsilon {epsilon:.2f}")
        return curve


# ---------------------------------------------------------------------------
# Demo session for the belief tutor
# ---------------------------------------------------------------------------

def show_session(agent: QAgent, seed: int = 3) -> None:
    env = agent.env
    env.reset(seed=seed)
    agent.tracker.reset()
    rng = np.random.default_rng(seed)
    print(f"{'t':>3} {'action':<7} {'answer':<8} {'fatigue':>7} {'belief E[m]':>12} {'true m':>7}")
    done, total = False, 0.0
    while not done:
        a = agent.act(agent.state(), 0.0, rng)
        f_before = env.fatigue
        obs, r, done, info = env.step(a)
        agent.tracker.update(f_before, a, obs["correct"], obs["fatigue"])
        total += r
        ans = {True: "correct", False: "wrong", None: "-"}[obs["correct"]]
        print(f"{obs['t']:>3} {ACTION_NAMES[a]:<7} {ans:<8} {obs['fatigue']:>7} "
              f"{agent.tracker.expected:>12.2f} {info['mastery']:>7}")
    print(f"Total reward: {total:.2f}")


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    env = MemoryLabEnv(profile=PROFILES["steady"])
    ceiling = solve(env).V[0, 0, 0]

    agents, curves = {}, {}
    for mode in ("full", "belief"):
        print(f"\n=== Training {mode.upper()}-STATE tutor (steady learner) ===")
        agent = QAgent(MemoryLabEnv(profile=PROFILES["steady"]), mode=mode)
        curves[mode] = agent.train()
        agents[mode] = agent

    print("\n=== Final comparison on 1000 test sessions (steady learner) ===")
    rows = [("Optimal (sees mastery)", ceiling, 0.0)]
    rows.append(("Q-learning, full state", *agents["full"].evaluate()))
    rows.append(("Q-learning, belief state", *agents["belief"].evaluate()))
    for name, pol in (("Fixed cycle", fixed_cycle_policy),
                      ("Fatigue-aware rule", fatigue_aware_policy),
                      ("Always recall", lambda o: RECALL)):
        rows.append((name, *simulate_policy(env, pol, episodes=1000, seed=12345)))
    for name, mean, se in rows:
        pct = 100 * mean / ceiling
        print(f"  {name:<26} {mean:6.2f} ± {se:.2f}   ({pct:5.1f}% of optimal)")

    print("\n=== One session with the belief tutor (it never sees 'true m') ===")
    show_session(agents["belief"])

    path = os.path.join("results", "q_learning_curves.csv")
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["episode", "full_state", "belief_state", "optimal"])
        for (ep, full), (_, bel) in zip(curves["full"], curves["belief"]):
            w.writerow([ep, round(full, 4), round(bel, 4), round(ceiling, 4)])
    print(f"\nLearning curves saved to {path}")