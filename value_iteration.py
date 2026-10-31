"""
MemoryLab — value iteration (the "oracle" ceiling)

Solves the FULLY OBSERVABLE version of the MemoryLab MDP exactly, i.e. as if
the tutor could see the student's true mastery. No real tutor can, so this is
not a usable policy — it is the upper bound every other policy is measured
against.

Because a study session has a fixed length (horizon H), the time step is part
of the state. Value iteration then becomes backward induction: start from the
end of the session, where the value is just the delayed-retention reward, and
apply the Bellman update one step earlier at a time:

    Q_t(s, a) = sum_{s'} P(s' | s, a) * [ R(s') + V_{t+1}(s') ]
    V_t(s)    = max_a Q_t(s, a)
    pi_t(s)   = argmax_a Q_t(s, a)

with V_H(s) = terminal (retention) reward. For a finite horizon this is exact
after H sweeps — no convergence threshold or discount factor is needed.

Run:  python3 value_iteration.py
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from environment import (
    ACTIONS, ACTION_NAMES, MAX_FATIGUE, MAX_MASTERY, PROFILES,
    MemoryLabEnv, fatigue_aware_policy, fixed_cycle_policy, RECALL,
)

N_M = MAX_MASTERY + 1
N_F = MAX_FATIGUE + 1


@dataclass
class Solution:
    V: np.ndarray       # shape (H+1, N_M, N_F)  — value of each state at each time
    Q: np.ndarray       # shape (H,   N_M, N_F, n_actions)
    policy: np.ndarray  # shape (H,   N_M, N_F)  — best action index


def solve(env: MemoryLabEnv) -> Solution:
    """Exact finite-horizon value iteration (backward induction)."""
    H = env.horizon
    V = np.zeros((H + 1, N_M, N_F))
    Q = np.zeros((H, N_M, N_F, len(ACTIONS)))

    # End of session: value = expected retention at the delayed test.
    for m in range(N_M):
        V[H, m, :] = env.terminal_reward(m)

    # Bellman backups, from the last step to the first.
    for t in reversed(range(H)):
        for m in range(N_M):
            for f in range(N_F):
                for a in ACTIONS:
                    Q[t, m, f, a] = sum(
                        p * (env.step_reward(f2) + V[t + 1, m2, f2])
                        for p, m2, f2, _ in env.transition_model(m, f, a)
                    )
                V[t, m, f] = Q[t, m, f].max()

    return Solution(V=V, Q=Q, policy=Q.argmax(axis=3))


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def simulate_oracle(env: MemoryLabEnv, sol: Solution, episodes=2000, seed=0):
    """Run the optimal policy, letting it peek at true mastery. Returns (mean, s.e.)."""
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(episodes):
        env.reset(seed=int(rng.integers(1e9)))
        total, done = 0.0, False
        while not done:
            a = sol.policy[env.t, env.mastery, env.fatigue]  # cheats: reads hidden mastery
            _, r, done, _ = env.step(int(a))
            total += r
        scores.append(total)
    return float(np.mean(scores)), float(np.std(scores) / np.sqrt(episodes))


def simulate_policy(env: MemoryLabEnv, policy, episodes=2000, seed=0):
    """Run an observation-only policy. Returns (mean, s.e.)."""
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(episodes):
        obs = env.reset(seed=int(rng.integers(1e9)))
        total, done = 0.0, False
        while not done:
            obs, r, done, _ = env.step(policy(obs))
            total += r
        scores.append(total)
    return float(np.mean(scores)), float(np.std(scores) / np.sqrt(episodes))


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

SYMBOL = {0: "Rev", 1: "Qz ", 2: "Brk"}


def print_policy(sol: Solution, t: int) -> None:
    print(f"  t = {t:>2}      fatigue: " + "  ".join(f"{f:^3}" for f in range(N_F)))
    for m in reversed(range(N_M)):
        row = "  ".join(SYMBOL[int(sol.policy[t, m, f])] for f in range(N_F))
        print(f"            mastery {m}:  {row}")


if __name__ == "__main__":
    print("Legend: Rev = review, Qz = recall quiz, Brk = break\n")

    # 1) Show what the optimal tutor does, for the steady learner
    env = MemoryLabEnv(profile=PROFILES["steady"])
    sol = solve(env)
    print("=== Optimal policy, steady learner (if mastery were visible) ===")
    for t in (0, 10, 17, 19):
        print_policy(sol, t)
        print()

    # 2) Sanity check: the value VI predicts should match simulation
    predicted = sol.V[0, env.start_mastery, env.start_fatigue]
    sim_mean, sim_se = simulate_oracle(env, sol)
    print("=== Check: predicted vs simulated value (steady) ===")
    print(f"  value iteration says : {predicted:.3f}")
    print(f"  simulation gives     : {sim_mean:.3f} ± {sim_se:.3f}")
    ok = abs(predicted - sim_mean) < 3 * sim_se
    print(f"  {'MATCH' if ok else 'MISMATCH — check the transition model'}\n")

    # 3) Compare the ceiling with the simple policies, for every profile
    policies = {"fixed cycle": fixed_cycle_policy,
                "fatigue-aware": fatigue_aware_policy,
                "always recall": lambda o: RECALL}
    print("=== Average reward per session (2000 sessions each) ===")
    header = f"{'profile':<16}{'OPTIMAL*':>10}" + "".join(f"{n:>16}" for n in policies)
    print(header + f"{'gap to best rule':>18}")
    for name, profile in PROFILES.items():
        env = MemoryLabEnv(profile=profile)
        sol = solve(env)
        best = sol.V[0, env.start_mastery, env.start_fatigue]
        means = [simulate_policy(env, p)[0] for p in policies.values()]
        row = f"{name:<16}{best:>10.2f}" + "".join(f"{m:>16.2f}" for m in means)
        print(row + f"{best - max(means):>18.2f}")
    print("\n* OPTIMAL can see the hidden mastery — an upper bound, not a usable tutor.")