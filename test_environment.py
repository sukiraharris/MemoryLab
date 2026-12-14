"""
MemoryLab — value iteration

Finds the optimal study policy for a student profile using the known
transition probabilities P and rewards R, by repeating the Bellman update

    Q(s, a) = sum_{s'} P(s' | s, a) * [ R(s, a, s') + gamma * V(s') ]
    V(s)    = max_a Q(s, a)

until V changes by less than theta. The greedy policy pi(s) = argmax_a Q(s, a)
is optimal for the discounted MDP.

Run:  python3 value_iteration.py
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from environment import (ACTION_NAMES, N_A, N_F, N_M, PROFILES, START_STATE,
                         RewardWeights, build_mdp, state_index)

GAMMA = 0.95


@dataclass
class VIResult:
    V: np.ndarray          # (45,) state values
    Q: np.ndarray          # (45, 3) action values
    policy: np.ndarray     # (45,) best action per state
    iterations: int
    deltas: list           # max |V change| per sweep, to show convergence


def value_iteration(P, R, gamma: float = GAMMA, theta: float = 1e-8, max_iter: int = 10_000) -> VIResult:
    n_states = P.shape[0]
    V = np.zeros(n_states)
    expected_r = (P * R).sum(axis=2)            # (45, 3): E[R | s, a]
    deltas = []
    for it in range(1, max_iter + 1):
        Q = expected_r + gamma * P @ V          # (45, 3)
        V_new = Q.max(axis=1)
        delta = float(np.abs(V_new - V).max())
        deltas.append(delta)
        V = V_new
        if delta < theta:
            break
    Q = expected_r + gamma * P @ V
    return VIResult(V=V, Q=Q, policy=Q.argmax(axis=1), iterations=it, deltas=deltas)


def policy_evaluation(P, R, policy: np.ndarray, gamma: float = GAMMA) -> np.ndarray:
    """Exact value of following a fixed policy: solve (I - gamma * P_pi) V = R_pi."""
    n = P.shape[0]
    idx = np.arange(n)
    P_pi = P[idx, policy]                          # (45, 45)
    R_pi = (P_pi * R[idx, policy]).sum(axis=1)     # (45,)
    return np.linalg.solve(np.eye(n) - gamma * P_pi, R_pi)


def finite_horizon_goal(P, R, horizon: int, goal: int, bonus: float = 3.0, gamma: float = GAMMA):
    """
    Time- and goal-aware planning. The session has `horizon` steps left and the
    student wants to reach mastery >= `goal` by the end. Backward induction from
    the deadline, discounted with gamma:

        V_0(s)  = bonus if mastery(s) >= goal else 0
        Q_k(s,a) = sum_s' P(s'|s,a) [R(s,a,s') + gamma V_{k-1}(s')]      k = steps left

    Returns (Q, policy) with Q[k-1] and policy[k-1] for k = 1..horizon steps left.
    Unlike the stationary policy, this one changes as the deadline approaches.

    Discounting matters. The first version had no discounting, and with forgetting and a bonus
    paid only at the deadline, learning early is no better than learning late (it may be
    forgotten before the check). Beyond ~90 steps that planner sent fresh, focused students on
    breaks: it learned to cram. A user found this on the website. With gamma = 0.95 it acts like
    the usual policy far from the deadline and becomes goal-driven as the deadline approaches.
    """
    from environment import STATES
    m = np.array([s[0] for s in STATES])
    expected_r = (P * R).sum(axis=2)
    V = np.where(m >= goal, bonus, 0.0)
    Q_all, pol = [], []
    for _ in range(horizon):
        Q = expected_r + gamma * (P @ V)
        Q_all.append(Q); pol.append(Q.argmax(axis=1))
        V = Q.max(axis=1)
    return np.array(Q_all), np.array(pol)


def solve_profile(name: str, weights: RewardWeights = RewardWeights(), gamma: float = GAMMA) -> VIResult:
    P, R = build_mdp(PROFILES[name], weights)
    return value_iteration(P, R, gamma)


def policy_table(policy: np.ndarray) -> np.ndarray:
    """Reshape a policy into [mastery, fatigue, attention]."""
    return policy.reshape(N_M, N_F, N_A)


SYMBOL = ("Rev", "Rcl", "Brk")


def print_policy(policy: np.ndarray, title: str) -> None:
    table = policy_table(policy)
    print(title)
    for a in reversed(range(N_A)):
        print(f"  attention {a}      fatigue:  " + "  ".join(f"{f:^3}" for f in range(N_F)))
        for m in reversed(range(N_M)):
            print(f"      mastery {m}:            " + "  ".join(SYMBOL[table[m, f, a]] for f in range(N_F)))
    print()


if __name__ == "__main__":
    print("Legend: Rev = review, Rcl = active recall, Brk = break\n")
    results = {}
    for name, prof in PROFILES.items():
        res = solve_profile(name)
        results[name] = res
        print_policy(res.policy, f"=== Profile {name}: {prof.label}  "
                                 f"(converged in {res.iterations} sweeps, "
                                 f"V(start) = {res.V[state_index(*START_STATE)]:.3f}) ===")

    print("=== How often each action is optimal (share of the 45 states) ===")
    print(f"{'profile':<26}" + "".join(f"{n:>9}" for n in ACTION_NAMES))
    for name, res in results.items():
        shares = np.bincount(res.policy, minlength=3) / len(res.policy)
        print(f"{name + ' ' + PROFILES[name].label:<26}" + "".join(f"{s:>9.0%}" for s in shares))

    print("\n=== Number of states where two profiles' optimal actions differ ===")
    names = list(results)
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            diff = int((results[x].policy != results[y].policy).sum())
            print(f"  {x} vs {y}: {diff} of 45")