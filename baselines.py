"""
MemoryLab — baseline policies and evaluation metrics

A policy here is a function  policy(states, t, rng) -> actions  that chooses an
action for many simulated students at once (states is an array of state
indices, t is the step number). Running thousands of sessions in parallel
keeps evaluation fast.

Metrics (per 30-step session, then averaged):
    final_mastery        mastery level at the end of the session (0-4)
    cumulative_reward    total (undiscounted) reward over the session
    avg_fatigue          mean fatigue across the session's steps
    mastery_per_study    mastery gained per study action (review or recall)
    break_share          fraction of steps spent on breaks
"""

from __future__ import annotations

import numpy as np

from environment import (BREAK, N_STATES, RECALL, REVIEW, START_STATE, STATES,
                         RewardWeights, StudentProfile, build_mdp, state_index)

SESSION_LENGTH = 30
_M = np.array([s[0] for s in STATES])
_F = np.array([s[1] for s in STATES])
_A = np.array([s[2] for s in STATES])


# ---------------------------------------------------------------------------
# Policies
# ---------------------------------------------------------------------------

def random_policy(states, t, rng):
    """Pick review, recall or break uniformly at random."""
    return rng.integers(0, 3, size=len(states))


FIXED_CYCLE = (REVIEW, RECALL, RECALL, BREAK)


def fixed_policy(states, t, rng):
    """A fixed study schedule that ignores the student: review, recall, recall, break."""
    return np.full(len(states), FIXED_CYCLE[t % len(FIXED_CYCLE)])


def simple_rule_policy(states, t, rng):
    """A sensible hand-written rule: rest when tired or distracted,
    recall when focused and you know something, otherwise review."""
    m, f, a = _M[states], _F[states], _A[states]
    act = np.full(len(states), REVIEW)
    act[(m > 0) & (a == 2)] = RECALL
    act[(f == 2) | (a == 0)] = BREAK
    return act


def table_policy(policy_table: np.ndarray):
    """Wrap a 45-entry policy (from value iteration or Q-learning)."""
    table = np.asarray(policy_table)
    return lambda states, t, rng: table[states]


BASELINES = {
    "Simple rule": simple_rule_policy,
    "Fixed schedule": fixed_policy,
    "Random": random_policy,
}


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def run_sessions(profile: StudentProfile, policy, n: int = 2000,
                 weights: RewardWeights = RewardWeights(),
                 length: int = SESSION_LENGTH, seed: int = 0, record: bool = False):
    """Simulate n sessions in parallel. Returns a dict of per-session metric arrays
    (and, if record=True, the full state/action history)."""
    P, R = build_mdp(profile, weights)
    cum = np.cumsum(P, axis=2)
    cum[:, :, -1] = 1.0                      # guard against rounding
    rng = np.random.default_rng(seed)

    s = np.full(n, state_index(*START_STATE))
    total = np.zeros(n)
    fatigue_sum = np.zeros(n)
    study_steps = np.zeros(n)
    breaks = np.zeros(n)
    hist_s, hist_a = [s.copy()], []

    for t in range(length):
        a = np.asarray(policy(s, t, rng))
        u = rng.random(n)
        s2 = (cum[s, a] < u[:, None]).sum(axis=1)
        total += R[s, a, s2]
        fatigue_sum += _F[s2]
        study_steps += a != BREAK
        breaks += a == BREAK
        s = s2
        if record:
            hist_s.append(s.copy())
            hist_a.append(a.copy())

    final_m = _M[s]
    out = {
        "final_mastery": final_m.astype(float),
        "cumulative_reward": total,
        "avg_fatigue": fatigue_sum / length,
        "mastery_per_study": np.divide(final_m, study_steps, out=np.zeros(n), where=study_steps > 0),
        "break_share": breaks / length,
    }
    if record:
        out["states"] = np.array(hist_s)      # (length+1, n)
        out["actions"] = np.array(hist_a)     # (length, n)
    return out


METRICS = ("final_mastery", "cumulative_reward", "avg_fatigue", "mastery_per_study", "break_share")


def summarize(results: dict) -> dict:
    """Mean and 95% confidence half-width for each metric."""
    out = {}
    for k in METRICS:
        x = results[k]
        out[k] = (float(x.mean()), float(1.96 * x.std(ddof=1) / np.sqrt(len(x))))
    return out


if __name__ == "__main__":
    from environment import PROFILES
    for name, prof in PROFILES.items():
        print(f"=== Profile {name}: {prof.label} (2000 sessions of {SESSION_LENGTH} steps) ===")
        print(f"  {'policy':<16}{'final mastery':>15}{'cum. reward':>13}{'avg fatigue':>13}{'gain/study':>12}{'breaks':>8}")
        for pname, pol in BASELINES.items():
            s = summarize(run_sessions(prof, pol))
            print(f"  {pname:<16}{s['final_mastery'][0]:>15.2f}{s['cumulative_reward'][0]:>13.2f}"
                  f"{s['avg_fatigue'][0]:>13.2f}{s['mastery_per_study'][0]:>12.3f}{s['break_share'][0]:>8.0%}")
        print()
