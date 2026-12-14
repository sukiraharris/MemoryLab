"""
MemoryLab — adaptive tutor that identifies the student while teaching

So far each tutor was TOLD which profile (A, B or C) it was teaching. A real
tutor would not know this. The adaptive tutor starts with a uniform belief over
the three profiles and, after every step, updates it with Bayes' rule:

    b'(k)  ∝  b(k) · P_k(s' | s, action)

where P_k is profile k's transition model. Profiles differ in how fatigue and
attention move, so each observed transition is evidence about who the student is.

To choose an action it weights each profile's optimal Q-values (from value
iteration) by the current belief, a QMDP-style approximation:

    action = argmax_a  Σ_k  b(k) · Q_k(s, a)

QMDP assumes all uncertainty disappears after one step, so it never takes an
action just to find out who the student is. The Thompson-sampling tutor fixes
this: each step it draws a profile k with probability b(k) and follows that
profile's optimal policy. While unsure, it sometimes acts like a student who
should be tested, which reveals more about who the student really is.

Compared tutors (each evaluated on students of every profile):
    Oracle          knows the true profile, uses its optimal policy (upper bound)
    Adaptive        Bayesian belief over profiles + belief-weighted Q-values (QMDP)
    Thompson        Bayesian belief over profiles + Thompson sampling
    Average student one policy for everyone: optimal for the "average" student
                    whose transitions are the mean of A, B and C (no personalisation)
    Wrong profile   uses the optimal policy of a different profile

Run:  python3 adaptive_tutor.py      (about 10 seconds)
"""

from __future__ import annotations

import numpy as np

from baselines import SESSION_LENGTH
from dataclasses import fields, replace

from environment import (N_STATES, PROFILES, StudentProfile, START_STATE, STATES, RewardWeights,
                         build_mdp, state_index)
from value_iteration import GAMMA, value_iteration

NAMES = list(PROFILES)
_M = np.array([s[0] for s in STATES])


def build_models(weights: RewardWeights = RewardWeights(), profiles=None):
    """Transition/reward arrays and value-iteration results for every profile."""
    profiles = profiles or PROFILES
    models = {}
    for k in NAMES:
        P, R = build_mdp(profiles[k], weights)
        models[k] = {"P": P, "R": R, "vi": value_iteration(P, R)}
    return models


def scaled_profiles(scale: float):
    """Profiles whose differences from A are multiplied by `scale`.
    scale = 0: all three students are identical to A. scale = 1: the normal profiles.
    scale = 2: B is twice as distracted and C tires twice as fast (relative to A).
    Probabilities are clipped to [0, 1]."""
    base = PROFILES["A"]
    out = {"A": base}
    for k in ("B", "C"):
        changes = {}
        for f in fields(StudentProfile):
            a, b = getattr(base, f.name), getattr(PROFILES[k], f.name)
            if isinstance(a, float) and a != b:
                changes[f.name] = float(np.clip(a + scale * (b - a), 0.0, 1.0))
        out[k] = replace(PROFILES[k], **changes)
    return out


def average_student_policy(models) -> np.ndarray:
    """Optimal policy for a student whose transitions are the mean of A, B and C."""
    P = np.mean([models[k]["P"] for k in NAMES], axis=0)
    R = models[NAMES[0]]["R"]                     # rewards are identical across profiles
    return value_iteration(P, R).policy


def run(true_profile: str, tutor: str, models, n: int = 10_000, seed: int = 0,
        policy: np.ndarray | None = None, record_belief: bool = False):
    """Simulate n sessions on students of `true_profile`.
    tutor: 'oracle' | 'adaptive' | 'thompson' | 'fixed' (uses `policy`)."""
    true = models[true_profile]
    cum = np.cumsum(true["P"], axis=2)
    cum[:, :, -1] = 1.0
    rng = np.random.default_rng(seed)

    s = np.full(n, state_index(*START_STATE))
    belief = np.full((n, len(NAMES)), 1.0 / len(NAMES))
    Qs = np.stack([models[k]["vi"].Q for k in NAMES])        # (3, 45, 3)
    Ps = np.stack([models[k]["P"] for k in NAMES])           # (3, 45, 3, 45)
    pols = np.stack([models[k]["vi"].policy for k in NAMES])  # (3, 45)
    total = np.zeros(n)
    disc = np.zeros(n)
    true_idx = NAMES.index(true_profile)
    belief_true, map_correct = [belief[:, true_idx].mean()], [np.nan]

    for t in range(SESSION_LENGTH):
        if tutor == "oracle":
            a = true["vi"].policy[s]
        elif tutor == "adaptive":
            q = np.einsum("nk,kna->na", belief, Qs[:, s, :])  # belief-weighted Q(s, ·)
            a = q.argmax(axis=1)
        elif tutor == "thompson":
            # Thompson sampling: draw a profile from the current belief, act as if it were true.
            k = (belief.cumsum(axis=1) < rng.random(n)[:, None]).sum(axis=1)
            a = pols[k, s]
        else:
            a = policy[s]
        s2 = (cum[s, a] < rng.random(n)[:, None]).sum(axis=1)
        r = true["R"][s, a, s2]
        total += r
        disc += GAMMA ** t * r
        # Bayes update with each profile's likelihood of the observed transition
        like = Ps[:, s, a, s2].T                                # (n, 3)
        belief = belief * like
        belief /= belief.sum(axis=1, keepdims=True)
        s = s2
        if record_belief:
            belief_true.append(belief[:, true_idx].mean())
            map_correct.append((belief.argmax(axis=1) == true_idx).mean())

    out = {"reward": total, "discounted": disc, "mastery": _M[s].astype(float)}
    if record_belief:
        out["belief_true"] = np.array(belief_true)
        out["map_correct"] = np.array(map_correct)
    return out


def mean_ci(x):
    return float(x.mean()), float(1.96 * x.std(ddof=1) / np.sqrt(len(x)))


def compare(models, n: int = 10_000):
    """Every tutor on every true profile. Uses the same seed for every tutor on a
    profile (common random numbers), which makes the comparisons less noisy."""
    avg_pol = average_student_policy(models)
    rows = []
    for k in NAMES:
        tutors = {"Oracle (knows profile)": run(k, "oracle", models, n),
                  "Adaptive (Bayesian)": run(k, "adaptive", models, n),
                  "Thompson sampling": run(k, "thompson", models, n),
                  "Average-student policy": run(k, "fixed", models, n, policy=avg_pol)}
        for other in NAMES:
            if other != k:
                tutors[f"Profile {other}'s policy"] = run(k, "fixed", models, n,
                                                          policy=models[other]["vi"].policy)
        oracle = tutors["Oracle (knows profile)"]["discounted"].mean()
        for name, res in tutors.items():
            d = mean_ci(res["discounted"])
            rows.append({"profile": k, "tutor": name, "discounted": d[0], "discounted_ci": d[1],
                         "pct_of_oracle_gap": 100 * (d[0] - oracle) / abs(oracle),
                         "reward": res["reward"].mean(), "mastery": res["mastery"].mean()})
    return rows


if __name__ == "__main__":
    models = build_models()
    rows = compare(models)
    print("=== Tutors on each type of student (10,000 sessions each) ===")
    print("Discounted return matches what value iteration optimises; 'vs oracle' is the change from the oracle.\n")
    print(f"  {'student':<8}{'tutor':<26}{'discounted':>11}{'vs oracle':>11}{'30-step reward':>16}{'mastery':>9}")
    for r in rows:
        print(f"  {r['profile']:<8}{r['tutor']:<26}{r['discounted']:>8.3f}±{r['discounted_ci']:.2f}"
              f"{r['pct_of_oracle_gap']:>10.1f}%{r['reward']:>16.2f}{r['mastery']:>9.2f}")

    print("\n=== How quickly the adaptive tutor identifies the student ===")
    print(f"  {'student':<8}" + "".join(f"{'step ' + str(t):>9}" for t in (1, 3, 5, 10, 20, 30)))
    for k in NAMES:
        res = run(k, "adaptive", models, n=5000, record_belief=True)
        print(f"  {k:<8}" + "".join(f"{res['map_correct'][t]:>9.0%}" for t in (1, 3, 5, 10, 20, 30))
              + "   (share of sessions where the most likely profile is the true one)")