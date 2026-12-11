"""
MemoryLab — student simulator (v2, matches the project milestone)

An MDP in which an agent decides which study activity a simulated student
does next. This is a simplified model for comparing study policies, NOT a
validated model of human cognition, attention or ADHD.

State  s = (m, f, a)                              5 x 3 x 3 = 45 states
    m  mastery    0..4   how well the student understands the material
    f  fatigue    0..2   how tired the student is
    a  attention  0..2   how well the student can concentrate right now

Actions
    REVIEW  revisit material: steady mastery gains, moderate fatigue
    RECALL  active recall: bigger gains, but needs some prior mastery,
            depends strongly on attention, and is more tiring
    BREAK   rest: reduces fatigue, can restore attention, no learning

Reward for a step (s, action) -> s'
    w_gain * (m' - m)      reward mastery gained (and penalise forgetting)
  - w_fatigue * f'         penalise being fatigued
  - w_time                 every step costs study time

The goal is to maximise expected discounted reward with discount factor gamma.

Student profiles share states, actions and rewards but differ in their
transition probabilities:
    A  stable attention
    B  fluctuating attention (attention jumps up or down at random)
    C  fatigues quickly
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import product
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# State and action spaces
# ---------------------------------------------------------------------------

MAX_M, MAX_F, MAX_A = 4, 2, 2
N_M, N_F, N_A = MAX_M + 1, MAX_F + 1, MAX_A + 1

REVIEW, RECALL, BREAK = 0, 1, 2
ACTIONS = (REVIEW, RECALL, BREAK)
ACTION_NAMES = ("review", "recall", "break")

STATES = list(product(range(N_M), range(N_F), range(N_A)))   # 45 (m, f, a) tuples
N_STATES = len(STATES)
START_STATE = (0, 0, 2)          # new material, rested, fully attentive


def state_index(m: int, f: int, a: int) -> int:
    return (m * N_F + f) * N_A + a


# How attention and fatigue scale the chance of learning (index = level).
ATTENTION_MULT = (0.60, 0.85, 1.00)
FATIGUE_MULT = (1.00, 0.80, 0.55)


# ---------------------------------------------------------------------------
# Student profiles
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StudentProfile:
    """Transition parameters. Every value is a per-step probability."""
    name: str = "A"
    label: str = "Stable attention"
    p_review: float = 0.18           # REVIEW raises mastery (before attention/fatigue)
    p_recall: float = 0.25           # RECALL raises mastery (before attention/fatigue)
    recall_at_zero: float = 0.30     # RECALL works this fraction as well at mastery 0
    p_forget: float = 0.04           # mastery drops by 1 on a step with no gain
    p_fatigue_review: float = 0.25   # REVIEW raises fatigue
    p_fatigue_recall: float = 0.40   # RECALL raises fatigue
    p_recover: float = 0.50          # BREAK lowers fatigue
    p_attention_drop: float = 0.15   # studying lowers attention
    tired_attention_drop: float = 0.20  # extra attention drop when fatigue is 2
    p_attention_restore: float = 0.40   # BREAK raises attention
    p_attention_swing: float = 0.00  # attention jumps up or down regardless of action


PROFILES = {
    "A": StudentProfile(),
    "B": StudentProfile(name="B", label="Fluctuating attention",
                        p_attention_drop=0.25, p_attention_swing=0.35),
    "C": StudentProfile(name="C", label="Fatigues quickly",
                        p_fatigue_review=0.50, p_fatigue_recall=0.70,
                        p_recover=0.40),
}


@dataclass(frozen=True)
class RewardWeights:
    w_gain: float = 1.0
    w_fatigue: float = 0.05
    w_time: float = 0.05


# ---------------------------------------------------------------------------
# Transition model
# ---------------------------------------------------------------------------

def _two(p: float, up, stay):
    """Helper: a two-outcome distribution, dropping zero-probability entries."""
    return [(q, v) for q, v in ((p, up), (1 - p, stay)) if q > 0]


def transition(profile: StudentProfile, m: int, f: int, a: int, action: int):
    """
    All outcomes of taking `action` in state (m, f, a).
    Returns a list of (probability, (m', f', a')). Probabilities sum to 1.
    Mastery, fatigue and attention change independently given the current state.
    """
    p = profile

    # Mastery
    if action == REVIEW:
        gain = p.p_review * ATTENTION_MULT[a] * FATIGUE_MULT[f]
    elif action == RECALL:
        gain = p.p_recall * ATTENTION_MULT[a] ** 2 * FATIGUE_MULT[f]
        if m == 0:
            gain *= p.recall_at_zero
    else:
        gain = 0.0
    if m == MAX_M:
        gain = 0.0
    loss = (1 - gain) * (p.p_forget if m > 0 else 0.0)
    mastery = [(q, v) for q, v in ((gain, m + 1), (loss, m - 1), (1 - gain - loss, m)) if q > 0]

    # Fatigue
    if action == BREAK:
        fatigue = _two(p.p_recover if f > 0 else 0.0, f - 1, f)
    else:
        rise = p.p_fatigue_review if action == REVIEW else p.p_fatigue_recall
        fatigue = _two(rise if f < MAX_F else 0.0, f + 1, f)

    # Attention: action effect first, then (profile B) a random swing
    if action == BREAK:
        after = _two(p.p_attention_restore if a < MAX_A else 0.0, a + 1, a)
    else:
        drop = p.p_attention_drop + (p.tired_attention_drop if f == MAX_F else 0.0)
        after = _two(min(drop, 1.0) if a > 0 else 0.0, a - 1, a)
    attention = {}
    for q, a1 in after:
        s = p.p_attention_swing
        moves = [(1 - s, a1), (s / 2, max(a1 - 1, 0)), (s / 2, min(a1 + 1, MAX_A))]
        for q2, a2 in moves:
            if q * q2 > 0:
                attention[a2] = attention.get(a2, 0.0) + q * q2

    return [(qm * qf * qa, (m2, f2, a2))
            for qm, m2 in mastery for qf, f2 in fatigue for a2, qa in attention.items()]


def reward(m: int, next_state: tuple, w: RewardWeights) -> float:
    m2, f2, _ = next_state
    return w.w_gain * (m2 - m) - w.w_fatigue * f2 - w.w_time


def build_mdp(profile: StudentProfile, w: RewardWeights = RewardWeights()):
    """
    Dense arrays for the whole MDP:
        P[s, action, s']  transition probabilities
        R[s, action, s']  reward for that transition
    """
    P = np.zeros((N_STATES, len(ACTIONS), N_STATES))
    R = np.zeros_like(P)
    for i, (m, f, a) in enumerate(STATES):
        for act in ACTIONS:
            for q, s2 in transition(profile, m, f, a, act):
                j = state_index(*s2)
                P[i, act, j] += q
                R[i, act, j] = reward(m, s2, w)
    return P, R


# ---------------------------------------------------------------------------
# Simulator (for running sessions and for Q-learning)
# ---------------------------------------------------------------------------

@dataclass
class StudentSimulator:
    profile: StudentProfile = field(default_factory=StudentProfile)
    weights: RewardWeights = field(default_factory=RewardWeights)
    session_length: int = 30
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        self.P, self.R = build_mdp(self.profile, self.weights)
        self.cum_P = np.cumsum(self.P, axis=2)
        self.rng = np.random.default_rng(self.seed)
        self.reset()

    def reset(self, seed: Optional[int] = None) -> tuple:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.state = START_STATE
        self.t = 0
        return self.state

    @property
    def done(self) -> bool:
        return self.t >= self.session_length

    def step(self, action: int):
        """Apply an action. Returns (next_state, reward, done)."""
        i = state_index(*self.state)
        j = int(np.searchsorted(self.cum_P[i, action], self.rng.random(), side="right"))
        j = min(j, N_STATES - 1)
        r = float(self.R[i, action, j])
        self.state = STATES[j]
        self.t += 1
        return self.state, r, self.done


# ---------------------------------------------------------------------------
# Sanity check + demo
# ---------------------------------------------------------------------------

def check_model() -> None:
    """Every transition distribution sums to 1 and stays inside the state space."""
    for prof in PROFILES.values():
        P, _ = build_mdp(prof)
        assert np.allclose(P.sum(axis=2), 1.0), prof.name


if __name__ == "__main__":
    check_model()
    print(f"Transition model check passed ({N_STATES} states, {len(ACTIONS)} actions).\n")

    cycle = (REVIEW, RECALL, RECALL, BREAK)
    sim = StudentSimulator(PROFILES["A"], seed=1)
    state, total = sim.reset(seed=1), 0.0
    print("One 30-step session, profile A, fixed schedule (review, recall, recall, break):")
    print(f"{'t':>3} {'action':<7} {'mastery':>7} {'fatigue':>7} {'attention':>9} {'reward':>7}")
    while not sim.done:
        act = cycle[sim.t % 4]
        state, r, _ = sim.step(act)
        total += r
        print(f"{sim.t:>3} {ACTION_NAMES[act]:<7} {state[0]:>7} {state[1]:>7} {state[2]:>9} {r:>7.2f}")
    print(f"Total reward: {total:.2f}")
