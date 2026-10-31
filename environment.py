"""
MemoryLab — simulated learner environment (v0.1)

A simplified, stochastic model of one student studying one concept.
It is a research tool for comparing study policies, NOT a validated
model of human memory, attention, or ADHD.

Key design choice: the student's MASTERY is hidden. The agent only sees
  - whether a recall question was answered correctly (guesses and slips happen)
  - the student's self-reported fatigue
So a policy has to infer mastery from noisy evidence (HMM / knowledge tracing),
which makes this a partially observable decision problem.

State (hidden + observed):
    mastery  in {0,1,2,3,4}   hidden
    fatigue  in {0,1,2}       observed (self-report)
    t        in {0..horizon}  observed

Actions:
    REVIEW  - re-study the material (explanation / worked example)
    RECALL  - practice question (retrieval practice; produces an observation)
    BREAK   - rest; reduces fatigue, no learning

Reward:
    each step:  -time_cost - fatigue_cost * fatigue
    end:        retention_weight * E[mastery after a delay] / MAX_MASTERY
                (measured AFTER forgetting, so cramming is not rewarded)

The transition model is exposed explicitly (transition_model) so that
value iteration can solve the fully observable version exactly, while
Q-learning can learn from step() alone.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAX_MASTERY = 4
MAX_FATIGUE = 2

REVIEW, RECALL, BREAK = 0, 1, 2
ACTIONS = (REVIEW, RECALL, BREAK)
ACTION_NAMES = {REVIEW: "review", RECALL: "recall", BREAK: "break"}

# How much fatigue scales learning. Index = fatigue level.
FATIGUE_LEARNING_MULT = (1.0, 0.75, 0.45)


# ---------------------------------------------------------------------------
# Learner profiles
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LearnerProfile:
    """Parameters of a simulated learner. All probabilities are per step."""
    name: str = "steady"
    p_learn_review: float = 0.30   # chance REVIEW raises mastery by 1
    p_learn_recall: float = 0.45   # chance a CORRECT recall raises mastery (testing effect)
    p_learn_feedback: float = 0.15 # chance an INCORRECT recall still teaches something
    p_guess: float = 0.20          # chance of a correct answer with zero mastery
    p_slip: float = 0.10           # chance of a wrong answer at full mastery (when rested)
    slip_per_fatigue: float = 0.08 # extra slip probability per fatigue level
    p_forget: float = 0.05         # chance mastery drops by 1 on a step with no gain
    p_fatigue_review: float = 0.25 # chance REVIEW increases fatigue
    p_fatigue_recall: float = 0.35 # chance RECALL increases fatigue
    p_recover: float = 0.80        # chance BREAK reduces fatigue by 1


PROFILES = {
    "steady": LearnerProfile(),
    "fast_forgetter": LearnerProfile(name="fast_forgetter", p_forget=0.15),
    "quick_fatigue": LearnerProfile(
        name="quick_fatigue", p_fatigue_review=0.45, p_fatigue_recall=0.55, p_recover=0.9
    ),
    # Higher variability in focus: learns well when rested, drops sharply when tired.
    "variable_focus": LearnerProfile(
        name="variable_focus", p_learn_recall=0.55, slip_per_fatigue=0.18,
        p_fatigue_recall=0.45,
    ),
}


# ---------------------------------------------------------------------------
# Reward settings
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RewardConfig:
    time_cost: float = 0.10        # cost of every step (study time is limited)
    fatigue_cost: float = 0.15     # cost per fatigue level after each step
    retention_weight: float = 10.0 # value of full retention at the delayed test
    delay_steps: int = 10          # forgetting steps between session end and test


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

@dataclass
class MemoryLabEnv:
    profile: LearnerProfile = field(default_factory=LearnerProfile)
    rewards: RewardConfig = field(default_factory=RewardConfig)
    horizon: int = 20
    start_mastery: int = 0
    start_fatigue: int = 0
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        self.reset()

    # ---- probabilities ----------------------------------------------------

    def p_correct(self, mastery: int, fatigue: int) -> float:
        """Probability a recall question is answered correctly."""
        slip = min(0.95, self.profile.p_slip + self.profile.slip_per_fatigue * fatigue)
        know = mastery / MAX_MASTERY
        return self.profile.p_guess + (1 - self.profile.p_guess - slip) * know

    def transition_model(self, mastery: int, fatigue: int, action: int):
        """
        Full outcome distribution for (state, action).
        Returns a list of (prob, next_mastery, next_fatigue, correct)
        where correct is True/False for RECALL and None otherwise.
        Probabilities sum to 1.
        """
        p = self.profile
        mult = FATIGUE_LEARNING_MULT[fatigue]

        # 1) Observation + learning probability
        if action == REVIEW:
            branches = [(1.0, None, p.p_learn_review * mult)]
        elif action == RECALL:
            pc = self.p_correct(mastery, fatigue)
            branches = [
                (pc, True, p.p_learn_recall * mult),
                (1 - pc, False, p.p_learn_feedback * mult),
            ]
        elif action == BREAK:
            branches = [(1.0, None, 0.0)]
        else:
            raise ValueError(f"Unknown action {action}")

        # 2) Fatigue change (independent of learning)
        if action == BREAK:
            p_down = p.p_recover if fatigue > 0 else 0.0
            fatigue_outcomes = [(p_down, fatigue - 1), (1 - p_down, fatigue)]
        else:
            p_up = p.p_fatigue_review if action == REVIEW else p.p_fatigue_recall
            if fatigue >= MAX_FATIGUE:
                p_up = 0.0
            fatigue_outcomes = [(p_up, fatigue + 1), (1 - p_up, fatigue)]

        # 3) Combine: mastery goes up, down (forgetting), or stays
        outcomes = {}
        for p_obs, correct, p_gain in branches:
            if mastery >= MAX_MASTERY:
                p_gain = 0.0
            p_loss = (1 - p_gain) * (p.p_forget if mastery > 0 else 0.0)
            mastery_outcomes = [
                (p_gain, mastery + 1),
                (p_loss, mastery - 1),
                (1 - p_gain - p_loss, mastery),
            ]
            for p_m, m2 in mastery_outcomes:
                for p_f, f2 in fatigue_outcomes:
                    prob = p_obs * p_m * p_f
                    if prob > 0:
                        key = (m2, f2, correct)
                        outcomes[key] = outcomes.get(key, 0.0) + prob

        return [(prob, m2, f2, c) for (m2, f2, c), prob in outcomes.items()]

    def expected_retention(self, mastery: int) -> float:
        """Expected mastery fraction after the delay (forgetting only)."""
        dist = np.zeros(MAX_MASTERY + 1)
        dist[mastery] = 1.0
        for _ in range(self.rewards.delay_steps):
            new = np.zeros_like(dist)
            for m, pm in enumerate(dist):
                if pm == 0:
                    continue
                p_loss = self.profile.p_forget if m > 0 else 0.0
                new[m] += pm * (1 - p_loss)
                if m > 0:
                    new[m - 1] += pm * p_loss
            dist = new
        return float(np.dot(dist, np.arange(MAX_MASTERY + 1)) / MAX_MASTERY)

    def step_reward(self, next_fatigue: int) -> float:
        return -self.rewards.time_cost - self.rewards.fatigue_cost * next_fatigue

    def terminal_reward(self, mastery: int) -> float:
        return self.rewards.retention_weight * self.expected_retention(mastery)

    # ---- episode interface (Gymnasium-style) -----------------------------

    def reset(self, seed: Optional[int] = None) -> dict:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.mastery = self.start_mastery
        self.fatigue = self.start_fatigue
        self.t = 0
        return self.observe(correct=None)

    def observe(self, correct: Optional[bool]) -> dict:
        """What the agent is allowed to see. Mastery is NOT included."""
        return {"correct": correct, "fatigue": self.fatigue, "t": self.t}

    def step(self, action: int):
        """
        Apply an action. Returns (observation, reward, done, info).
        info contains the true hidden state, for evaluation/debugging only.
        """
        if self.t >= self.horizon:
            raise RuntimeError("Episode is over; call reset().")

        outcomes = self.transition_model(self.mastery, self.fatigue, action)
        probs = np.array([o[0] for o in outcomes])
        idx = self.rng.choice(len(outcomes), p=probs / probs.sum())
        _, self.mastery, self.fatigue, correct = outcomes[idx]
        self.t += 1

        reward = self.step_reward(self.fatigue)
        done = self.t >= self.horizon
        if done:
            reward += self.terminal_reward(self.mastery)

        info = {"mastery": self.mastery, "fatigue": self.fatigue}
        return self.observe(correct), reward, done, info


# ---------------------------------------------------------------------------
# Simple policies for a first sanity check (proper baselines go in baselines.py)
# ---------------------------------------------------------------------------

def fixed_cycle_policy(obs: dict) -> int:
    """Review, recall, recall, break — repeated, ignoring the student."""
    return (REVIEW, RECALL, RECALL, BREAK)[obs["t"] % 4]


def fatigue_aware_policy(obs: dict) -> int:
    """Rest when tired, otherwise practice recall (review after a wrong answer)."""
    if obs["fatigue"] >= 2:
        return BREAK
    if obs["correct"] is False:
        return REVIEW
    return RECALL


def run_episode(env: MemoryLabEnv, policy, seed=None, verbose=False) -> float:
    obs = env.reset(seed=seed)
    total, done = 0.0, False
    if verbose:
        print(f"{'t':>3} {'action':<7} {'answer':<8} {'fatigue':>7} {'mastery*':>9} {'reward':>8}")
    while not done:
        action = policy(obs)
        obs, reward, done, info = env.step(action)
        total += reward
        if verbose:
            ans = {True: "correct", False: "wrong", None: "-"}[obs["correct"]]
            print(f"{obs['t']:>3} {ACTION_NAMES[action]:<7} {ans:<8} "
                  f"{obs['fatigue']:>7} {info['mastery']:>9} {reward:>8.2f}")
    if verbose:
        print(f"Total reward: {total:.2f}   (* mastery is hidden from the agent)")
    return total


def evaluate(policy, profile_name="steady", episodes=2000, seed=0) -> tuple[float, float]:
    env = MemoryLabEnv(profile=PROFILES[profile_name])
    rng = np.random.default_rng(seed)
    scores = [run_episode(env, policy, seed=int(rng.integers(1e9))) for _ in range(episodes)]
    return float(np.mean(scores)), float(np.std(scores) / np.sqrt(episodes))


# ---------------------------------------------------------------------------
# Sanity checks + demo
# ---------------------------------------------------------------------------

def _check_transition_model() -> None:
    """Every (state, action) distribution must sum to 1 and stay in bounds."""
    env = MemoryLabEnv()
    for profile in PROFILES.values():
        env.profile = profile
        for m in range(MAX_MASTERY + 1):
            for f in range(MAX_FATIGUE + 1):
                for a in ACTIONS:
                    outs = env.transition_model(m, f, a)
                    total = sum(o[0] for o in outs)
                    assert abs(total - 1) < 1e-9, (profile.name, m, f, a, total)
                    for _, m2, f2, _ in outs:
                        assert 0 <= m2 <= MAX_MASTERY and 0 <= f2 <= MAX_FATIGUE


if __name__ == "__main__":
    _check_transition_model()
    print("Transition model check passed.\n")

    print("=== One study session (fatigue-aware policy, steady learner) ===")
    run_episode(MemoryLabEnv(seed=42), fatigue_aware_policy, seed=42, verbose=True)

    print("\n=== Average reward over 2000 sessions (mean ± s.e.) ===")
    policies = {"fixed cycle": fixed_cycle_policy, "fatigue-aware": fatigue_aware_policy,
                "always recall": lambda o: RECALL}
    print(f"{'profile':<16}" + "".join(f"{n:>18}" for n in policies))
    for pname in PROFILES:
        row = f"{pname:<16}"
        for pol in policies.values():
            mean, se = evaluate(pol, pname)
            row += f"{mean:>11.2f} ± {se:.2f}"
        print(row)