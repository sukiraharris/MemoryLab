"""
Quick behaviour tests for the MemoryLab simulator.
Run from the same folder as environment.py:   python3 test_environment.py
Each test checks that the simulated student behaves the way we designed it to.
"""

import numpy as np
from environment import (MemoryLabEnv, PROFILES, REVIEW, RECALL, BREAK,
                         MAX_MASTERY, _check_transition_model)


def final_mastery(action, profile="steady", episodes=500):
    """Average true mastery at the end of a session that always takes one action."""
    env = MemoryLabEnv(profile=PROFILES[profile])
    results = []
    for i in range(episodes):
        env.reset(seed=i)
        done = False
        while not done:
            _, _, done, info = env.step(action)
        results.append(info["mastery"])
    return np.mean(results)


def test_probabilities_are_valid():
    _check_transition_model()


def test_breaks_alone_teach_nothing():
    assert final_mastery(BREAK) == 0, "Resting all session should not create knowledge"


def test_reviewing_builds_mastery():
    assert final_mastery(REVIEW) > 1.5, "Reviewing all session should build knowledge"


def test_fast_forgetters_retain_less():
    assert final_mastery(REVIEW, "fast_forgetter") < final_mastery(REVIEW, "steady")


def test_mastery_is_hidden():
    obs = MemoryLabEnv(seed=0).reset()
    assert "mastery" not in obs, "The agent must not see mastery directly"


def test_studying_causes_fatigue_and_breaks_relieve_it():
    env = MemoryLabEnv(seed=1)
    env.reset(seed=1)
    for _ in range(10):
        env.step(RECALL)
    assert env.fatigue > 0, "Ten quizzes in a row should tire the student"
    for _ in range(5):
        env.step(BREAK)
    assert env.fatigue == 0, "Several breaks should let them recover"


def test_knowing_more_means_more_correct_answers():
    env = MemoryLabEnv()
    assert env.p_correct(MAX_MASTERY, 0) > env.p_correct(0, 0)
    assert env.p_correct(MAX_MASTERY, 2) < env.p_correct(MAX_MASTERY, 0), "Fatigue should cause slips"


def test_same_seed_same_session():
    def trace(seed):
        env = MemoryLabEnv()
        env.reset(seed=seed)
        return [env.step(RECALL)[0]["correct"] for _ in range(20)]
    assert trace(7) == trace(7), "Same seed must reproduce the same session"


if __name__ == "__main__":
    tests = [f for name, f in dict(globals()).items() if name.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")