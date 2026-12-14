"""
Behaviour tests for MemoryLab (v2).
Run from the project folder:   python3 test_environment.py
Each test checks that the simulated student, or an algorithm, behaves as designed.
"""

import numpy as np

from baselines import run_sessions, table_policy, fixed_policy, random_policy, simple_rule_policy
from environment import (BREAK, MAX_F, N_STATES, PROFILES, RECALL, REVIEW, START_STATE,
                         StudentSimulator, build_mdp, check_model, state_index, transition)
from value_iteration import policy_evaluation, solve_profile, value_iteration

A = PROFILES["A"]


def gain_prob(profile, m, f, a, action):
    return sum(q for q, (m2, _, _) in transition(profile, m, f, a, action) if m2 == m + 1)


def test_45_states_and_valid_probabilities():
    assert N_STATES == 45
    check_model()


def test_breaks_never_increase_mastery():
    for m in range(5):
        assert gain_prob(A, m, 0, 2, BREAK) == 0


def test_attention_and_fatigue_affect_learning():
    assert gain_prob(A, 1, 0, 2, RECALL) > gain_prob(A, 1, 0, 0, RECALL), "Low attention should hurt recall"
    assert gain_prob(A, 1, 0, 2, REVIEW) > gain_prob(A, 1, 2, 2, REVIEW), "Fatigue should hurt review"


def test_recall_is_better_than_review_when_focused_but_needs_prior_mastery():
    assert gain_prob(A, 2, 0, 2, RECALL) > gain_prob(A, 2, 0, 2, REVIEW)
    assert gain_prob(A, 0, 0, 2, RECALL) < gain_prob(A, 0, 0, 2, REVIEW)


def test_profile_c_tires_faster():
    def tire(p):
        return sum(q for q, (_, f2, _) in transition(p, 1, 0, 2, RECALL) if f2 == 1)
    assert tire(PROFILES["C"]) > tire(A)


def test_breaks_reduce_fatigue():
    res = run_sessions(A, lambda s, t, rng: np.full(len(s), RECALL if t < 10 else BREAK), n=500, length=20)
    assert res["avg_fatigue"].mean() < 1.5
    sim = StudentSimulator(A, seed=0)
    for _ in range(10):
        sim.step(RECALL)
    tired = sim.state[1]
    for _ in range(8):
        sim.step(BREAK)
    assert sim.state[1] < tired or tired == 0


def test_same_seed_same_session():
    def trace(seed):
        sim = StudentSimulator(A)
        sim.reset(seed=seed)
        return [sim.step(t % 3)[0] for t in range(30)]
    assert trace(5) == trace(5)


def test_value_iteration_matches_exact_policy_evaluation():
    for name in PROFILES:
        res = solve_profile(name)
        P, R = build_mdp(PROFILES[name])
        assert np.allclose(policy_evaluation(P, R, res.policy), res.V, atol=1e-6)


def test_optimal_policy_beats_every_baseline():
    for name, prof in PROFILES.items():
        P, R = build_mdp(prof)
        res = solve_profile(name)
        best = res.V[state_index(*START_STATE)]
        for pol in (fixed_policy, random_policy, simple_rule_policy):
            sim = run_sessions(prof, pol, n=1000, seed=1)["cumulative_reward"].mean()
            opt = run_sessions(prof, table_policy(res.policy), n=1000, seed=1)["cumulative_reward"].mean()
            assert opt > sim, (name, pol.__name__)


def test_profiles_get_different_optimal_policies():
    pols = {n: solve_profile(n).policy for n in PROFILES}
    assert (pols["A"] != pols["B"]).sum() > 0
    assert (pols["A"] != pols["C"]).sum() > 0


def test_q_learning_matches_value_iteration():
    from q_learning import compare_with_vi, q_learning
    Q, _ = q_learning(A, episodes=8000, eval_every=10**9)
    assert compare_with_vi(A, Q)["agreement"] > 0.8


def test_adaptive_tutor_identifies_students():
    import adaptive_tutor as AT
    models = AT.build_models()
    for k in PROFILES:
        res = AT.run(k, "adaptive", models, n=1000, record_belief=True)
        assert res["map_correct"][30] > 0.8, (k, res["map_correct"][30])


def test_adaptive_tutor_is_close_to_oracle():
    import adaptive_tutor as AT
    models = AT.build_models()
    for k in PROFILES:
        oracle = AT.run(k, "oracle", models, n=4000)["discounted"].mean()
        adaptive = AT.run(k, "adaptive", models, n=4000)["discounted"].mean()
        assert oracle - adaptive < 0.03, (k, oracle, adaptive)


def test_scaled_profiles_match_originals_at_scale_1():
    import adaptive_tutor as AT
    assert AT.scaled_profiles(1.0) == PROFILES
    same = AT.scaled_profiles(0.0)
    assert same["B"].p_attention_swing == 0 and same["C"].p_fatigue_recall == A.p_fatigue_recall


def test_thompson_explores_when_students_differ_a_lot():
    import adaptive_tutor as AT
    m = AT.build_models(profiles=AT.scaled_profiles(3.0))
    qmdp = AT.run("A", "adaptive", m, n=2000, seed=5, record_belief=True)["map_correct"][30]
    ts = AT.run("A", "thompson", m, n=2000, seed=5, record_belief=True)["map_correct"][30]
    assert ts > qmdp + 0.1, (qmdp, ts)


def test_time_aware_policy_reaches_goal_at_least_as_often():
    from value_iteration import finite_horizon_goal
    import numpy as np
    P, R = build_mdp(PROFILES["C"])
    stat = solve_profile("C").policy
    _, fh = finite_horizon_goal(P, R, 10, 3)
    m = np.array([s[0] for s in __import__("environment").STATES])
    cum = np.cumsum(P, axis=2); cum[:, :, -1] = 1
    def reach(pol_at, n=4000):
        rng = np.random.default_rng(0); s = np.full(n, state_index(*START_STATE)); hit = np.zeros(n, bool)
        for t in range(10):
            a = pol_at(s, 10 - t); s = (cum[s, a] < rng.random(n)[:, None]).sum(axis=1); hit |= m[s] >= 3
        return hit.mean()
    assert reach(lambda s, k: fh[k - 1][s]) > reach(lambda s, k: stat[s])


def test_time_aware_policy_does_not_rest_on_the_last_step_when_short_of_the_goal():
    """With one step left, a rested student below the goal should study, not rest."""
    from value_iteration import finite_horizon_goal
    from environment import STATES
    for name in PROFILES:
        P, R = build_mdp(PROFILES[name])
        _, fh = finite_horizon_goal(P, R, 20, 3)
        for i, (m, f, a) in enumerate(STATES):
            if m < 3 and f == 0:
                assert fh[0][i] != BREAK, (name, m, f, a)


def test_random_students_have_valid_parameters():
    import robustness as RB
    rng = np.random.default_rng(0)
    for pop in ("between", "beyond"):
        for _ in range(50):
            p = RB.sample_student(rng, pop)
            P, _ = build_mdp(p)
            assert np.allclose(P.sum(axis=2), 1.0), "transition rows must sum to 1"
            assert all(0.0 <= getattr(p, k) <= 0.95 for k in RB.FLOAT_FIELDS)


def test_oracle_beats_random_on_an_unseen_student():
    import robustness as RB
    from adaptive_tutor import build_models
    models = build_models()
    p = RB.sample_student(np.random.default_rng(3), "beyond")
    P, R = build_mdp(p)
    own = value_iteration(P, R).policy
    three = [models[k] for k in ("A", "B", "C")]
    v_oracle, _ = RB.simulate(P, R, "oracle", three, own, n=2000, seed=1)
    v_random, _ = RB.simulate(P, R, "random", three, n=2000, seed=1)
    assert v_oracle > v_random


def test_observation_model_rows_sum_to_one_and_zero_noise_is_exact():
    import partial_observability as PO
    O = PO.observation_model(0.3, 0.2, 0.1)
    assert np.allclose(O.sum(axis=1), 1.0)
    assert np.allclose(PO.observation_model(0, 0, 0), np.eye(N_STATES))


def test_belief_tutor_beats_naive_tutor_when_mastery_readings_are_noisy():
    import partial_observability as PO
    from adaptive_tutor import build_models
    models = build_models()
    O = PO.observation_model(0.3, 0.0, 0.0)
    naive = PO.run("A", "naive", models, O, n=3000, seed=2)
    belief = PO.run("A", "belief", models, O, n=3000, seed=2)
    assert belief > naive, (belief, naive)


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