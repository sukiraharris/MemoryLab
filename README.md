# MemoryLab

**An adaptive study system using reinforcement learning.**
CS 4100 (Artificial Intelligence) final project · Northeastern University · Fall 2026 · Sukira Harris

MemoryLab models studying as a Markov Decision Process. At each step an agent decides whether a simulated student should **review** material, do **active recall**, or **take a break**, aiming to build mastery while keeping fatigue and wasted study time down. The main question: **do students with different characteristics need different study strategies?**

## The MDP

| Component | Definition |
|---|---|
| State | (mastery 0–4, fatigue 0–2, attention 0–2): 45 states, start at (0, 0, 2) |
| Actions | review, active recall, break |
| Transitions | probabilistic; learning depends on attention and fatigue; recall needs some prior mastery; small chance of forgetting |
| Reward | `1.0 × mastery gained − 0.05 × fatigue − 0.05 per step` |
| Discount | γ = 0.95 |

Three student profiles share everything except their transition probabilities:

- **A: stable attention**
- **B: fluctuating attention.** Attention jumps up or down at random, whatever the action.
- **C: fatigues quickly.** Fatigue rises faster and recovers more slowly.

## Key results (30-step sessions, 2,000 simulated sessions each)

**1. Different students get different optimal strategies.** Share of session steps per action under each profile's optimal policy:

| Profile | Review | Recall | Break |
|---|---:|---:|---:|
| A: stable attention | 29% | 26% | 45% |
| B: fluctuating attention | 50% | 11% | 39% |
| C: fatigues quickly | 25% | 15% | 60% |

B relies on review, because recall depends heavily on attention. C rests most.

**2. The optimal policy beats every baseline on all four metrics for every profile.** For example, for profile A it reaches final mastery 2.50 vs 2.18 (simple rule), 1.59 (fixed schedule) and 1.61 (random), with average fatigue 0.34 vs 1.06–1.29.

**3. Personalisation matters most for the fluctuating-attention student.** Using another profile's optimal policy on student B loses 19.5% (A's policy) or 47.4% (C's policy) of B's expected value. A and C lose at most 2.7%. Computed exactly by policy evaluation.

**4. Q-learning recovers the optimal policy** without the transition probabilities: its actions are optimal in 89–93% of states, and its session reward matches value iteration within noise.

**5. Sensitivity.** Raising the fatigue penalty makes all tutors rest more. At `w_fatigue = 0.2` the optimal policy for profile C stops studying altogether, which shows how strongly the reward weights shape the result. The discount factor has little effect between 0.8 and 0.99.

## Files

| File | What it does |
|---|---|
| `environment.py` | Student simulator: states, actions, profiles, transition model, rewards |
| `value_iteration.py` | Value iteration and exact policy evaluation |
| `baselines.py` | Random, fixed-schedule and simple-rule policies; the evaluation metrics |
| `q_learning.py` | Tabular Q-learning, compared with value iteration |
| `experiments.py` | Runs every experiment; writes `results/*.csv` and `figures/*.png` |
| `test_environment.py` | 11 behaviour tests |

## Run it

```bash
pip3 install -r requirements.txt
python3 test_environment.py    # 11/11 tests should pass
python3 value_iteration.py     # optimal policy per profile
python3 baselines.py           # baseline metrics
python3 q_learning.py          # Q-learning vs value iteration (~10 s)
python3 experiments.py         # all experiments, tables and figures (~15 s)
```

## Limitations

The simulator is a simplified model with hand-set parameters, chosen so that the trade-offs between learning, fatigue and attention are visible. It is not a validated model of human cognition, attention or ADHD, and the profiles are not diagnoses. The results describe how the algorithms behave under these assumptions. The sensitivity analysis shows that the conclusions depend on the reward weights, and showing that real students benefit would need a user study.
