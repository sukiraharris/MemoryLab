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

**3. The wrong plan hurts, but one cautious plan works for everyone.** Using another profile's optimal policy on student B loses 19.5% (A's policy) or 47.4% (C's policy) of B's expected value, computed exactly by policy evaluation. But B's own review-heavy policy, which is also the optimal policy for an "average" student, loses at most 1.3% on A and C. With these profiles, a well-chosen general policy is almost as good as a personalised one.

**4. Q-learning recovers the optimal policy** without the transition probabilities: its actions are optimal in 89–93% of states, and its session reward matches value iteration within noise.

**5. Sensitivity.** Raising the fatigue penalty makes all tutors rest more. At `w_fatigue = 0.2` the optimal policy for profile C stops studying altogether, which shows how strongly the reward weights shape the result. The discount factor has little effect between 0.8 and 0.99.

**6. An adaptive tutor can work out who the student is.** Starting with no idea which profile it is teaching, a tutor that updates a Bayesian belief over the three profiles after every step identifies the student correctly in 86–98% of sessions by step 30, and comes within 1.1% of a tutor that is told the profile.

**7. Personalisation pays off once students are different enough.** Scaling the differences between profiles up shows the general policy holds until about 1.25× the normal differences, then loses up to 0.14 value on student B, while the adaptive tutor stays within 0.01 of the tutor that knows the profile. At 2.5× and beyond, student C's best plan is to stop studying; the adaptive tutor then sometimes rests while unsure whether it has A or C, learns little from resting, and loses value on A. It never experiments to find out who the student is.

**8. A tutor that experiments identifies students better, at a small cost.** The adaptive tutor above (QMDP) never takes an action just to learn who the student is. A Thompson-sampling tutor draws a profile from its belief each step and follows that profile's plan, so it sometimes tests a student it is unsure about. When students are very different (×2.75), it identifies the student correctly 98% of the time instead of 79–93% and cuts the value lost on student A from 0.21 to 0.09. The price of exploring is a slightly larger loss on B and C (for example 0.007 → 0.031 on B): the exploration-exploitation trade-off.

**9. Planning for a deadline and a goal changes the strategy.** A real session has a time limit and a target, so the tutor also solves a finite-horizon version of the MDP: the number of steps left becomes part of the state, and reaching mastery 3 by the end earns a bonus. Solved by backward induction, this time-aware tutor reaches the goal more often than the usual discounted policy, most of all for the student who tires quickly (C: 5% → 10% of sessions with 10 steps, 21% → 27% with 20, 38% → 43% with 30). It still rests early when there is time, but stops taking breaks near the deadline. For A and B the gain is 2–4 points.

**10. On students the tutor has never seen, the profiles' blind spot shows.** Every result above assumes the student is exactly A, B or C. `robustness.py` tests 200 random students in each of three groups and compares every tutor with an oracle that knows that exact student (loss = share of the oracle's improvement over random that a tutor gives up):
- *Exactly A, B or C* (sanity check) and *between A, B and C* (random mixes): every tutor stays within about 1% of the oracle. The adaptive tutor and the one-size policy lose 0.0–0.2%.
- *Beyond A, B and C* (every parameter scaled by a random 0.6–1.7× factor): all tutors lose about 7–8% on average; about half the students are within 5% of the oracle, the worst lose 45%. The adaptive tutor is no better than one-size here.
- **Why:** the loss tracks how far the student's balance between learning from review and learning from recall is from A/B/C's (rank correlation 0.65; average loss 4% when the balance is close, 24% when it is far). A, B and C differ only in attention and fatigue, and share the same learning rates, so the tutor cannot represent a student who learns much more from testing than from rereading, or the reverse.
- **First fix (failed):** nine hypotheses, A/B/C × three learning styles. Within one session it is *worse* everywhere (11.1% lost on unseen students, 4.7% on known ones), because 30 steps do not reveal learning style: after a session the belief in the right style is only 36–49%, against 79–98% for the right profile. Attention and fatigue change every step, while learning events are rare.
- **Second fix:** keep the belief across sessions, as the website does between visits. The nine-hypothesis tutor then improves every session, 11.1% → 8.2% → 7.3% → 6.4% → 6.0% on unseen students, and by session 5 beats the three-profile tutor (8.0%) by 1.9 ± 1.4 points (paired). The price is about 3% on students who really are A, B or C. A richer model of the student is more robust but slower to learn.

**11. When the tutor cannot see the student's state exactly (partial observability).** All other results let the tutor observe mastery, fatigue and attention perfectly. A real tutor gets noisy readings: the website estimates mastery from answers and asks how you feel. `partial_observability.py` makes every reading wrong by one level with probability ε and compares a *naive* tutor (trusts the reading) with a *belief* tutor that runs a Bayes filter over the 45 hidden states and acts on the belief-weighted Q-values (QMDP). Losses are measured against a tutor that sees the true state:
- Noise is costly: with 30% of readings off, the naive tutor loses 32% of its improvement over random; at 50%, 52%.
- The belief tutor recovers about a quarter of that at 30% noise (32% → 24%) and 41% at 50% noise (52% → 31%). Acting on the single most likely state is in between. The fully realistic version, which also does not know whether the student is A, B or C (a joint belief over 3 × 45 = 135 hypotheses), does almost as well (25% at 30% noise). An adaptive tutor that trusts the readings does about as badly as the naive one.
- **Which reading matters** (30% noise on one variable): noisy mastery costs the naive tutor 11.6%, and the belief tutor cuts that to 3.1%. Noisy fatigue costs 22% and filtering does not help (21.9%). Noisy attention barely matters (under 2%).
- **Why:** mastery changes slowly and predictably, so several noisy readings average into a good estimate (the belief's best guess is right 82–84% of the time against 70% for a single reading). Fatigue jumps around (every study step raises it with probability 0.25–0.70), so the latest reading carries most of the information and filtering helps little (70% → 76–77%). This supports the website's design, which estimates mastery with knowledge tracing, and says the reading most worth measuring well is fatigue.
- QMDP is an approximation (it assumes uncertainty disappears after one step). Here no action reveals more about the state than another, so that matters less, but the belief tutor is not the exact POMDP optimum.

## Web app

`docs/index.html` is the live site. Besides the simulation demos, it has a **Study for real** mode: you choose how many cards to master and how many minutes you have, then study a flashcard deck (CS 4100, Spanish, anatomy, or your own notes) and the adaptive tutor chooses review, test or break after every card from your answers, confidence ratings and check-ins. It tracks how well you know each card with Bayesian knowledge tracing, saves progress for spaced review, and shows the tutor's belief-weighted values for each action. Decisions use the time-aware planner from finding 9, with the steps left estimated from your pace and the time remaining. A focus mode hides everything except the card. A few safety rules sit on top of the trained policy, because a policy trained on simulated students can get stuck with a real person (for example, suggesting break after break). This is a working prototype, not evidence that it improves learning.

## Files

| File | What it does |
|---|---|
| `environment.py` | Student simulator: states, actions, profiles, transition model, rewards |
| `value_iteration.py` | Value iteration and exact policy evaluation |
| `baselines.py` | Random, fixed-schedule and simple-rule policies; the evaluation metrics |
| `q_learning.py` | Tabular Q-learning, compared with value iteration |
| `adaptive_tutor.py` | Tutors that identify the student with a Bayesian belief over profiles (QMDP and Thompson sampling) |
| `experiments.py` | Runs every experiment; writes `results/*.csv` and `figures/*.png` |
| `partial_observability.py` | Noisy readings of the state: naive vs Bayes-filter (QMDP) tutors, with and without knowing the profile (figure 14) |
| `robustness.py` | Tutors on 600 random students the tutor has never seen, plus the nine-hypothesis and multi-session follow-ups (figures 12–13) |
| `test_environment.py` | 21 behaviour tests |

## Run it

```bash
pip3 install -r requirements.txt
python3 test_environment.py    # 21/21 tests should pass
python3 value_iteration.py     # optimal policy per profile
python3 baselines.py           # baseline metrics
python3 q_learning.py          # Q-learning vs value iteration (~10 s)
python3 adaptive_tutor.py      # adaptive tutor vs one policy for everyone (~1 s)
python3 experiments.py         # all experiments, tables and figures 1-11 (~30 s)
python3 robustness.py          # unseen-student experiment, figures 12-13 (~90 s)
python3 partial_observability.py  # noisy readings, figure 14 (~1 min)
```

## Limitations

The simulator is a simplified model with hand-set parameters, chosen so that the trade-offs between learning, fatigue and attention are visible. It is not a validated model of human cognition, attention or ADHD, and the profiles are not diagnoses. The results describe how the algorithms behave under these assumptions. The sensitivity analysis shows that the conclusions depend on the reward weights, and showing that real students benefit would need a user study. The robustness experiment (finding 10) shows the clearest gap: the three profiles vary attention and fatigue but not how a student learns, and a single 30-step session is too short to learn that from scratch.