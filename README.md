# MemoryLab

**An adaptive study tutor built with reinforcement learning.**
CS 4100 (Artificial Intelligence) final project · Northeastern University · Fall 2026 · Sukira Harris

**[Try the live demo →](https://sukiraharris.github.io/MemoryLab/)**

MemoryLab decides, step by step, whether a student should **review** material, take a **recall quiz**, or **take a break**. The goal is long-term retention, measured after a delay so cramming doesn't pay, while keeping study time and fatigue down.

The hard part: a tutor can't see what a student knows. It only sees their answers, and answers are noisy because students guess, and they slip when tired. MemoryLab tracks a probability distribution over the student's hidden mastery and learns a study policy on top of it.

## Results so far (steady simulated learner, 20-step sessions)

| Tutor | Avg. reward | % of optimal |
|---|---:|---:|
| Optimal (value iteration, can see mastery) | 4.29 | 100% |
| Q-learning, full state (can see mastery) | 4.16 | 97% |
| **Q-learning, belief state (realistic)** | **3.32** | **78%** |
| Fixed cycle (review, quiz, quiz, break) | 0.62 | 15% |
| Fatigue-aware rule | −0.17 | — |
| Always quiz | −2.68 | — |

## How it works

- **`environment.py`**: the simulated learner, framed as an MDP. Hidden mastery (0–4), observed fatigue (0–2), three actions, and a stochastic transition model with learning, forgetting, guessing, slipping and fatigue. Four learner profiles.
- **`value_iteration.py`**: exact finite-horizon value iteration (backward induction). It sees the hidden mastery, so it gives the performance ceiling.
- **`q_learning.py`**: tabular Q-learning, plus a Bayesian knowledge-tracing filter (an HMM forward filter) that turns answer history into a belief over mastery.
- **`test_environment.py`**: 12 behaviour tests for the simulator, the solver and the filter.
- **`docs/index.html`**: the interactive demo. The same algorithms are ported to JavaScript and run in the browser.

## Run it

```bash
pip3 install -r requirements.txt
python3 test_environment.py    # 12/12 tests should pass
python3 environment.py         # one sample session + baseline comparison
python3 value_iteration.py     # optimal policy and the performance ceiling
python3 q_learning.py          # trains both Q-learning tutors (~1.5 min)
```

## Limitations

The learner model is a deliberately simple simulation with hand-set parameters. It is not a validated model of human memory, attention, or ADHD. The results compare algorithms under the simulator's assumptions; showing that real students learn better would need a user study.