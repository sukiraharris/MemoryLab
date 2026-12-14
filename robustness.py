"""
Robustness: what happens when the real student is none of A, B or C?

Every earlier result assumes the student is exactly one of the three profiles the tutor
knows about. Here we generate random students the tutor has never seen and compare the
tutors on them. Each random student gets its own optimal policy (value iteration on its
true parameters), which is the best any tutor could do: the "oracle".

Two populations, 200 students each:
  between  -- every parameter is a random mix of A, B and C (Dirichlet weights), so the
              student lies between the known profiles.
  beyond   -- the same mix, then every parameter (including the ones A, B and C share,
              such as how fast reviewing works or how fast you forget) is scaled by a
              random factor of roughly 0.6x to 1.7x, and attention gets an extra random
              swing. These students are outside what the tutor was built for.

Tutors (all use the same random numbers on the same student, so differences are paired):
  oracle      optimal policy for this exact student
  adaptive    QMDP tutor with a Bayesian belief over A, B, C
  thompson    Thompson-sampling tutor over A, B, C
  one-size    the policy optimal for an "average" student (= B's policy)
  A's / C's   the policy optimal for profile A or C
  random      a random action each step

Main measure: share of the achievable improvement lost,
    (oracle - tutor) / (oracle - random)
0 means as good as the oracle, 1 means no better than random. It is comparable across
students whose rewards are on very different scales.
"""
from __future__ import annotations

import csv
import os
from dataclasses import fields, replace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from adaptive_tutor import NAMES, average_student_policy, build_models
from baselines import SESSION_LENGTH
from environment import PROFILES, START_STATE, StudentProfile, build_mdp, state_index
from value_iteration import GAMMA, value_iteration

N_STUDENTS = 200
N_SESSIONS = 2000
LIKE_FLOOR = 1e-6            # a transition none of A/B/C allows must not zero every belief
FLOAT_FIELDS = [f.name for f in fields(StudentProfile) if f.type in ("float", float)]
TUTORS = ["oracle", "adaptive", "thompson", "adaptive-9", "thompson-9", "one-size", "A's policy", "C's policy", "random"]

# Iteration 2: the first run showed the losses come from students whose balance between learning
# from review and learning from recall differs from A/B/C (which all share p_review = .18,
# p_recall = .25). So the tutor gets a second dimension of hypotheses: each of A, B, C in three
# learning styles. Overall learning speed stays similar; only the balance changes.
STYLES = {"balanced": (0.18, 0.25), "reviewer": (0.27, 0.15), "tester": (0.13, 0.40)}


def build_model_set(profiles):
    """Transition arrays, Q-values and policies for a list of hypothesis profiles."""
    out = []
    for p in profiles:
        P, R = build_mdp(p)
        vi = value_iteration(P, R)
        out.append({"P": P, "R": R, "vi": vi})
    return out


def nine_profiles():
    return [replace(PROFILES[n], name=f"{n}-{st}", p_review=pr, p_recall=pc)
            for n in NAMES for st, (pr, pc) in STYLES.items()]


def sample_student(rng, population: str) -> StudentProfile:
    if population == "known":                     # sanity check: exactly A, B or C
        return replace(PROFILES[NAMES[int(rng.integers(3))]], name="X", label="known")
    w = rng.dirichlet([1.0, 1.0, 1.0])
    vals = {k: float(sum(w[i] * getattr(PROFILES[n], k) for i, n in enumerate(NAMES))) for k in FLOAT_FIELDS}
    if population == "beyond":
        for k in FLOAT_FIELDS:
            vals[k] *= float(np.exp(rng.normal(0.0, 0.3)))
        vals["p_attention_swing"] += float(rng.uniform(0.0, 0.15))
    for k in FLOAT_FIELDS:
        vals[k] = float(np.clip(vals[k], 0.0 if k == "p_attention_swing" else 0.01, 0.95))
    return replace(PROFILES["A"], name="X", label=population, **vals)


def distance_to_nearest(profile: StudentProfile) -> float:
    """Normalised parameter distance to the closest of A, B, C (each parameter scaled by A's value)."""
    def d(q):
        return np.sqrt(np.mean([((getattr(profile, k) - getattr(q, k)) / max(getattr(PROFILES["A"], k), 0.1)) ** 2
                                for k in FLOAT_FIELDS]))
    return min(d(PROFILES[n]) for n in NAMES)


def simulate(P_true, R_true, tutor, models, policy=None, n=N_SESSIONS, seed=0):
    """Discounted return of n sessions on the true student. Same seed => common random numbers.
    `models` is the tutor's list of hypotheses (dicts with P and vi)."""
    cum = np.cumsum(P_true, axis=2)
    cum[:, :, -1] = 1.0
    rng = np.random.default_rng(seed)
    act_rng = np.random.default_rng(seed + 1)
    s = np.full(n, state_index(*START_STATE))
    K = len(models)
    belief = np.full((n, K), 1.0 / K)
    Qs = np.stack([m["vi"].Q for m in models])
    Ps = np.stack([m["P"] for m in models])
    pols = np.stack([m["vi"].policy for m in models])
    disc = np.zeros(n)
    for t in range(SESSION_LENGTH):
        u_trans = rng.random(n)[:, None]        # drawn every step so all tutors share them
        u_act = act_rng.random(n)
        if tutor == "adaptive":
            a = np.einsum("nk,kna->na", belief, Qs[:, s, :]).argmax(axis=1)
        elif tutor == "thompson":
            k = (belief.cumsum(axis=1) < u_act[:, None]).sum(axis=1).clip(max=K - 1)
            a = pols[k, s]
        elif tutor == "random":
            a = (u_act * 3).astype(int).clip(max=2)
        else:
            a = policy[s]
        s2 = (cum[s, a] < u_trans).sum(axis=1)
        disc += GAMMA ** t * R_true[s, a, s2]
        like = np.maximum(Ps[:, s, a, s2].T, LIKE_FLOOR)
        belief = belief * like
        belief /= belief.sum(axis=1, keepdims=True)
        s = s2
    return disc.mean(), belief.argmax(axis=1)


def simulate_series(P_true, R_true, tutor, models, n_series=5, n=1000, seed=0, policy=None):
    """Iteration 3: the same student studies n_series sessions in a row. Each session starts from
    the start state again, but the tutor keeps its belief from the previous sessions (as the website
    does between visits). Returns the mean discounted return of each session."""
    cum = np.cumsum(P_true, axis=2)
    cum[:, :, -1] = 1.0
    rng = np.random.default_rng(seed)
    act_rng = np.random.default_rng(seed + 1)
    K = len(models)
    belief = np.full((n, K), 1.0 / K)
    Qs = np.stack([m["vi"].Q for m in models])
    Ps = np.stack([m["P"] for m in models])
    pols = np.stack([m["vi"].policy for m in models])
    out = []
    for _ in range(n_series):
        s = np.full(n, state_index(*START_STATE))
        disc = np.zeros(n)
        for t in range(SESSION_LENGTH):
            u_trans = rng.random(n)[:, None]
            u_act = act_rng.random(n)
            if tutor == "adaptive":
                a = np.einsum("nk,kna->na", belief, Qs[:, s, :]).argmax(axis=1)
            elif tutor == "thompson":
                k = (belief.cumsum(axis=1) < u_act[:, None]).sum(axis=1).clip(max=K - 1)
                a = pols[k, s]
            elif tutor == "random":
                a = (u_act * 3).astype(int).clip(max=2)
            else:
                a = policy[s]
            s2 = (cum[s, a] < u_trans).sum(axis=1)
            disc += GAMMA ** t * R_true[s, a, s2]
            belief = belief * np.maximum(Ps[:, s, a, s2].T, LIKE_FLOOR)
            belief /= belief.sum(axis=1, keepdims=True)
            s = s2
        out.append(disc.mean())
    return np.array(out)


SERIES_TUTORS = ["oracle", "adaptive", "adaptive-9", "thompson-9", "one-size", "random"]


def evaluate_series(population: str, models, seed: int, n_students=150, n_series=5):
    rng = np.random.default_rng(seed)
    three = [models[k] for k in NAMES]
    nine = build_model_set(nine_profiles())
    one_size = average_student_policy(models)
    rows = []
    for i in range(n_students):
        prof = sample_student(rng, population)
        P, R = build_mdp(prof)
        own = value_iteration(P, R).policy
        vals = {}
        for t in SERIES_TUTORS:
            hyp = nine if t.endswith("-9") else three
            pol = own if t == "oracle" else one_size if t == "one-size" else None
            vals[t] = simulate_series(P, R, t.replace("-9", ""), hyp, n_series, seed=5000 + i, policy=pol)
        span = vals["oracle"] - vals["random"]
        for k in range(n_series):
            rows.append({"population": population, "student": i, "session": k + 1,
                         **{f"lost_{t}": float((vals["oracle"][k] - vals[t][k]) / span[k]) if span[k] > 1e-9 else 0.0
                            for t in SERIES_TUTORS[1:-1]}})
    return rows


def evaluate(population: str, models, seed: int):
    rng = np.random.default_rng(seed)
    three = [models[k] for k in NAMES]
    nine = build_model_set(nine_profiles())
    one_size = average_student_policy(models)
    rows = []
    for i in range(N_STUDENTS):
        prof = sample_student(rng, population)
        P, R = build_mdp(prof)
        own = value_iteration(P, R).policy
        policies = {"oracle": own, "one-size": one_size,
                    "A's policy": models["A"]["vi"].policy, "C's policy": models["C"]["vi"].policy}
        vals, guess = {}, None
        for tutor in TUTORS:
            hyp = nine if tutor.endswith("-9") else three
            v, g = simulate(P, R, tutor.replace("-9", ""), hyp, policies.get(tutor), seed=1000 + i)
            vals[tutor] = v
            if tutor == "adaptive":
                guess = np.bincount(g, minlength=3) / len(g)
        span = vals["oracle"] - vals["random"]
        row = {"population": population, "student": i, "distance": distance_to_nearest(prof),
               "oracle_policy_differs_from_one_size": int((own != one_size).sum()),
               **{f"value_{t}": vals[t] for t in TUTORS},
               **{f"lost_{t}": (vals["oracle"] - vals[t]) / span if span > 1e-9 else 0.0 for t in TUTORS},
               **{f"adaptive_guess_{n}": guess[j] for j, n in enumerate(NAMES)},
               **{k: getattr(prof, k) for k in FLOAT_FIELDS}}
        rows.append(row)
    return rows


def mean_ci(x):
    x = np.asarray(x, float)
    return x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def main():
    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    models = build_models()
    rows = evaluate("known", models, seed=6) + evaluate("between", models, seed=7) + evaluate("beyond", models, seed=8)
    with open("results/robustness.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summary = []
    for pop in ("known", "between", "beyond"):
        R = [r for r in rows if r["population"] == pop]
        print(f"\n{pop}: {len(R)} students, distance to nearest profile median {np.median([r['distance'] for r in R]):.2f}")
        for t in TUTORS[1:]:
            lost = [r[f"lost_{t}"] for r in R]
            m, c = mean_ci(lost)
            within = np.mean([l <= 0.05 for l in lost])
            worst = max(lost)
            summary.append({"population": pop, "tutor": t, "mean_share_lost": round(m, 4), "ci95": round(c, 4),
                            "students_within_5pct": round(within, 3), "worst_share_lost": round(worst, 4)})
            print(f"  {t:11s} lost {100*m:5.1f}% ± {100*c:4.1f}   within 5% of oracle: {100*within:5.1f}%   worst {100*worst:5.1f}%")
        ad, one = np.array([r["lost_adaptive"] for r in R]), np.array([r["lost_one-size"] for r in R])
        ad9 = np.array([r["lost_adaptive-9"] for r in R])
        print(f"  adaptive-9 better than adaptive on {100*np.mean(ad9 < ad - 0.01):.0f}% of students, worse on {100*np.mean(ad9 > ad + 0.01):.0f}%")
        print(f"  adaptive better than one-size on {100*np.mean(ad < one - 0.01):.0f}% of students, "
              f"worse on {100*np.mean(ad > one + 0.01):.0f}% (margin 1 point)")
    with open("results/robustness_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    figure(rows)

    # ---- Iteration 3: keep the belief across five sessions ----
    series = evaluate_series("known", models, seed=16) + evaluate_series("beyond", models, seed=18)
    with open("results/robustness_sessions.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(series[0]))
        w.writeheader()
        w.writerows(series)
    print("\nBelief kept across sessions (% of achievable improvement lost, by session):")
    for pop in ("known", "beyond"):
        print(f"  {pop}")
        for t in SERIES_TUTORS[1:-1]:
            line = []
            for k in range(1, 6):
                m, c = mean_ci([r[f"lost_{t}"] for r in series if r["population"] == pop and r["session"] == k])
                line.append(f"{100*m:5.1f}±{100*c:3.1f}")
            print(f"    {t:11s} " + "  ".join(line))
    figure_series(series)


def figure(rows):
    shown = ["adaptive", "adaptive-9", "one-size", "A's policy", "C's policy"]
    colors = {"adaptive": "#257de0", "adaptive-9": "#00b894", "one-size": "#f47230", "A's policy": "#9aa3ad", "C's policy": "#c7ccd1"}
    pops = ("known", "between", "beyond")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1.05, 1]})
    ax = axes[0]
    x = np.arange(3)
    width = 0.16
    for j, t in enumerate(shown):
        ms, cs = zip(*[mean_ci([r[f"lost_{t}"] for r in rows if r["population"] == p]) for p in pops])
        ax.bar(x + (j - 2) * width, 100 * np.array(ms), width - 0.02, yerr=100 * np.array(cs), color=colors[t],
               label=t, capsize=2, error_kw={"lw": 0.8})
    ax.set_xticks(x, ["Exactly A, B or C", "Between A, B, C", "Beyond A, B, C"])
    ax.set_ylabel("% of achievable improvement lost\n(0 = as good as the oracle)")
    ax.set_title("Unseen students: how much each tutor gives up", loc="left")
    ax.legend(frameon=False, fontsize=9, ncol=2)
    ax.grid(axis="y", alpha=.3)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    R = [r for r in rows if r["population"] == "beyond"]
    style_gap = [abs(np.log(r["p_recall"] / r["p_review"]) - np.log(0.25 / 0.18)) for r in R]
    for t, mk in (("adaptive", "o"), ("adaptive-9", "^")):
        ax.scatter(style_gap, [100 * r[f"lost_{t}"] for r in R], s=16, marker=mk,
                   color=colors[t], alpha=.7, label=t + (" (3 hypotheses)" if t == "adaptive" else " (9 hypotheses)"), edgecolor="none")
    ax.set_xlabel("how far the student's review-vs-recall balance is from A/B/C's\n|log(p_recall / p_review) − log(.25 / .18)|")
    ax.set_ylabel("% of improvement lost")
    ax.set_title("'Beyond' students: what the 3-profile tutor misses", loc="left")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("figures/fig12_robustness.png", dpi=160)
    print("\nwrote figures/fig12_robustness.png, results/robustness.csv, results/robustness_summary.csv")


def figure_series(series):
    colors = {"adaptive": "#257de0", "adaptive-9": "#00b894", "thompson-9": "#7a4fd6", "one-size": "#f47230"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=False)
    for ax, pop, title in zip(axes, ("known", "beyond"), ("Students exactly A, B or C", "Students beyond A, B and C")):
        for t, c in colors.items():
            ms, cs = zip(*[mean_ci([r[f"lost_{t}"] for r in series if r["population"] == pop and r["session"] == k]) for k in range(1, 6)])
            ms, cs = 100 * np.array(ms), 100 * np.array(cs)
            ax.plot(range(1, 6), ms, marker="o", color=c, lw=2, label=t)
            ax.fill_between(range(1, 6), ms - cs, ms + cs, color=c, alpha=.15, lw=0)
        ax.set_xticks(range(1, 6))
        ax.set_xlabel("session number (belief carried over)")
        ax.set_title(title, loc="left")
        ax.grid(alpha=.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("% of achievable improvement lost")
    axes[1].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig("figures/fig13_robustness_sessions.png", dpi=160)
    print("wrote figures/fig13_robustness_sessions.png, results/robustness_sessions.csv")


if __name__ == "__main__":
    main()
