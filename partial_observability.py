"""
Partial observability: what if the tutor cannot see the student's state exactly?

Every other experiment lets the tutor observe mastery, fatigue and attention perfectly. A real
tutor cannot: the website asks the student how they feel (self-reports can be wrong) and
estimates mastery from answers (lucky guesses and slips). That turns the MDP into a POMDP.

Observation model. Each step the tutor receives a reading of each of the three state variables.
With probability eps a reading is off by one level (to a random neighbouring level; at the ends
of the scale, the only neighbour). The student's true state evolves exactly as before.

Tutors
  full-obs      sees the true state (the earlier experiments; the upper reference)
  naive         treats the noisy reading as the truth and follows the optimal policy for it
  most-likely   keeps a belief over the 45 states, acts on the single most likely state
  belief        keeps a belief over the 45 states, chooses argmax_a sum_s b(s) Q*(s, a)   (QMDP)
  random        a random action each step (lower reference)

The belief is a Bayes filter, the same idea as the profile belief in adaptive_tutor.py:
  predict   b'(s') = sum_s b(s) P(s' | s, a)           (how students usually change)
  correct   b'(s') proportional to b'(s') * O(o | s')  (how likely this reading is from s')

Second setting: the tutor also does not know whether the student is A, B or C. It keeps a joint
belief over (profile, state), 3 x 45 = 135 hypotheses, and compares with an "adaptive naive"
tutor that updates its profile belief as if the readings were exact (as adaptive_tutor.py does).

Loss = share of the full-observation tutor's improvement over random that is given up.
"""
from __future__ import annotations

import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from adaptive_tutor import NAMES, build_models
from baselines import SESSION_LENGTH
from environment import N_A, N_F, N_M, N_STATES, START_STATE, STATES, state_index
from value_iteration import GAMMA

EPS = [0.0, 0.1, 0.2, 0.3, 0.5]
N_SESSIONS = 3000
_ST = np.array(STATES)                       # (45, 3): m, f, a of each state
START = state_index(*START_STATE)


def component_noise(levels: int, eps: float) -> np.ndarray:
    """L[x, o] = P(reading o | true level x): correct with prob 1-eps, else a neighbouring level."""
    L = np.zeros((levels, levels))
    for x in range(levels):
        nb = [y for y in (x - 1, x + 1) if 0 <= y < levels]
        L[x, x] = 1 - eps
        for y in nb:
            L[x, y] += eps / len(nb)
    return L


def observation_model(eps_m: float, eps_f: float, eps_a: float) -> np.ndarray:
    """O[s, o] for full states s and readings o (both indexed 0..44)."""
    Lm, Lf, La = component_noise(N_M, eps_m), component_noise(N_F, eps_f), component_noise(N_A, eps_a)
    return (Lm[_ST[:, 0]][:, _ST[:, 0]] * Lf[_ST[:, 1]][:, _ST[:, 1]] * La[_ST[:, 2]][:, _ST[:, 2]])


def run(true: str, tutor: str, models, O: np.ndarray, n=N_SESSIONS, seed=0):
    """Mean discounted return. Same seed -> same random numbers for every tutor (paired)."""
    M = models[true]
    cumP = np.cumsum(M["P"], axis=2); cumP[:, :, -1] = 1.0
    cumO = np.cumsum(O, axis=1); cumO[:, -1] = 1.0
    rng, act_rng = np.random.default_rng(seed), np.random.default_rng(seed + 1)
    Ps = np.stack([models[k]["P"] for k in NAMES])           # (3, 45, 3, 45)
    Qs = np.stack([models[k]["vi"].Q for k in NAMES])        # (3, 45, 3)
    pol = M["vi"].policy
    K = len(NAMES)

    s = np.full(n, START)
    disc = np.zeros(n)
    b = np.zeros((n, N_STATES)); b[:, START] = 1.0            # known start (new deck, rested, focused)
    jb = np.zeros((n, K, N_STATES)); jb[:, :, START] = 1.0 / K # joint belief over (profile, state)
    pb = np.full((n, K), 1.0 / K)                               # profile belief for the naive adaptive tutor
    obs = s.copy()
    prev_obs, prev_a = None, None
    rows = np.arange(n)

    for t in range(SESSION_LENGTH):
        u_t, u_o, u_a = rng.random(n)[:, None], rng.random(n)[:, None], act_rng.random(n)
        if tutor == "full-obs":
            a = pol[s]
        elif tutor == "naive":
            a = pol[obs]
        elif tutor == "most-likely":
            a = pol[b.argmax(axis=1)]
        elif tutor == "belief":
            a = np.einsum("ns,sa->na", b, M["vi"].Q).argmax(axis=1)
        elif tutor == "adaptive-naive":
            a = np.einsum("nk,kna->na", pb, Qs[:, obs, :]).argmax(axis=1)
        elif tutor == "adaptive-belief":
            a = np.einsum("nks,ksa->na", jb, Qs).argmax(axis=1)
        else:
            a = (u_a * 3).astype(int).clip(max=2)

        s2 = (cumP[s, a] < u_t).sum(axis=1)
        disc += GAMMA ** t * M["R"][s, a, s2]
        o2 = (cumO[s2] < u_o).sum(axis=1)                      # the noisy reading of the new state

        if tutor in ("most-likely", "belief"):
            pred = np.einsum("ns,nst->nt", b, M["P"][:, a, :].transpose(1, 0, 2))
            b = pred * O[:, o2].T
            b /= b.sum(axis=1, keepdims=True)
        elif tutor == "adaptive-belief":
            Pa = Ps[:, :, a, :].transpose(2, 0, 1, 3)           # (n, K, 45, 45)
            pred = np.einsum("nks,nkst->nkt", jb, Pa)
            jb = pred * O[:, o2].T[:, None, :]
            jb /= jb.sum(axis=(1, 2), keepdims=True)
        elif tutor == "adaptive-naive":
            like = np.maximum(Ps[:, obs, a, o2].T, 1e-6)       # treats readings as the true states
            pb = pb * like
            pb /= pb.sum(axis=1, keepdims=True)
        s, obs = s2, o2
    return disc.mean()


def loss_table(models, O, seed):
    out = {}
    for name in NAMES:
        v = {t: run(name, t, models, O, seed=seed) for t in
             ("full-obs", "naive", "most-likely", "belief", "adaptive-naive", "adaptive-belief", "random")}
        span = v["full-obs"] - v["random"]
        out[name] = {t: (v["full-obs"] - v[t]) / span for t in v}
    return out


def main():
    os.makedirs("results", exist_ok=True); os.makedirs("figures", exist_ok=True)
    models = build_models()
    tutors = ["naive", "most-likely", "belief", "adaptive-naive", "adaptive-belief"]
    rows = []
    print("Share of the full-observation tutor's improvement lost (all three readings noisy):")
    for eps in EPS:
        lt = loss_table(models, observation_model(eps, eps, eps), seed=11)
        for name in NAMES:
            rows.append({"setting": "all", "eps": eps, "profile": name, **{t: round(lt[name][t], 4) for t in tutors}})
        print(f"  eps={eps:.1f}  " + "  ".join(f"{t} {100*np.mean([lt[n][t] for n in NAMES]):5.1f}%" for t in tutors))

    print("\nWhich reading matters? (eps = 0.3 on one variable at a time)")
    for which, e in (("mastery only", (0.3, 0, 0)), ("fatigue only", (0, 0.3, 0)), ("attention only", (0, 0, 0.3))):
        lt = loss_table(models, observation_model(*e), seed=12)
        for name in NAMES:
            rows.append({"setting": which, "eps": 0.3, "profile": name, **{t: round(lt[name][t], 4) for t in tutors}})
        print(f"  {which:15s} " + "  ".join(f"{t} {100*np.mean([lt[n][t] for n in NAMES]):5.1f}%" for t in tutors)
              + "   | per profile naive: " + " ".join(f"{n} {100*lt[n]['naive']:.1f}%" for n in NAMES))

    with open("results/partial_observability.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    figure(rows, tutors)


def figure(rows, tutors):
    colors = {"naive": "#f47230", "most-likely": "#9aa3ad", "belief": "#257de0",
              "adaptive-naive": "#e8a33d", "adaptive-belief": "#00b894"}
    labels = {"naive": "naive (trusts the reading)", "most-likely": "most-likely state", "belief": "belief tutor (QMDP)",
              "adaptive-naive": "adaptive, trusts readings", "adaptive-belief": "adaptive + belief (135 hypotheses)"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    for t in tutors:
        ys = [100 * np.mean([r[t] for r in rows if r["setting"] == "all" and r["eps"] == e]) for e in EPS]
        ax.plot([100 * e for e in EPS], ys, marker="o", lw=2, color=colors[t], label=labels[t],
                ls="--" if t.startswith("adaptive") else "-")
    ax.set_xlabel("% of readings that are off by one level")
    ax.set_ylabel("% of improvement lost\n(vs a tutor that sees the true state)")
    ax.set_title("Noisy readings of mastery, fatigue and attention", loc="left")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(alpha=.3); ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    settings = ["mastery only", "fatigue only", "attention only"]
    shown = ["naive", "belief"]
    x = np.arange(len(settings)); w = 0.36
    for j, t in enumerate(shown):
        ys = [100 * np.mean([r[t] for r in rows if r["setting"] == st]) for st in settings]
        ax.bar(x + (j - .5) * w, ys, w - .03, color=colors[t], label=labels[t])
    ax.set_xticks(x, ["mastery\n(estimated from answers)", "fatigue\n(check-in)", "attention\n(check-in)"])
    ax.set_ylabel("% of improvement lost")
    ax.set_title("Which noisy reading hurts? (30% noise on one)", loc="left")
    ax.set_ylim(0, 32)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.grid(axis="y", alpha=.3); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("figures/fig14_partial_observability.png", dpi=160)
    print("\nwrote figures/fig14_partial_observability.png, results/partial_observability.csv")


if __name__ == "__main__":
    main()
