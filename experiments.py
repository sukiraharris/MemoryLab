"""
MemoryLab — experiments for the final report

Runs every experiment in the project plan and saves tables to results/ and
figures to figures/:

  1. Optimal policy per profile (value iteration)        fig1_policies.png
  2. Value iteration convergence                         fig2_convergence.png
  3. Optimal vs baseline policies, four metrics           results/metrics.csv, fig3_metrics.png
  4. Example study sessions under the optimal policy      fig4_sessions.png
  5. Cross-profile transfer: policy for X used on Y       results/transfer.csv, fig5_transfer.png
  6. Sensitivity to reward weights and discount factor    results/sensitivity.csv, fig6_sensitivity.png
  7. Q-learning vs value iteration                        results/q_learning.csv, fig7_q_learning.png
  8. Adaptive tutor: identifying the student              results/adaptive.csv, fig8_identification.png
  9. How different must students be for personalisation   results/how_different.csv, fig9_how_different.png
 10. Exploration: QMDP vs Thompson sampling               fig10_exploration.png
 11. Time- and goal-aware planning                        results/time_goal.csv, fig11_time_goal.png

Run:  python3 experiments.py      (about 1 minute)
"""

from __future__ import annotations

import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from baselines import BASELINES, run_sessions, summarize, table_policy
from environment import (N_A, N_F, N_M, PROFILES, START_STATE, STATES,
                         RewardWeights, build_mdp, state_index)
from q_learning import compare_with_vi, q_learning
from value_iteration import GAMMA, finite_horizon_goal, solve_profile
import adaptive_tutor as AT

os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)

N_SESSIONS = 2000

# ---- Figure style (validated categorical palette; text stays in neutral inks) ----
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
PROFILE_COLOR = {"A": "#257de0", "B": "#f47230", "C": "#00b894"}
ACTION_COLOR = ["#257de0", "#f47230", "#e9e9e9"]          # review, recall, break
ACCENT, NEUTRAL = "#257de0", "#b8b8b8"
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.edgecolor": INK_2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False,
})


def plabel(name):
    return f"{name}: {PROFILES[name].label}"


def write_csv(path, header, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


# ---------------------------------------------------------------------------
# 1 & 2. Value iteration per profile
# ---------------------------------------------------------------------------

vi = {name: solve_profile(name) for name in PROFILES}
start = state_index(*START_STATE)

fig, axes = plt.subplots(N_A, len(PROFILES), figsize=(9, 8.2), sharex=True, sharey=True)
cmap = ListedColormap(ACTION_COLOR)
short = ("Review", "Recall", "Break")
for col, name in enumerate(PROFILES):
    table = vi[name].policy.reshape(N_M, N_F, N_A)
    for row, att in enumerate(reversed(range(N_A))):
        ax = axes[row, col]
        grid = table[:, :, att]
        ax.imshow(grid, cmap=cmap, vmin=0, vmax=2, origin="lower", aspect="auto")
        for m in range(N_M):
            for f in range(N_F):
                act = grid[m, f]
                ax.text(f, m, short[act], ha="center", va="center", fontsize=8,
                        color="white" if act < 2 else INK_2, fontweight="bold" if act < 2 else "normal")
        ax.set_xticks(range(N_F)); ax.set_yticks(range(N_M)); ax.grid(False)
        ax.set_xticks(np.arange(-.5, N_F), minor=True); ax.set_yticks(np.arange(-.5, N_M), minor=True)
        ax.grid(which="minor", color="white", linewidth=2); ax.tick_params(which="minor", length=0)
        for sp in ax.spines.values(): sp.set_visible(False)
        if row == 0: ax.set_title(plabel(name), fontsize=10)
        if col == 0: ax.set_ylabel(f"Attention {att}\n\nmastery")
        if row == N_A - 1: ax.set_xlabel("fatigue")
fig.suptitle("Optimal study action in each of the 45 states (value iteration, γ = 0.95)",
             x=0.02, ha="left", fontweight="bold", fontsize=12)
fig.tight_layout()
fig.savefig("figures/fig1_policies.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.5, 3.4))
for name in PROFILES:
    ax.semilogy(vi[name].deltas, color=PROFILE_COLOR[name], lw=2, label=plabel(name))
ax.axhline(1e-8, color=INK_2, lw=1, ls="--")
ax.text(len(vi["A"].deltas) * 0.98, 1.6e-8, "stopping threshold θ = 1e-8", ha="right", color=INK_2, fontsize=8)
ax.set_xlabel("sweep"); ax.set_ylabel("max |V change|")
ax.set_title("Value iteration converges in about 300 sweeps", loc="left")
ax.legend(fontsize=8)
fig.savefig("figures/fig2_convergence.png"); plt.close(fig)

# ---------------------------------------------------------------------------
# 3. Optimal vs baselines on the four metrics
# ---------------------------------------------------------------------------

POLICY_ORDER = ["Optimal (VI)"] + list(BASELINES)
metric_rows, summ = [], {}
for name, prof in PROFILES.items():
    pols = {"Optimal (VI)": table_policy(vi[name].policy), **BASELINES}
    for pname, pol in pols.items():
        s = summarize(run_sessions(prof, pol, n=N_SESSIONS, seed=1))
        summ[(name, pname)] = s
        metric_rows.append([name, pname] + [f"{s[k][0]:.4f}" for k in s] + [f"{s[k][1]:.4f}" for k in s])
keys = list(next(iter(summ.values())).keys())
write_csv("results/metrics.csv", ["profile", "policy"] + keys + [k + "_ci95" for k in keys], metric_rows)

panels = [("cumulative_reward", "Cumulative reward"), ("final_mastery", "Final mastery (0–4)"),
          ("avg_fatigue", "Average fatigue (0–2)"), ("mastery_per_study", "Mastery gained per study action")]
fig, axes = plt.subplots(len(panels), len(PROFILES), figsize=(10, 9), sharey=True)
for r, (key, title) in enumerate(panels):
    vals_all = [summ[(n, p)][key][0] for n in PROFILES for p in POLICY_ORDER]
    lo, hi = min(0, min(vals_all)), max(0, max(vals_all))
    pad = (hi - lo) * 0.18
    for c, name in enumerate(PROFILES):
        ax = axes[r, c]
        y = np.arange(len(POLICY_ORDER))[::-1]
        vals = [summ[(name, p)][key][0] for p in POLICY_ORDER]
        errs = [summ[(name, p)][key][1] for p in POLICY_ORDER]
        colors = [ACCENT] + [NEUTRAL] * (len(POLICY_ORDER) - 1)
        ax.barh(y, vals, xerr=errs, color=colors, height=0.62, error_kw=dict(ecolor=INK_2, lw=1, capsize=2))
        for yi, v, e in zip(y, vals, errs):
            ax.text(v + (e + pad * 0.1 if v >= 0 else -(e + pad * 0.1)), yi, f"{v:.2f}", va="center",
                    ha="left" if v >= 0 else "right", fontsize=8, color=INK)
        ax.set_xlim(lo - (pad if lo < 0 else 0), hi + pad)
        ax.axvline(0, color=INK_2, lw=0.8)
        ax.set_yticks(y); ax.set_yticklabels(POLICY_ORDER)
        ax.grid(axis="y", visible=False)
        if r == 0: ax.set_title(plabel(name), fontsize=10)
        if c == 0: ax.set_ylabel(title, fontsize=9, fontweight="bold")
fig.suptitle(f"Optimal policy vs baselines (mean of {N_SESSIONS} sessions of 30 steps, bars show 95% CI)",
             x=0.02, ha="left", fontweight="bold", fontsize=12)
fig.tight_layout()
fig.savefig("figures/fig3_metrics.png"); plt.close(fig)

# ---------------------------------------------------------------------------
# 4. Example sessions under each profile's optimal policy
# ---------------------------------------------------------------------------

fig, axes = plt.subplots(len(PROFILES), 1, figsize=(9, 7.5), sharex=True)
for ax, name in zip(axes, PROFILES):
    rec = run_sessions(PROFILES[name], table_policy(vi[name].policy), n=1, seed=7, record=True)
    states = [STATES[i] for i in rec["states"][:, 0]]
    t = np.arange(len(states))
    ax.step(t, [s[0] for s in states], where="post", color=INK, lw=2.4, label="mastery")
    ax.step(t, [s[1] for s in states], where="post", color=INK_2, lw=1.4, ls="--", label="fatigue")
    ax.step(t, [s[2] for s in states], where="post", color=NEUTRAL, lw=1.6, ls=":", label="attention")
    for i, a in enumerate(rec["actions"][:, 0]):
        ax.add_patch(plt.Rectangle((i, -0.85), 1, 0.45, color=ACTION_COLOR[a], lw=0,
                                   ec="white"))
    ax.set_ylim(-1, 4.4); ax.set_yticks(range(5))
    ax.set_title(plabel(name), loc="left", fontsize=10)
    ax.grid(axis="x", visible=False)
line_h, line_l = axes[0].get_legend_handles_labels()
handles = line_h + [plt.Rectangle((0, 0), 1, 1, color=c) for c in ACTION_COLOR]
labels = line_l + [f"action: {a.lower()}" for a in short]
axes[-1].set_xlabel("step")
fig.suptitle("One example session per profile under its optimal policy", x=0.02, ha="left",
             fontweight="bold", fontsize=12)
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.legend(handles, labels, ncol=6, loc="lower center", fontsize=8, bbox_to_anchor=(0.5, 0.0))
fig.savefig("figures/fig4_sessions.png"); plt.close(fig)

# ---------------------------------------------------------------------------
# 5. Cross-profile transfer
# ---------------------------------------------------------------------------

# Exact expected discounted value from the start state, by policy evaluation
# (no simulation noise), plus simulated 30-step session reward for reference.
from value_iteration import policy_evaluation

names = list(PROFILES)
V = np.zeros((3, 3)); T = np.zeros((3, 3)); T_ci = np.zeros((3, 3))
for j, dst in enumerate(names):
    P_d, R_d = build_mdp(PROFILES[dst])
    for i, src in enumerate(names):
        V[i, j] = policy_evaluation(P_d, R_d, vi[src].policy)[start]
        s = summarize(run_sessions(PROFILES[dst], table_policy(vi[src].policy), n=N_SESSIONS * 2, seed=2))
        T[i, j], T_ci[i, j] = s["cumulative_reward"]
own = V.diagonal()[None, :]
loss = V - own                                   # value lost vs the student's own optimal policy
loss_pct = 100 * loss / np.abs(own)
write_csv("results/transfer.csv",
          ["policy_from", "evaluated_on", "exact_discounted_value", "value_lost", "value_lost_pct",
           "simulated_session_reward", "ci95"],
          [[names[i], names[j], f"{V[i,j]:.4f}", f"{loss[i,j]:.4f}", f"{loss_pct[i,j]:.2f}",
            f"{T[i,j]:.4f}", f"{T_ci[i,j]:.4f}"] for i in range(3) for j in range(3)])

fig, ax = plt.subplots(figsize=(6.4, 4.8))
vmax = max(5.0, -loss_pct.min())
im = ax.imshow(-loss_pct, cmap="Blues", vmin=0, vmax=vmax)
for i in range(3):
    for j in range(3):
        txt = f"{V[i, j]:.3f}\nown policy" if i == j else f"{V[i, j]:.3f}\n{loss_pct[i, j]:+.1f}%"
        ax.text(j, i, txt, ha="center", va="center", fontsize=9,
                color="white" if -loss_pct[i, j] > vmax * 0.55 else INK)
ax.set_xticks(range(3)); ax.set_yticks(range(3))
ax.set_xticklabels([plabel(n).replace(": ", "\n") for n in names], fontsize=8)
ax.set_yticklabels([plabel(n).replace(": ", "\n") for n in names], fontsize=8)
ax.set_xlabel("student the policy is used on"); ax.set_ylabel("profile the policy was optimised for")
ax.grid(False)
cb = fig.colorbar(im, ax=ax, shrink=0.8)
cb.set_label("% of expected value lost vs own policy")
cb.ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:.0f}%"))
ax.set_title("Does a policy built for one student work for another?\n"
             "Exact expected discounted value from the start state", loc="left", fontsize=10)
fig.savefig("figures/fig5_transfer.png"); plt.close(fig)

# ---------------------------------------------------------------------------
# 6. Sensitivity to reward weights and discount factor
# ---------------------------------------------------------------------------

fatigue_ws = [0.0, 0.025, 0.05, 0.1, 0.2, 0.4]
gammas = [0.8, 0.9, 0.95, 0.99]
sens_rows = []
sens = {"w": {n: [] for n in names}, "g": {n: [] for n in names}}
for name in names:
    for wf in fatigue_ws:
        w = RewardWeights(w_fatigue=wf)
        pol = solve_profile(name, w).policy
        s = summarize(run_sessions(PROFILES[name], table_policy(pol), n=N_SESSIONS, weights=w, seed=3))
        sens["w"][name].append((s["break_share"][0], s["final_mastery"][0]))
        sens_rows.append([name, "w_fatigue", wf, f"{s['break_share'][0]:.4f}", f"{s['final_mastery'][0]:.4f}",
                          f"{s['avg_fatigue'][0]:.4f}"])
    for g in gammas:
        pol = solve_profile(name, gamma=g).policy
        s = summarize(run_sessions(PROFILES[name], table_policy(pol), n=N_SESSIONS, seed=3))
        sens["g"][name].append((s["break_share"][0], s["final_mastery"][0]))
        sens_rows.append([name, "gamma", g, f"{s['break_share'][0]:.4f}", f"{s['final_mastery'][0]:.4f}",
                          f"{s['avg_fatigue'][0]:.4f}"])
write_csv("results/sensitivity.csv", ["profile", "parameter", "value", "break_share", "final_mastery", "avg_fatigue"],
          sens_rows)

fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), sharey="row")
for col, (key, xs, xlabel) in enumerate([("w", fatigue_ws, "fatigue penalty weight  w_fatigue  (default 0.05)"),
                                         ("g", gammas, "discount factor  γ  (default 0.95)")]):
    for row, (idx, ylabel, fmt) in enumerate([(0, "share of steps on breaks", "{:.0%}"),
                                              (1, "final mastery (0–4)", "{:.1f}")]):
        ax = axes[row, col]
        for name in names:
            ys = [v[idx] for v in sens[key][name]]
            ax.plot(range(len(xs)), ys, marker="o", ms=5, lw=2, color=PROFILE_COLOR[name], label=plabel(name),
                    mec="white", mew=1.2)
        if row == 0:
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.set_xticks(range(len(xs))); ax.set_xticklabels([str(x) for x in xs])
        if col == 0: ax.set_ylabel(ylabel)
        if row == 1: ax.set_xlabel(xlabel)
axes[0, 0].legend(fontsize=8)
fig.suptitle("How reward weights and the discount factor change the optimal policy", x=0.02, ha="left",
             fontweight="bold", fontsize=12)
fig.tight_layout()
fig.savefig("figures/fig6_sensitivity.png"); plt.close(fig)

# ---------------------------------------------------------------------------
# 7. Q-learning vs value iteration
# ---------------------------------------------------------------------------

q_rows, curves = [], {}
for name, prof in PROFILES.items():
    Q, curve = q_learning(prof, seed=0)
    curves[name] = curve
    cmp = compare_with_vi(prof, Q)
    q_s = summarize(run_sessions(prof, table_policy(Q.argmax(axis=1)), n=N_SESSIONS, seed=1))
    q_rows.append([name, f"{cmp['agreement']:.4f}", f"{cmp['value_error']:.4f}",
                   f"{q_s['cumulative_reward'][0]:.4f}", f"{summ[(name, 'Optimal (VI)')]['cumulative_reward'][0]:.4f}",
                   f"{q_s['final_mastery'][0]:.4f}"])
write_csv("results/q_learning.csv", ["profile", "policy_agreement_with_vi", "mean_abs_value_error",
                                     "q_learning_reward", "vi_reward", "q_learning_final_mastery"], q_rows)

fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=False)
for ax, name in zip(axes, names):
    ep, r = zip(*curves[name])
    ax.plot(ep, r, color=PROFILE_COLOR[name], lw=2, label="Q-learning (greedy policy)")
    ax.axhline(summ[(name, "Optimal (VI)")]["cumulative_reward"][0], color=INK, ls="--", lw=1.3, label="value iteration")
    ax.axhline(summ[(name, "Simple rule")]["cumulative_reward"][0], color=INK_2, ls=":", lw=1.3, label="simple rule")
    ax.set_title(plabel(name), loc="left", fontsize=10)
    ax.set_xlabel("training sessions")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x/1000:.0f}k"))
axes[0].set_ylabel("cumulative reward per session")
axes[0].legend(fontsize=8, loc="lower right")
fig.suptitle("Q-learning learns the optimal policy without knowing the transition probabilities",
             x=0.02, ha="left", fontweight="bold", fontsize=12)
fig.tight_layout()
fig.savefig("figures/fig7_q_learning.png"); plt.close(fig)

# ---------------------------------------------------------------------------
# 8. Adaptive tutor that identifies the student
# ---------------------------------------------------------------------------

models = AT.build_models()
adaptive_rows = AT.compare(models, n=10_000)
write_csv("results/adaptive.csv", ["profile", "tutor", "discounted_return", "ci95", "pct_vs_oracle",
                                   "session_reward", "final_mastery"],
          [[r["profile"], r["tutor"], f"{r['discounted']:.4f}", f"{r['discounted_ci']:.4f}",
            f"{r['pct_of_oracle_gap']:.2f}", f"{r['reward']:.4f}", f"{r['mastery']:.4f}"] for r in adaptive_rows])
ident = {k: AT.run(k, "adaptive", models, n=5000, record_belief=True) for k in names}

fig, ax = plt.subplots(figsize=(7, 3.8))
for k in names:
    ax.plot(range(1, 31), ident[k]["map_correct"][1:], color=PROFILE_COLOR[k], lw=2, label=plabel(k))
ax.axhline(1 / 3, color=INK_2, ls=":", lw=1.2)
ax.text(30, 1 / 3 + 0.02, "chance (1 in 3)", ha="right", color=INK_2, fontsize=8)
ax.set_ylim(0, 1.02); ax.set_xlim(1, 30)
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.set_xlabel("step of the session"); ax.set_ylabel("sessions where the tutor's\nbest guess is correct")
ax.set_title("The adaptive tutor works out who the student is as the session goes on", loc="left")
ax.legend(fontsize=8, loc="lower right")
fig.savefig("figures/fig8_identification.png"); plt.close(fig)

# ---------------------------------------------------------------------------
# 9. How different must students be before personalisation pays off?
# ---------------------------------------------------------------------------

scales = [0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0]
sweep = {k: {"one": [], "adapt": [], "ts": [], "one_ci": [], "adapt_ci": [], "ts_ci": []} for k in names}
ident_sweep = {"adapt": [], "ts": []}
sweep_rows = []
for sc in scales:
    m = AT.build_models(profiles=AT.scaled_profiles(sc))
    avg = AT.average_student_policy(m)
    for k in names:
        o = AT.run(k, "oracle", m, 8000, seed=11)["discounted"]
        a = AT.run(k, "adaptive", m, 8000, seed=11)["discounted"]
        g = AT.run(k, "fixed", m, 8000, seed=11, policy=avg)["discounted"]
        th = AT.run(k, "thompson", m, 8000, seed=11)["discounted"]
        la, lg, lt = a - o, g - o, th - o          # same seed: same students, different tutors
        ci = lambda x: 1.96 * x.std(ddof=1) / np.sqrt(len(x))
        sweep[k]["adapt"].append(-la.mean()); sweep[k]["one"].append(-lg.mean()); sweep[k]["ts"].append(-lt.mean())
        sweep[k]["adapt_ci"].append(ci(la)); sweep[k]["one_ci"].append(ci(lg)); sweep[k]["ts_ci"].append(ci(lt))
        sweep_rows.append([sc, k, f"{o.mean():.4f}", f"{-lg.mean():.4f}", f"{-la.mean():.4f}", f"{-lt.mean():.4f}"])
    ident_sweep["adapt"].append(np.mean([AT.run(k, "adaptive", m, 3000, seed=5, record_belief=True)["map_correct"][30] for k in names]))
    ident_sweep["ts"].append(np.mean([AT.run(k, "thompson", m, 3000, seed=5, record_belief=True)["map_correct"][30] for k in names]))
write_csv("results/how_different.csv", ["scale", "profile", "oracle_return", "one_size_loss", "qmdp_adaptive_loss",
                                        "thompson_loss"], sweep_rows)

fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
for ax, k in zip(axes, names):
    ax.axvspan(2.45, 3.05, color=GRID, lw=0)
    for key, color, ls, label in (("one", INK_2, "-", "one policy for everyone"),
                                  ("adapt", PROFILE_COLOR[k], "-", "adaptive tutor (QMDP)"),
                                  ("ts", PROFILE_COLOR[k], "--", "adaptive tutor (Thompson)")):
        y, e = np.array(sweep[k][key]), np.array(sweep[k][key + "_ci"])
        ax.fill_between(scales, y - e, y + e, color=color, alpha=0.15, lw=0)
        ax.plot(scales, y, color=color, lw=2, ls=ls, marker="o" if ls == "-" else "s", ms=4,
                mec="white", mew=1, label=label)
    ax.axvline(1, color=INK_2, lw=0.8, ls="--")
    ax.text(1.04, 0.255, "profiles as\nin the report", fontsize=7.5, color=INK_2, va="top")
    ax.set_title(f"Student {plabel(k)}", loc="left", fontsize=10)
    ax.set_xlabel("how different the students are\n(× the normal profile differences)")
    ax.set_xticks([0, 0.5, 1, 1.5, 2, 2.5, 3])
for ax in axes:
    ax.text(2.75, 0.255, "C gives up\nstudying", fontsize=7.5, color=INK_2, ha="center", va="top")
axes[0].set_ylabel("value lost vs a tutor that\nknows the profile (lower is better)")
axes[0].set_ylim(-0.01, 0.26)
from matplotlib.lines import Line2D
fig.legend([Line2D([], [], color=INK_2, lw=2, marker="o", ms=4),
            Line2D([], [], color=INK, lw=2, marker="o", ms=4),
            Line2D([], [], color=INK, lw=2, ls="--", marker="s", ms=4)],
           ["one policy for everyone (grey)", "adaptive tutor, QMDP (solid, student's colour)",
            "adaptive tutor, Thompson sampling (dashed)"],
           ncol=3, loc="lower center", fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
fig.suptitle("One policy for everyone works while students are similar; adaptive tutors keep up as they diverge",
             x=0.02, ha="left", fontweight="bold", fontsize=11.5)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig("figures/fig9_how_different.png"); plt.close(fig)

# ---------------------------------------------------------------------------
# 10. Exploration: does Thompson sampling identify the student better?
# ---------------------------------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
ax = axes[0]
ax.plot(scales, ident_sweep["adapt"], color=INK_2, lw=2, marker="o", ms=4, mec="white", label="QMDP (never explores)")
ax.plot(scales, ident_sweep["ts"], color=ACCENT, lw=2, ls="--", marker="s", ms=4, mec="white", label="Thompson sampling")
ax.axhline(1 / 3, color=INK_2, ls=":", lw=1); ax.text(1.5, 1 / 3 + 0.015, "chance (1 in 3)", ha="center", fontsize=8, color=INK_2)
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0)); ax.set_ylim(0.3, 1.02)
ax.set_xlabel("how different the students are (×)"); ax.set_ylabel("student identified\ncorrectly by step 30")
ax.set_title("Identification (mean over A, B, C)", loc="left", fontsize=10); ax.legend(fontsize=8, loc="lower right")
ax = axes[1]
w = 0.26; xs = np.arange(len(scales))
for j, k in enumerate(names):
    diff = np.array(sweep[k]["adapt"]) - np.array(sweep[k]["ts"])     # > 0: Thompson loses less
    ax.bar(xs + (j - 1) * w, diff, w, color=PROFILE_COLOR[k], label=f"student {k}")
ax.axhline(0, color=INK_2, lw=0.8)
ax.set_xticks(xs); ax.set_xticklabels([str(s_) if s_ in (0, 1, 2, 3) or s_ == 2.5 else "" for s_ in scales])
ax.set_xlabel("how different the students are (×)"); ax.set_ylabel("value saved by Thompson\n(QMDP loss − Thompson loss)")
ax.set_title("Exploring helps A at extremes, costs a little elsewhere", loc="left", fontsize=10); ax.legend(fontsize=8, loc="upper left")
ax.grid(axis="x", visible=False)
fig.suptitle("Exploration vs exploitation: a tutor that experiments learns who the student is",
             x=0.02, ha="left", fontweight="bold", fontsize=11.5)
fig.tight_layout()
fig.savefig("figures/fig10_exploration.png"); plt.close(fig)

# ---------------------------------------------------------------------------
# 11. Time- and goal-aware planning: the student has a deadline and a target
# ---------------------------------------------------------------------------

_M = np.array([s_[0] for s_ in STATES])
budgets = [6, 10, 15, 20, 30, 45, 60]
GOAL = 3

def goal_run(profile, policy_at, H, goal, n=4000, seed=21):
    """Simulate n sessions of H steps; policy_at(s, steps_left) -> actions.
    Returns (share reaching the goal, break share by steps left)."""
    P_, R_ = build_mdp(profile); cum = np.cumsum(P_, axis=2); cum[:, :, -1] = 1.0
    rng = np.random.default_rng(seed); s_ = np.full(n, start); hit = np.zeros(n, bool); brk = []
    for t in range(H):
        a_ = policy_at(s_, H - t); brk.append((a_ == 2).mean())
        s_ = (cum[s_, a_] < rng.random(n)[:, None]).sum(axis=1); hit |= _M[s_] >= goal
    return hit.mean(), np.array(brk)

tg_rows, tg = [], {k: {"stat": [], "time": []} for k in names}
for name in names:
    P_, R_ = build_mdp(PROFILES[name]); stat = vi[name].policy
    for H in budgets:
        _, fh = finite_horizon_goal(P_, R_, H, GOAL)
        a_, _ = goal_run(PROFILES[name], lambda s_, k: stat[s_], H, GOAL)
        b_, _ = goal_run(PROFILES[name], lambda s_, k: fh[k - 1][s_], H, GOAL)
        tg[name]["stat"].append(a_); tg[name]["time"].append(b_)
        tg_rows.append([name, H, GOAL, f"{a_:.4f}", f"{b_:.4f}"])
write_csv("results/time_goal.csv", ["profile", "steps_available", "goal_mastery", "stationary_reach", "time_aware_reach"], tg_rows)

P_C, R_C = build_mdp(PROFILES["C"]); _, fhC = finite_horizon_goal(P_C, R_C, 30, GOAL)
_, brk_time = goal_run(PROFILES["C"], lambda s_, k: fhC[k - 1][s_], 30, GOAL)
_, brk_stat = goal_run(PROFILES["C"], lambda s_, k: vi["C"].policy[s_], 30, GOAL)

fig, axes = plt.subplots(1, 4, figsize=(13, 3.7))
for ax, name in zip(axes[:3], names):
    ax.plot(budgets, tg[name]["stat"], color=INK_2, lw=2, marker="o", ms=4, mec="white", label="usual tutor (no deadline)")
    ax.plot(budgets, tg[name]["time"], color=PROFILE_COLOR[name], lw=2, marker="o", ms=4, mec="white", label="time- and goal-aware")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0)); ax.set_ylim(0, 1)
    ax.set_title(f"Student {plabel(name)}", loc="left", fontsize=10); ax.set_xlabel("steps available")
axes[0].set_ylabel(f"sessions reaching\nmastery {GOAL} by the deadline"); axes[0].legend(fontsize=8, loc="lower right")
ax = axes[3]
steps_left = np.arange(30, 0, -1)
ax.plot(steps_left, brk_stat, color=INK_2, lw=2, label="usual tutor")
ax.plot(steps_left, brk_time, color=PROFILE_COLOR["C"], lw=2, label="time-aware")
ax.invert_xaxis(); ax.set_xlabel("steps left until the deadline"); ax.set_ylabel("share of sessions\ntaking a break")
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0)); ax.set_ylim(0, 1)
ax.set_title("Student C: breaks stop near the deadline", loc="left", fontsize=10); ax.legend(fontsize=8, loc="upper left")
fig.suptitle("Planning for the time available helps most when time is short", x=0.02, ha="left", fontweight="bold", fontsize=11.5)
fig.tight_layout()
fig.savefig("figures/fig11_time_goal.png"); plt.close(fig)

# ---------------------------------------------------------------------------
# Printed summary
# ---------------------------------------------------------------------------

print("=== 1. Optimal policy: share of session steps per action ===")
for name in names:
    s = run_sessions(PROFILES[name], table_policy(vi[name].policy), n=N_SESSIONS, seed=1, record=True)
    shares = np.bincount(s["actions"].ravel(), minlength=3) / s["actions"].size
    print(f"  {plabel(name):<26} review {shares[0]:.0%}   recall {shares[1]:.0%}   break {shares[2]:.0%}")

print(f"\n=== 3. Metrics (mean of {N_SESSIONS} sessions) ===")
print(f"  {'':<26}{'policy':<16}{'mastery':>9}{'reward':>9}{'fatigue':>9}{'gain/study':>12}")
for name in names:
    for p in POLICY_ORDER:
        s = summ[(name, p)]
        print(f"  {plabel(name) if p == POLICY_ORDER[0] else '':<26}{p:<16}{s['final_mastery'][0]:>9.2f}"
              f"{s['cumulative_reward'][0]:>9.2f}{s['avg_fatigue'][0]:>9.2f}{s['mastery_per_study'][0]:>12.3f}")

print("\n=== 5. Transfer: expected value lost when using another profile's optimal policy (exact) ===")
for i, src in enumerate(names):
    print("  policy from " + src + ":  " + "   ".join(
        f"on {dst} {loss_pct[i, j]:+6.1f}%" for j, dst in enumerate(names)))

print("\n=== 7. Q-learning vs value iteration ===")
for row in q_rows:
    print(f"  {row[0]}: agreement {float(row[1]):.0%}, reward {float(row[3]):.2f} vs VI {float(row[4]):.2f}")
print("\n=== 8. Adaptive tutor (discounted 30-step return, change vs oracle) ===")
for r in adaptive_rows:
    if r["tutor"] in ("Adaptive (Bayesian)", "Average-student policy"):
        print(f"  student {r['profile']}: {r['tutor']:<24} {r['pct_of_oracle_gap']:+6.1f}%")
for k in names:
    print(f"  student {k} identified correctly by step 10: {ident[k]['map_correct'][10]:.0%}, by step 30: {ident[k]['map_correct'][30]:.0%}")

print("\n=== 9. Value lost vs oracle as students become more different (student B) ===")
for sc, one, ad in zip(scales, sweep["B"]["one"], sweep["B"]["adapt"]):
    print(f"  ×{sc:<5} one policy for everyone {one:.3f}   adaptive tutor {ad:.3f}")

print("\n=== 10. QMDP vs Thompson sampling (value lost vs oracle; identification by step 30) ===")
for i, sc in enumerate(scales):
    print(f"  ×{sc:<5}" + "".join(f"  {k}: {sweep[k]['adapt'][i]:.3f} vs {sweep[k]['ts'][i]:.3f}" for k in names)
          + f"   identified {ident_sweep['adapt'][i]:.0%} vs {ident_sweep['ts'][i]:.0%}")
print(f"\n=== 11. Reaching mastery {GOAL} by a deadline: usual tutor vs time-aware ===")
for name in names:
    print(f"  {plabel(name):<26}" + "  ".join(f"{H}:{a_:.0%}->{b_:.0%}" for H, a_, b_ in zip(budgets, tg[name]["stat"], tg[name]["time"])))
print("\nSaved tables in results/ and figures in figures/.")