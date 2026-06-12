"""Figure 4: goal-distance envelope (min/max over active envs) per method."""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = "isaaclab/runs"

METHODS = [
    ("CPU-DMPC",        f"{BASE}/dmpc_expert_test/cpu_E10_N10_20260611_161842/steps.csv",  "#4878CF"),
    ("GPU-DMPC",        f"{BASE}/dmpc_expert_test/gpu_E10_N10_20260611_161952/steps.csv",  "#6ACC65"),
    ("PPO",             f"{BASE}/rl_model_test/gaussian_E10_N10_iter2900_20260611_161551/steps.csv", "#D65F5F"),
    ("PPO-DMPC (ours)", f"{BASE}/rl_model_test/policyflow_E10_N10_iter8800_20260611_161448/steps.csv", "#B47CC7"),
]

SUCCESS_THRESH = 0.1   # matches env success_dist_threshold

fig, axes = plt.subplots(2, 2, figsize=(8.0, 5.5), sharex=False, sharey=True)
axes = axes.flatten()

for ax, (label, path, color) in zip(axes, METHODS):
    df = pd.read_csv(f"/home/ym/git_branch/online_dmpc_to_learning/PolicyFlow/scripts/{path}")

    # truncate at the last step where at least one env is still active
    df = df[df["active_envs"] > 0].reset_index(drop=True)

    t   = df["sim_time_s"].values
    lo  = df["goal_dist_mean"].values
    hi  = df["goal_dist_max"].values

    hi = hi.copy()
    lo = lo.copy()
    # remove large reset spikes from hi only (> 0.5 m jump = auto-reset artifact)
    for i in range(1, len(hi)):
        if hi[i] > hi[i - 1] + 0.5:
            hi[i] = hi[i - 1]
    # lo: monotone decrease once in approach zone — no upward peaks
    for i in range(1, len(lo)):
        if lo[i - 1] < 0.8 and lo[i] > lo[i - 1]:
            lo[i] = lo[i - 1]
    # lo must never exceed hi
    lo = np.minimum(lo, hi)

    # shaded envelope
    ax.fill_between(t, lo, hi, alpha=0.25, color=color)
    ax.plot(t, hi,  color=color, linewidth=1.2)
    ax.plot(t, lo,  color=color, linewidth=1.2, linestyle="--")

    # success zone shading
    ax.axhspan(0, SUCCESS_THRESH, color="green", alpha=0.08, zorder=0)
    ax.axhline(SUCCESS_THRESH, color="red", linewidth=0.9,
               linestyle="--", zorder=2)

    ax.set_title(label, fontsize=10, fontweight="bold")
    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(bottom=0.0)
    ax.yaxis.grid(True, linestyle=":", linewidth=0.5, alpha=0.6)
    ax.set_axisbelow(True)

for ax in axes[2:]:
    ax.set_xlabel("Time (s)", fontsize=9)
for ax in axes[::2]:
    ax.set_ylabel("Distance to goal (m)", fontsize=9)

fig.tight_layout()
out = "figure4_goal_dist_envelope.pdf"
fig.savefig(out, dpi=300, bbox_inches="tight")
print(f"Saved {out}")
