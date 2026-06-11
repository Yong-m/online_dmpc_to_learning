"""Figure 1: Action computation time vs. number of parallel environments (log-log)."""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ── Data ─────────────────────────────────────────────────────────────────────
E = np.array([10, 100, 1000])

data = {
    "CPU-DMPC":       np.array([107.48,   1047.68, 11461.57]),
    "GPU-DMPC":       np.array([ 71.29,    125.70,   352.37]),
    "PPO":            np.array([  1.10,      1.13,     1.99]),
    "PPO-DMPC (ours)":np.array([ 10.68,     10.84,    13.60]),
}

colors  = ["#e15759", "#f28e2b", "#4e79a7", "#59a14f"]
markers = ["s",       "^",       "o",       "D"      ]
zorders = [3,          3,         3,          4       ]

# ── Figure ────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(5.0, 3.8))

for (label, times), color, marker, zo in zip(data.items(), colors, markers, zorders):
    ax.plot(E, times, marker=marker, color=color, label=label,
            linewidth=1.8, markersize=7, zorder=zo)

# O(E) reference line anchored at CPU-DMPC E=10
e_ref = np.array([10, 1000])
cpu_e10 = data["CPU-DMPC"][0]
ax.plot(e_ref, cpu_e10 * (e_ref / 10), color="gray", linestyle="--",
        linewidth=1.0, zorder=1)
ax.text(200, cpu_e10 * (200 / 10) * 1.35, r"$O(E)$",
        color="gray", fontsize=9, va="bottom")

# O(1) reference line anchored at PPO-DMPC E=10
ppo_dmpc_e10 = data["PPO-DMPC (ours)"][0]
ax.axhline(ppo_dmpc_e10, color="gray", linestyle=":", linewidth=1.0, zorder=1)
ax.text(12, ppo_dmpc_e10 * 1.18, r"$O(1)$",
        color="gray", fontsize=9, va="bottom")

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xticks(E)
ax.get_xaxis().set_major_formatter(ticker.ScalarFormatter())
ax.set_xlabel("Number of parallel environments $E$", fontsize=11)
ax.set_ylabel("Action computation time (ms)", fontsize=11)
ax.set_title("Action computation time vs. $E$  ($N=10$ drones)", fontsize=11)
ax.legend(fontsize=9, loc="upper left")
ax.grid(True, which="both", linestyle="--", linewidth=0.4, alpha=0.6)
ax.set_xlim(7, 2000)
ax.set_ylim(0.5, 30000)

fig.tight_layout()
out = "figure1_action_time.pdf"
fig.savefig(out, dpi=300, bbox_inches="tight")
print(f"Saved: {out}")
plt.show()
