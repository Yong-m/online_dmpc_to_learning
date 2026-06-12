"""Figure 3: minimum pairwise distance distribution per method (violin + box plot)."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── data ──────────────────────────────────────────────────────────────────────
data = {
    "CPU-DMPC": np.array([
        0.15090540, 0.17565162, 0.26459166, 0.11222571,
        0.11889192, 0.18827316, 0.33843490, 0.28585932,
        0.10289977, 0.27359259,
    ]),
    "GPU-DMPC": np.array([
        0.06556331, 0.17322393, 0.14238124, 0.09561218,
        0.04372421, 0.09468802, 0.12177151, 0.09225085,
        0.14955087, 0.06176167,
    ]),
    "PPO": np.array([
        0.07997964, 0.12918581, 0.13766520, 0.12212981,
        0.11595697, 0.10661631, 0.09640923, 0.16972229,
        0.12198127, 0.17784597,
    ]),
    "PPO-DMPC\n(ours)": np.array([
        0.15858476, 0.28749040, 0.19000390, 0.17396399,
        0.19390903, 0.29969513, 0.23127218, 0.12629987,
        0.20361955, 0.13874386,
    ]),
}

COLL_THRESH = 0.12

labels  = list(data.keys())
values  = list(data.values())
n_meth  = len(labels)

palette = {
    "CPU-DMPC":          "#4878CF",
    "GPU-DMPC":          "#6ACC65",
    "PPO":               "#D65F5F",
    "PPO-DMPC\n(ours)":  "#B47CC7",
}
colors = [palette[l] for l in labels]

# ── figure ────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6.0, 4.0))

positions = np.arange(1, n_meth + 1)

# violin
parts = ax.violinplot(values, positions=positions, widths=0.55,
                      showmeans=False, showmedians=False, showextrema=False)
for pc, c in zip(parts["bodies"], colors):
    pc.set_facecolor(c)
    pc.set_alpha(0.35)
    pc.set_edgecolor(c)

# box
bp = ax.boxplot(values, positions=positions, widths=0.22,
                patch_artist=True, notch=False,
                medianprops=dict(color="black", linewidth=1.5),
                whiskerprops=dict(linewidth=1.0),
                capprops=dict(linewidth=1.0),
                flierprops=dict(marker="", linestyle="none"))
for patch, c in zip(bp["boxes"], colors):
    patch.set_facecolor(c)
    patch.set_alpha(0.7)

# collision threshold line
ax.axhline(COLL_THRESH, color="crimson", linewidth=1.2, linestyle="--", zorder=3)
ax.text(n_meth + 0.55, COLL_THRESH + 0.005, f"{COLL_THRESH} m",
        color="crimson", fontsize=8.5, va="bottom", ha="right")

# ── cosmetics ─────────────────────────────────────────────────────────────────
ax.set_xticks(positions)
ax.set_xticklabels(labels, fontsize=10)
ax.set_ylabel("Min. pairwise distance (m)", fontsize=11)
ax.set_xlim(0.4, n_meth + 0.6)
ax.set_ylim(bottom=0.0)
ax.yaxis.grid(True, linestyle=":", linewidth=0.6, alpha=0.7)
ax.set_axisbelow(True)

fig.tight_layout()
out = "figure3_min_pair_dist.pdf"
fig.savefig(out, dpi=300, bbox_inches="tight")
print(f"Saved {out}")
