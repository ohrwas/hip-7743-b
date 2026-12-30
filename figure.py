"""Draw the velocities and the fitted orbit as results/velocities.png."""
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from orbit import curves, draw, fit, harps_2025, offsets, rv_design, weights

INK, MUTED, GRID, BLUE, ORANGE = "#0b0b0b", "#52514e", "#e1e0d9", "#257de0", "#f47230"

grid, rng = np.load("data/grid_2025.npy"), np.random.default_rng(2)
total = grid[:, 3] + grid[:, 4]
t, v, err, fibre = harps_2025()
times = np.linspace(2004.4, 2027, 1400)


def velocity(orbit, z):
    return np.column_stack(curves(times, *orbit)[2:]) @ z[2:]


paths = [velocity(grid[j, :3], draw(rv_design(t, fibre, *grid[j, :3]), v, err, rng))
         for j in rng.choice(len(grid), 1500, p=weights(total))]
low, high = np.percentile(paths, [5, 95], axis=0)
best = grid[total.argmin(), :3]
z = fit(rv_design(t, fibre, *best), v, err)[1]
y, new = v - offsets(fibre) @ z[:2], t > 2022

plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#c3c2b7", "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
fig, ax = plt.subplots(figsize=(11, 4.9))
ax.fill_between(times, low, high, color=BLUE, alpha=0.18, lw=0, label="90% range")
ax.plot(times, velocity(best, z), color=BLUE, lw=2, label="Best orbit, about 4.3 years")
ax.errorbar(t[~new], y[~new], err[~new], fmt="o", color=INK, ms=7, mec="w",
            label="HARPS, used to find it (2004 to 2021)")
ax.errorbar(t[new], y[new], err[new], fmt="D", color=ORANGE, ms=8, mec="w",
            label="HARPS, newer (2022 to 2025)")
ax.set(xlim=(2004.3, 2027), ylim=(-52, 60), ylabel="Star's velocity (m/s)")
ax.grid(axis="y", color=GRID, lw=0.7)
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=4, frameon=False, fontsize=9.5)
ax.set_title("HIP 7743: the newer measurements follow a 4.3-year orbit", loc="left",
             weight="bold", fontsize=14, pad=34)
fig.tight_layout()
fig.savefig("results/velocities.png", dpi=160)
