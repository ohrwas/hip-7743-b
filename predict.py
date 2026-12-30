"""Forecast HIP 7743's velocity after 2021 using only the data up to 2021.

Writes results/predictions.csv, in m/s relative to the offset of the newer HARPS fibres.
"""
import numpy as np
import pandas as pd

from orbit import draw, rv_design, rvbank, weights

grid, rng = np.load("data/grid_2021.npy"), np.random.default_rng(3)
times = np.arange(2021.9, 2027.01, 0.1)
curves = []
for k, column in enumerate(["RV_mlc_nzp", "RV_drs_nzp"]):
    t, v, err, fibre = rvbank(column)
    for j in rng.choice(len(grid), 4000, p=weights(grid[:, 3] + grid[:, 4 + k])):
        z = draw(rv_design(t, fibre, *grid[j, :3]), v, err, rng)
        curves.append(rv_design(times, np.ones(len(times)), *grid[j, :3]) @ z - z[1])

low, mid, high = np.percentile(curves, [5, 50, 95], axis=0).round(1)
table = pd.DataFrame(dict(year=times.round(1), p05_ms=low, p50_ms=mid, p95_ms=high))
table.to_csv("results/predictions.csv", index=False)
print(table.iloc[::5].to_string(index=False))
