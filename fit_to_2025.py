"""Fit Gaia and all 21 HARPS nights from 2004 to 2025. These are the published numbers.

Writes data/grid_2025.npy and results/fit_to_2025.csv.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from orbit import Gaia, fit, harps_2025, offsets, rv_design, sample_orbits, summary

PERIODS = np.r_[np.linspace(3, 7, 101), np.exp(np.linspace(np.log(7.2), np.log(60), 20))]
GAIA, RV = Gaia(), harps_2025()


def grid_at(P):
    t, v, err, fibre = RV
    return [(P, e, T0, GAIA.chi2(P, e, T0), fit(rv_design(t, fibre, P, e, T0), v, err)[0])
            for e in np.arange(0, 0.75, 0.05) for T0 in 2017.5 + P * np.arange(0, 1, 1 / 60)]


if __name__ == "__main__":
    with ProcessPoolExecutor() as pool:
        grid = np.array([row for rows in pool.map(grid_at, PERIODS) for row in rows])
    np.save("data/grid_2025.npy", grid)
    t, v, err, fibre = RV
    print(f"No planet: chi-square {fit(offsets(fibre), v, err)[0]:.0f} for HARPS "
          f"({len(t)} nights), {GAIA.chi2_no_planet:.0f} for Gaia")
    for name, total in (("Gaia alone", grid[:, 3]), ("HARPS alone", grid[:, 4]),
                        ("Both", grid[:, 3] + grid[:, 4])):
        P, e, _, chi_gaia, chi_rv = grid[total.argmin()]
        print(f"{name}: best period {P:.2f} yr, eccentricity {e:.2f}, chi-square Gaia "
              f"{chi_gaia:.0f}, HARPS {chi_rv:.1f}; periods above 7 yr are worse by "
              f"{total[grid[:, 0] > 7].min() - total.min():.0f}")
    table = summary(sample_orbits(grid, grid[:, 3] + grid[:, 4], GAIA, RV, 4000))
    table.round(4).to_csv("results/fit_to_2025.csv", index_label="quantity")
    print("\nBoth, 5th / 50th / 95th percentile")
    print(table.round(3).to_string())
