"""Fit Gaia and the HARPS nights up to 2021, and try to break the result.

Repeats the fit with the other HARPS velocity reduction and with each observing season left out,
then tests whether stellar activity could explain the velocities.
Writes data/grid_2021.npy and results/fit_to_2021.csv.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from orbit import (Gaia, curves, fit, offsets, rv_design, rvbank, sample_orbits, summary, year,
                   FIBRE_CHANGE)

SEASONS = {"2004": (2004, 2005), "2012": (2012, 2013), "2013": (2013.5, 2014),
           "2016": (2016, 2017), "2018": (2018, 2019), "2019": (2019, 2020),
           "2020": (2020.5, 2021.3), "2021": (2021.5, 2022)}
PERIODS = np.r_[np.linspace(3, 7, 81), np.exp(np.linspace(np.log(7.2), np.log(100), 24))]


def velocity_sets():
    sets = {"template velocities": rvbank("RV_mlc_nzp"), "HARPS pipeline": rvbank("RV_drs_nzp")}
    for name, (a, b) in SEASONS.items():
        t, *rest = rvbank("RV_mlc_nzp")
        keep = ~((t > a) & (t < b))
        sets["without " + name] = (t[keep], *(x[keep] for x in rest))
    return sets


def grid_at(P):
    rows = []
    for e in np.arange(0, 0.65, 0.1):
        for T0 in 2017.5 + P * np.arange(0, 1, 1 / (24 if e == 0 else 36)):
            rows.append([P, e, T0, GAIA.chi2(P, e, T0)] + [
                fit(rv_design(t, fibre, P, e, T0), v, err)[0] for t, v, err, fibre in SETS.values()])
    return rows


def activity(best):
    """Does any activity indicator explain the velocities, or follow the orbit?"""
    d = pd.read_csv("data/rvbank_hip7743.csv").sort_values("BJD").iloc[1:]
    t, fibre = year(d.BJD.to_numpy()), (d.BJD.to_numpy() > FIBRE_CHANGE).astype(int)
    v, err = d.RV_mlc_nzp.to_numpy(), np.hypot(d.e_RV_mlc_nzp.to_numpy(), 3.5)
    off, one = offsets(fibre), np.ones(len(t))
    planet = np.column_stack(curves(t, *best)[2:])
    rng = np.random.default_rng(0)
    print("\nActivity: chi-square of the velocities, and the chance that the indicator follows "
          "the orbit by luck")
    print(f"  offsets only {fit(off, v, err)[0]:.0f}, with planet "
          f"{fit(np.c_[off, planet], v, err)[0]:.1f}")
    for name in ["BIS", "FWHM_DRS", "CONTRAST_DRS", "dLW", "Halpha", "NaD1", "CRX", "RHKp"]:
        x = d[name].to_numpy(float).copy()
        x[x < -9e4] = np.nan
        x[np.isnan(x)] = np.nanmedian(x)
        for q in (0, 1):
            x[fibre == q] -= np.median(x[fibre == q])
        x /= x.std()
        gain = lambda y: 1 - fit(np.c_[off, planet], y, one)[0] / fit(off, y, one)[0]
        real, shuffled = gain(x), []
        for _ in range(4000):
            y = x.copy()
            for q in (0, 1):
                i = np.where(fibre == q)[0]
                y[i] = y[rng.permutation(i)]
            shuffled.append(gain(y))
        alone, both = fit(np.c_[off, x], v, err)[0], fit(np.c_[off, x, planet], v, err)[0]
        print(f"  {name:13s} indicator alone {alone:4.0f}, planet still improves it by "
              f"{alone - both:4.0f}, chance {np.mean(np.array(shuffled) >= real):.2f}")


GAIA, SETS = Gaia(), velocity_sets()

if __name__ == "__main__":
    with ProcessPoolExecutor() as pool:
        grid = np.array([row for rows in pool.map(grid_at, PERIODS) for row in rows])
    np.save("data/grid_2021.npy", grid)
    print(f"Gaia alone: chi-square {grid[:, 3].min():.0f} with an orbit, "
          f"{GAIA.chi2_no_planet:.0f} without")

    for k, (name, (t, v, err, fibre)) in enumerate(SETS.items()):
        total = grid[:, 3] + grid[:, 4 + k]
        good = grid[total < total.min() + 4, 0]
        print(f"Gaia + {name:20s} {len(t)} nights: best period {grid[total.argmin(), 0]:.2f} yr "
              f"({good.min():.2f} to {good.max():.2f}); periods above 7 yr are worse by "
              f"{total[grid[:, 0] > 7].min() - total.min():.0f}")

    tables = []
    for k, name in enumerate(["template velocities", "HARPS pipeline"]):
        samples = sample_orbits(grid, grid[:, 3] + grid[:, 4 + k], GAIA, SETS[name], 600)
        tables.append(summary(samples).assign(velocities=name))
        print(f"\nGaia + {name}, 5th / 50th / 95th percentile")
        print(tables[-1][["p05", "p50", "p95"]].round(3).to_string())
        print("Share of orbits above 13 Jupiter masses:", (samples.mass_mjup > 13).mean())
    pd.concat(tables).round(4).to_csv("results/fit_to_2021.csv", index_label="quantity")
    activity(grid[(grid[:, 3] + grid[:, 4]).argmin(), :3])
