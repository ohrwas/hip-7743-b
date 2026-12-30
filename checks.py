"""Score the forecast against the 2022 to 2025 velocities, and shuffle both data sets.

Writes results/forecast_scores.csv.
"""
import numpy as np
import pandas as pd
from scipy.stats import chi2, spearmanr

from orbit import (draw, fit, gaia_visits, harps_2025, offsets, rv_design, rvbank, weights)


def forecast(rng):
    grid = np.load("data/grid_2021.npy")
    t, v, err, fibre = rvbank()
    d = pd.read_csv("results/velocities_2016_2025.csv")
    old = d.year < 2022
    # Put our velocities on RVBank's zero point, using only the nights both have.
    match = [abs(t - q).argmin() for q in d.year[old]]
    d["v"] = d.template_ms - np.median(d.template_ms[old].to_numpy() - v[match])
    new = d[~old]
    y, nv, ne = new.year.to_numpy(), new.v.to_numpy(), np.hypot(new.template_err_ms, 4.0).to_numpy()

    predicted, zero = [], []
    for j in rng.choice(len(grid), 8000, p=weights(grid[:, 3] + grid[:, 4])):
        z = draw(rv_design(t, fibre, *grid[j, :3]), v, err, rng)
        predicted.append(rv_design(y, np.ones(len(y)), *grid[j, :3]) @ z)
        zero.append(z[1])
    predicted, zero = np.array(predicted), np.median(zero)
    low, mid, high = np.percentile(predicted, [5, 50, 95], axis=0) - zero
    table = pd.DataFrame(dict(year=y, predicted_ms=mid, p05_ms=low, p95_ms=high,
                              measured_ms=nv - zero, measured_err_ms=ne))
    table.round(2).to_csv("results/forecast_scores.csv", index=False)
    print("Forecast from data up to 2021, against later velocities (m/s)")
    print(table.round({"year": 2}).round(1).to_string(index=False))

    r = nv - predicted.mean(0)
    x = r @ np.linalg.solve(np.cov(predicted.T) + np.diag(ne ** 2), r)
    print(f"Chi-square of the forecast {x:.1f} for {len(y)} points, chance {chi2.sf(x, len(y)):.3f}")
    flat = np.average(v[fibre == 1], weights=err[fibre == 1] ** -2)
    print(f"Chi-square of a constant velocity {(((nv - flat) / ne) ** 2).sum():.0f}")

    print("\nLine shapes against velocity, 16 spectra from 2016 on (rank correlation, chance)")
    for name in ("fwhm_kms", "contrast", "bisector_kms"):
        print(f"  {name:13s} {spearmanr(d[name], d.template_ms)[0]:+.2f}, "
              f"{spearmanr(d[name], d.template_ms)[1]:.2f}")


def best_gain(y, bases, flat):
    """Largest chi-square improvement over all periods, for whitened data y."""
    y = y - flat @ (flat.T @ y)
    return max(((q.T @ y) ** 2).sum() for q in bases)


def shuffle_harps(rng, n=300):
    t, v, err, fibre = harps_2025()
    off = np.linalg.qr(offsets(fibre) / err[:, None])[0]
    bases = []
    for P in np.exp(np.linspace(np.log(1), np.log(12), 160)):
        M = np.column_stack([f(2 * np.pi * t / P) for f in (np.sin, np.cos)]) / err[:, None]
        bases.append(np.linalg.qr(M - off @ (off.T @ M))[0])
    shuffled = []
    for _ in range(n):
        y = v.copy()
        for q in (0, 1):
            k = np.where(fibre == q)[0]
            y[k] = v[rng.permutation(k)]
        shuffled.append(best_gain(y / err, bases, off))
    print(f"\nHARPS: a circular orbit improves chi-square by {best_gain(v / err, bases, off):.0f}; "
          f"best of {n} shuffles {max(shuffled):.0f}")


def shuffle_gaia(rng, n=1500):
    """Average Gaia's readings within each visit, then shuffle the visits' leftover positions."""
    t, y, err, sin, cos, plx = gaia_visits()
    d = t - 2017.5
    straight = np.stack([plx, sin, cos, sin * d, cos * d], 1)

    # Drop outlying visits against a smooth path (up to a cubic), so that no period is favoured.
    smooth = np.column_stack([straight] + [h * d ** k for k in (2, 3) for h in (sin, cos)])
    keep = np.ones(len(t), bool)
    for _ in range(6):
        r = y - smooth @ fit(smooth[keep], y[keep], err[keep])[1]
        keep = abs(r) < 4 * max(1.4826 * np.median(abs(r[keep])), 0.02)
    d, y, err, sin, cos, straight = (x[keep] for x in (d, y, err, sin, cos, straight))
    err = np.hypot(err, 0.014)  # extra noise per visit, mas

    flat = np.linalg.qr(straight / err[:, None])[0]
    bases = []
    for P in np.exp(np.linspace(np.log(0.3), np.log(7), 160)):
        M = np.column_stack([f(2 * np.pi * d / P) * h
                             for f in (np.sin, np.cos) for h in (sin, cos)]) / err[:, None]
        bases.append(np.linalg.qr(M - flat @ (flat.T @ M))[0])
    y = y / err
    y = y - flat @ (flat.T @ y)
    shuffled = [best_gain(rng.permutation(y), bases, flat) for _ in range(n)]
    print(f"Gaia ({len(y)} visits): a circular orbit improves chi-square by "
          f"{best_gain(y, bases, flat):.0f}; best of {n} shuffles {max(shuffled):.0f}")


if __name__ == "__main__":
    rng = np.random.default_rng(5)
    forecast(rng)
    shuffle_harps(rng)
    shuffle_gaia(rng)
