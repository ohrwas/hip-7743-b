"""Measure HIP 7743's velocity in the 16 HARPS spectra from 2016 to 2025.

Each spectrum is compared with a template made from the other 15, in up to 70 pieces between 4400
and 6860 A, leaving out regions with strong lines from the Earth's air. HARPS's own velocities and
its line-shape numbers, used in the activity check, are read from the archive's pipeline products.
Writes results/velocities_2016_2025.csv.
"""
import glob
import io
import tarfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.interpolate import CubicSpline

from orbit import year

C = 299792458.0
GRID = np.arange(np.log(4400), np.log(6860), 800 / C)  # log wavelength, 0.8 km/s steps
PIECES = np.array_split(np.arange(len(GRID)), 70)
AIR = [(5300, 5345), (5870, 5985), (6270, 6330), (6465, 6600), (6860, np.inf)]


def read(path):
    """The spectrum as a spline in log wavelength, and HARPS's own numbers for it."""
    with fits.open(path) as h:
        wave = h[1].data["WAVE"][0].astype(float)
        flux = h[1].data["FLUX"][0].astype(float)
    flux = np.where(np.isfinite(flux) & (flux > 0), flux, 0)
    info = {}
    with tarfile.open(path[:-5] + ".tar") as tar:
        for m in tar.getmembers():
            if not m.name.endswith("_A.fits"):
                continue
            if "_ccf_" in m.name or "_bis_" in m.name:
                header = fits.open(io.BytesIO(tar.extractfile(m).read()))[0].header
                key = lambda k: header.get("ESO DRS " + k)
                if "_ccf_" in m.name:
                    info.update(bjd=key("BJD"), ccf_ms=key("CCF RVC") * 1e3,
                                ccf_err_ms=key("CCF NOISE") * 1e3, fwhm_kms=key("CCF FWHM"),
                                contrast=key("CCF CONTRAST"))
                else:
                    info["bisector_kms"] = key("BIS SPAN")
    return info, CubicSpline(np.log(wave), flux)


def measure(k, spectra, velocity):
    """Velocity correction for spectrum k, its error, reduced chi-square and pieces used."""
    def shifted(j):
        s = spectra[j](GRID + velocity[j] / C)
        return s, np.maximum(np.convolve(s, np.ones(801) / 801, "same"), 1)

    top = bottom = 0
    for j in range(len(spectra)):
        if j != k:
            s, level = shifted(j)
            top, bottom = top + s, bottom + level
    template = top / bottom
    slope = np.gradient(template, GRID)
    s, level = shifted(k)
    wave = np.exp(GRID + velocity[k] / C)
    in_air = np.any([(wave > a) & (wave < b) for a, b in AIR], axis=0)

    shifts, errors = [], []
    for q in PIECES:
        q = q[(q > 800) & (q < len(GRID) - 800)]
        q = q[~in_air[q]]
        if len(q) < 200:
            continue
        x = np.linspace(-1, 1, len(q))
        A = np.stack([template[q], template[q] * x, template[q] * x * x, slope[q]], 1)
        A = A * level[q][:, None]
        root = 1 / np.sqrt(np.maximum(level[q], 5))
        ok = np.ones(len(q), bool)
        for _ in range(4):
            M = A[ok] * root[ok][:, None]
            cov = np.linalg.inv(M.T @ M)
            z = cov @ (M.T @ (s[q][ok] * root[ok]))
            d = (s[q] - A @ z) * root
            scatter = d[ok].std()
            ok = abs(d) < 4 * scatter
        shifts.append(z[3] / z[0] * C)
        errors.append(np.sqrt(cov[3, 3]) * scatter / z[0] * C)

    r, err = np.array(shifts), np.array(errors)
    ok = np.ones(len(r), bool)
    for _ in range(5):
        mean = np.average(r[ok], weights=err[ok] ** -2)
        chi2 = (((r - mean) / err)[ok] ** 2).mean()
        ok = abs((r - mean) / err) < 4 * max(1, np.sqrt(chi2))
    return -mean, np.sqrt(max(1, chi2) / np.sum(err[ok] ** -2)), chi2, ok.sum()


if __name__ == "__main__":
    data = sorted((read(p) for p in glob.glob("data/spectra/*.fits")), key=lambda d: d[0]["bjd"])
    table = pd.DataFrame([info for info, _ in data])
    spectra = [spline for _, spline in data]
    start = table.ccf_ms.to_numpy()

    # Sign check: assume a velocity 50 m/s too low, and the correction should rise by 50.
    low = start.copy()
    low[0] -= 50
    print("Sign check, should be near 50:",
          round(measure(0, spectra, low)[0] - measure(0, spectra, start)[0], 1))

    velocity = start.copy()
    n = len(spectra)
    for step in range(3):
        with ProcessPoolExecutor() as pool:
            out = np.array(list(pool.map(measure, range(n), [spectra] * n, [velocity] * n)))
        velocity = velocity + out[:, 0]
        velocity += (start - velocity).mean()
        print(f"Pass {step + 1}: largest change {abs(out[:, 0]).max():.1f} m/s")

    table.insert(0, "year", year(table.bjd))
    table.insert(2, "template_ms", velocity)
    table.insert(3, "template_err_ms", out[:, 1])
    table.round({"year": 5, "bjd": 6, "template_ms": 3, "template_err_ms": 3, "ccf_ms": 3,
                 "ccf_err_ms": 3}).to_csv("results/velocities_2016_2025.csv", index=False)
    print(table[["year", "template_ms", "template_err_ms", "ccf_ms", "ccf_err_ms"]].round(3)
          .to_string(index=False))
