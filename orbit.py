"""Orbit model, Gaia astrometry and HARPS velocities for HIP 7743, shared by the other scripts.

Conventions: times are decimal years, with 2017.5 = BJD 2457936. Velocities are in m/s, positions
in mas. For a fixed period P, eccentricity e and time of periastron T0, both the sky path
(Thiele-Innes constants A, B, F, G) and the velocity curve are linear in their other parameters, so
each fit is a grid in (P, e, T0) with a linear least-squares solution at every grid point.
"""
import numpy as np
import pandas as pd

PARALLAX = 28.43          # mas, Gaia DR4
STAR_MASS = 0.73          # solar masses, estimated from brightness
AU_PER_YEAR = 4.740470    # km/s
JUPITERS_PER_SUN = 1047.57
GAIA_VISIT_NOISE = 0.02   # mas, shared by all detector readings of one Gaia visit
FIBRE_CHANGE = 2457163    # BJD of the 2015 HARPS fibre change; velocities get a separate offset


def year(bjd):
    return 2017.5 + (bjd - 2457936) / 365.25


def curves(t, P, e, T0):
    """Orbit shape on the sky (X, Y) and its rates (dX, dY), which carry the velocity."""
    M = 2 * np.pi * (((t - T0) / P) % 1)
    E = M + e * np.sin(M)
    for _ in range(12):
        E -= (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    flat = np.sqrt(1 - e * e)
    rate = 2 * np.pi / P / (1 - e * np.cos(E))
    return np.cos(E) - e, flat * np.sin(E), -np.sin(E) * rate, flat * np.cos(E) * rate


def fit(design, y, err):
    """Weighted linear least squares. Returns chi-square and the coefficients."""
    A = design / err[:, None]
    z = np.linalg.lstsq(A, y / err, rcond=None)[0]
    return ((y / err - A @ z) ** 2).sum(), z


def draw(design, y, err, rng):
    """One random draw from the posterior of a weighted linear fit with flat priors."""
    A = design / err[:, None]
    cov = np.linalg.inv(A.T @ A)
    return rng.multivariate_normal(cov @ A.T @ (y / err), cov)


# --- Gaia -------------------------------------------------------------------------------------

def _array(text):
    values = {"true": 1.0, "false": 0.0, "nan": np.nan, "null": np.nan, "": np.nan}
    items = [item.strip().lower() for item in text.strip("()[]").split(",")]
    return np.array([values[i] if i in values else float(i) for i in items])


class Gaia:
    """Gaia's one-dimensional positions, one reading per detector, with the straight-line motion
    and parallax projected out. `chi2_no_planet` is the fit without an orbit."""

    def __init__(self, path="data/gaia_epoch_astrometry.csv"):
        rows = []
        for visit, r in enumerate(pd.read_csv(path).itertuples()):
            time, pos, err, used, angle = map(_array, (
                r.obs_time_tcb, r.centroid_pos_al, r.centroid_pos_error_al,
                r.used_by_agis_al, r.scan_pos_angle))
            for k in range(1, 10):  # the nine astrometric-field detectors
                if used[k] > 0 and np.isfinite(pos[k] * err[k]):
                    t = 2010 + (time[k] + r.obs_time_bary_corr) / 1e9 / 86400 / 365.25
                    rows.append((visit, t, pos[k], err[k], np.radians(angle[k]),
                                 r.parallax_factor_al))
        visit, t, pos, err, angle, plx_factor = np.array(rows).T
        sin, cos, d = np.sin(angle), np.cos(angle), t - 2017.5

        # Drop outliers against a flexible model that includes a rough 4.7-year wobble.
        wobble = [f(d * 2 * np.pi / 4.7) * h for f in (np.sin, np.cos) for h in (sin, cos)]
        D = np.stack([sin, cos, sin * d, cos * d, plx_factor] + wobble, 1)
        keep = np.ones(len(t), bool)
        for _ in range(6):
            z = np.linalg.lstsq(D[keep] / err[keep, None], pos[keep] / err[keep], rcond=None)[0]
            r = pos - D @ z
            keep = abs(r) < 4 * np.hypot(1.4826 * np.median(abs(r[keep])), err)
        visit, t, pos, err, sin, cos, plx_factor = (
            v[keep] for v in (visit, t, pos, err, sin, cos, plx_factor))

        self.t, self.sin, self.cos = t, sin, cos
        self.blocks = [np.where(visit == v)[0] for v in np.unique(visit)]
        self.whiteners = [
            np.linalg.inv(np.linalg.cholesky(np.diag(err[b] ** 2) + GAIA_VISIT_NOISE ** 2))
            for b in self.blocks]
        d = t - 2017.5
        self.base = np.linalg.qr(
            self.whiten(np.stack([sin, cos, sin * d, cos * d, plx_factor], 1)))[0]
        y = self.whiten(pos[:, None])[:, 0]
        self.y = y - self.base @ (self.base.T @ y)
        self.chi2_no_planet = self.y @ self.y

    def whiten(self, M):
        out = np.empty_like(M)
        for b, W in zip(self.blocks, self.whiteners):
            out[b] = W @ M[b]
        return out

    def design(self, P, e, T0):
        X, Y, _, _ = curves(self.t, P, e, T0)
        M = self.whiten(np.stack([X * self.cos, X * self.sin, Y * self.cos, Y * self.sin], 1))
        return M - self.base @ (self.base.T @ M)

    def chi2(self, P, e, T0):
        return fit(self.design(P, e, T0), self.y, np.ones(len(self.y)))[0]

    def draw(self, P, e, T0, rng):
        """Random Thiele-Innes constants A, B, F, G for this period, shape and clock."""
        return draw(self.design(P, e, T0), self.y, np.ones(len(self.y)), rng)


def gaia_visits(path="data/gaia_epoch_astrometry.csv"):
    """One position per Gaia visit: time, position, error, sine and cosine of the scan angle, and
    parallax factor. A simpler version of the data, used for the shuffle test."""
    rows = []
    for r in pd.read_csv(path).itertuples():
        time, pos, err, used, angle = map(_array, (
            r.obs_time_tcb, r.centroid_pos_al, r.centroid_pos_error_al,
            r.used_by_agis_al, r.scan_pos_angle))
        ok = (used > 0) & np.isfinite(pos) & np.isfinite(err)
        ok[0] = False  # the sky-mapper reading
        if ok.sum() < 3:
            continue
        middle = np.median(pos[ok])
        ok &= abs(pos - middle) < 5 * (1.4826 * np.median(abs(pos[ok] - middle)) + 0.03)
        w = err[ok] ** -2
        angle = np.radians(np.median(angle[ok]))
        rows.append((
            2010 + (np.median(time[ok]) + r.obs_time_bary_corr) / 1e9 / 86400 / 365.25,
            np.average(pos[ok], weights=w),
            max(w.sum() ** -0.5, pos[ok].std() / np.sqrt(ok.sum())),
            np.sin(angle), np.cos(angle), r.parallax_factor_al))
    return np.array(rows).T


# --- HARPS ------------------------------------------------------------------------------------

def rvbank(column="RV_mlc_nzp", noise=3.5):
    """The 15 usable HARPS-RVBank nights, 2004 to 2021: year, velocity, error, fibre set (0 or 1).

    `noise` (m/s) stands for the star's own jitter and is added to the errors in quadrature. The
    first spectrum (August 2004) is left out: HARPS's own reduction of it is off by 42 km/s.
    """
    d = pd.read_csv("data/rvbank_hip7743.csv").sort_values("BJD")
    t = year(d.BJD.to_numpy())
    ok = t > 2004.7
    return (t[ok], d[column].to_numpy()[ok], np.hypot(d["e_" + column].to_numpy()[ok], noise),
            (d.BJD.to_numpy()[ok] > FIBRE_CHANGE).astype(int))


def harps_2025(noise=4.0):
    """All 21 nights to 2025: RVBank before the fibre change, our own velocities after it."""
    t0, v0, _, fibre = rvbank()
    err0 = rvbank(noise=0)[2]
    old = fibre == 0
    new = pd.read_csv("results/velocities_2016_2025.csv")
    t = np.r_[t0[old], new.year]
    v = np.r_[v0[old], new.template_ms - new.template_ms.mean()]
    err = np.hypot(np.r_[err0[old], new.template_err_ms], noise)
    return t, v, err, np.r_[np.zeros(old.sum(), int), np.ones(len(new), int)]


def offsets(fibre):
    return np.stack([fibre == 0, fibre == 1], 1).astype(float)


def rv_design(t, fibre, P, e, T0):
    """Two fibre offsets and the two velocity-curve terms."""
    return np.column_stack([offsets(fibre), *curves(t, P, e, T0)[2:]])


# --- Results ----------------------------------------------------------------------------------

def weights(chi2):
    w = np.exp(-0.5 * (chi2 - chi2.min()))
    return w / w.sum()


def geometry(A, B, F, G):
    """Orbit size (mas) and tilt (degrees) from the Thiele-Innes constants."""
    u, v = (A * A + B * B + F * F + G * G) / 2, A * G - B * F
    a = np.sqrt(u + np.sqrt(max(u * u - v * v, 0)))
    return a, np.degrees(np.arccos(np.clip(v / a / a, -1, 1)))


def planet_mass(a, P):
    """Companion mass in Jupiters, for a star's orbit of size a (mas) and a dark companion."""
    f, m = (a / PARALLAX) ** 3 / P ** 2, 0.001
    for _ in range(50):
        m = (f * (STAR_MASS + m) ** 2) ** (1 / 3)
    return m * JUPITERS_PER_SUN


def sample_orbits(grid, chi2, gaia, rv, n, seed=1):
    """Draw full orbits, fitting Gaia and HARPS separately at each drawn (P, e, T0).

    Because the two are separate, the size and direction of the orbit can be compared between
    them. They match only if the companion gives off almost no light.
    """
    rng, out = np.random.default_rng(seed), []
    t, v, err, fibre = rv
    for j in rng.choice(len(grid), n, p=weights(chi2)):
        P, e, T0 = grid[j, :3]
        A, B, F, G = gaia.draw(P, e, T0, rng)
        h = draw(rv_design(t, fibre, P, e, T0), v, err, rng)[2:]
        K = np.hypot(*h) * 2 * np.pi / P / np.sqrt(1 - e * e)
        h = h * 1e-3 / AU_PER_YEAR * PARALLAX  # the velocity orbit in mas
        a, tilt = geometry(A, B, F, G)
        w = (np.arctan2(B - F, A + G) + np.arctan2(-B - F, A - G)) / 2
        g = a * np.sin(np.radians(tilt)) * np.array([np.sin(w), np.cos(w)])
        if g @ h < 0:  # Gaia cannot tell an orbit from its mirror image, turned by 180 degrees
            g = -g
        turn = np.degrees(np.arctan2(h[1], h[0]) - np.arctan2(g[1], g[0]))
        out.append(dict(
            period_yr=P, eccentricity=e, mass_mjup=planet_mass(a, P),
            tilt_deg=min(tilt, 180 - tilt), K_ms=K, orbit_mas=a,
            size_ratio=np.hypot(*h) / np.hypot(*g), direction_deg=(turn + 180) % 360 - 180))
    return pd.DataFrame(out)


def summary(samples):
    return samples.quantile([0.05, 0.5, 0.95]).T.set_axis(["p05", "p50", "p95"], axis=1)
