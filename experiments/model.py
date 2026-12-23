"""Generate perspective rates and fit the same observations in two coordinates."""
from dataclasses import dataclass

import numpy as np

from spherical_flow.domain.ma_2000 import MaFailure, MaObservations, MaOptions, MaStatus
from spherical_flow.estimators import ma_2000 as ma

SIDE = 512
FOV_DEG = 60.0
HALF = np.tan(np.deg2rad(FOV_DEG / 2))
FOCAL_PX = SIDE / (2 * HALF)
NEAR, FAR = 100.0, 400.0
CENTER = (NEAR + FAR) / 2
RATE = np.deg2rad(1.0)
N_POINTS = 50
AXES = dict(zip("XYZ", np.eye(3)))


@dataclass(frozen=True)
class Case:
    """The ratio sets |v| / (Z_ref |omega|), including for off-axis controls."""
    projection: str = "perspective"
    translation: str = "X"
    rotation: str = "X"
    ratio: float = 5.0
    z_ref: float = CENTER

    @property
    def velocity(self):
        return self.ratio * self.z_ref * RATE * AXES[self.translation]

    @property
    def omega(self):
        sign = -1 if self.rotation.startswith("-") else 1
        return sign * RATE * AXES[self.rotation.lstrip("-")]


def project(q, depth, velocity, omega):
    """q = (x,y,1). Differentiate P/P_z with P_dot = omega x P + v."""
    rates = np.cross(omega, q) + velocity / depth[:, None]
    return rates - q * rates[:, 2:3]


def sample(case, rng, sigma_px):
    xy = rng.uniform(-HALF, HALF, (N_POINTS, 2))
    q = np.column_stack((xy, np.ones(N_POINTS)))
    depth = rng.uniform(NEAR, FAR, N_POINTS)
    u = project(q, depth, case.velocity, case.omega)
    u[:, :2] += rng.standard_normal(xy.shape) * (sigma_px / FOCAL_PX)
    return q, u


def lift(q, u):
    """Differentiate the normalization q -> q / ||q|| at the noisy image rate."""
    norms = np.linalg.norm(q, axis=1, keepdims=True)
    a = q / norms
    flow = (u - a * np.sum(a * u, axis=1, keepdims=True)) / norms
    return MaObservations(a, flow, np.arange(len(a)), "pinhole-rate-v1")


def perspective_matrix(obs, q):
    # Both q x u and the six quadratic terms have degree two under the lift.
    # Undo the row scaling before SVD, otherwise the least-squares fit changes.
    return ma.build_design_matrix(obs) * np.sum(q*q, axis=1, keepdims=True)


@dataclass(frozen=True)
class Pair:
    status: str
    v0: np.ndarray | None = None
    star: np.ndarray | None = None
    omega: np.ndarray | None = None


def solve(q, u, projection):
    """Estimate both directions without using the true velocities or depths."""
    obs = lift(q, u)
    if projection == "sphere":
        result = ma.estimate(obs)
        if result.status != MaStatus.OK:
            return Pair(result.status.value)
        if result.v_star_ma is None:
            return Pair("no_star")
        return Pair("ok", result.direction_ma,
                    result.diagnostics.sign_decision.sign * result.v_star_ma, result.omega_ma)
    if projection != "perspective":
        raise ValueError(f"Unknown projection {projection}")
    opts = MaOptions()
    try:
        obs = ma.validate_observations(obs, opts)
        fit = ma.estimate_essential(perspective_matrix(obs, q), opts)
        normalized = ma.normalize_essential(fit, opts)
        v0 = normalized.v0
        projected = ma.project_special_symmetric(normalized.s_raw, opts)
        spectrum = projected.eigenvalues_after
        rms = np.sqrt(np.mean(np.sum(obs.optical_flow**2, axis=1)))
        if spectrum[0] - spectrum[2] <= opts.omega_zero_atol + opts.omega_zero_rtol*rms:
            return Pair("no_star")
        candidates = ma.recover_candidates(projected, opts)
        chosen = candidates[ma.select_candidate(candidates, v0, opts)]
        sign = ma.select_translation_sign(obs, chosen.omega_ma, v0, opts).sign
        if sign is None:
            return Pair(MaStatus.AMBIGUOUS_SIGN.value)
        return Pair("ok", sign*v0, sign*chosen.v_ma, chosen.omega_ma)
    except MaFailure as failure:
        return Pair(failure.status.value)
    except (np.linalg.LinAlgError, FloatingPointError, OverflowError):
        return Pair(MaStatus.NUMERICAL_FAILURE.value)
