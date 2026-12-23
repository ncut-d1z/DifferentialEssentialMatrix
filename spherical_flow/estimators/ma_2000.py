"""Independent reproduction of Ma et al., IJCV 36(1), 71--89 (2000).

The four algebraic stages follow equations (48)--(67) and Note 4. Input is
single-endpoint, forward-time, UNCOMPENSATED spherical optical flow in s^-1.
Vectors returned here use the paper's point-motion convention: camera angular
velocity and translation direction have the opposite signs. No ground truth,
known rotation, robust fitting, nonlinear refinement or fallback is used.
"""
from __future__ import annotations

from dataclasses import fields, replace
from numbers import Real
import math
import numpy as np

from spherical_flow.domain.ma_2000 import (
    F64, OBSERVATION_SCHEMA, MaStatus, MaOptions, MaFailure, MaObservations,
    EssentialFit, NormalizedEssential, SpecialProjection, MotionCandidate,
    SignDecision, MaDiagnostics, MaResult,
)


def _readonly(value, dtype=np.float64):
    out = np.array(value, dtype=dtype, order='C', copy=True)
    out.setflags(write=False)
    return out


def _real_array(value, stage='input'):
    try:
        arr = np.asarray(value)
    except (TypeError, ValueError) as error:
        raise MaFailure(MaStatus.INVALID_INPUT, stage, 'Invalid numeric array') from error
    if arr.dtype.kind not in 'iuf' or not np.isfinite(arr).all():
        raise MaFailure(MaStatus.INVALID_INPUT, stage, 'Expected finite real numeric array')
    return np.asarray(arr, dtype=np.float64)


def _finite(value):
    if not np.isfinite(value).all():
        raise FloatingPointError('Nonfinite numerical intermediate')
    return value


def _rms(vectors):
    return float(_finite(np.sqrt(np.mean(np.sum(vectors * vectors, axis=1)))))


def _hat(vector: F64) -> F64:
    x, y, z = vector
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def _vee(skew_matrix: F64) -> F64:
    return np.array([skew_matrix[2, 1], skew_matrix[0, 2], skew_matrix[1, 0]])


def _rotation_y(angle_rad: float) -> F64:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])


def _rotation_z(angle_rad: float) -> F64:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def validate_options(options: MaOptions) -> MaOptions:
    if not isinstance(options, MaOptions):
        raise MaFailure(MaStatus.INVALID_INPUT, 'input', 'Expected MaOptions')
    positive = {'rank_rtol', 'gap_rtol', 'normalization_min', 'sign_projection_min'}
    for field in fields(options):
        name, value = field.name, getattr(options, field.name)
        if name == 'sign_min_votes':
            valid = type(value) is int and value > 0
        else:
            valid = isinstance(value, Real) and not isinstance(value, (bool, np.bool_))
            valid = valid and math.isfinite(value) and value >= 0
            if name in positive:
                valid = valid and value > 0
            if name.endswith('_rtol') or name in positive or name == 'candidate_gap_min':
                valid = valid and value < 1
            if name == 'sign_min_margin':
                valid = valid and value <= 1
        if not valid:
            raise MaFailure(MaStatus.INVALID_INPUT, 'input', 'Invalid option: ' + name)
    return options


def validate_observations(observations: MaObservations, options: MaOptions) -> MaObservations:
    if not isinstance(observations, MaObservations):
        raise MaFailure(MaStatus.INVALID_INPUT, 'input', 'Expected MaObservations')
    expected = dict(endpoint='k', coordinate_frame='camera_k', projection='sphere',
                    flow_kind='continuous', flow_units='s^-1', schema_version=OBSERVATION_SCHEMA)
    if any(not isinstance(getattr(observations, key), str) or getattr(observations, key) != value
           for key, value in expected.items()):
        raise MaFailure(MaStatus.UNSUPPORTED_INPUT, 'input', 'Requires camera_k continuous spherical rates in s^-1')
    if not isinstance(observations.source_protocol, str) or not observations.source_protocol:
        raise MaFailure(MaStatus.INVALID_INPUT, 'input', 'Missing source protocol')
    a = _real_array(observations.bearings)
    u = _real_array(observations.optical_flow)
    if a.ndim != 2 or a.shape[1] != 3 or u.shape != a.shape:
        raise MaFailure(MaStatus.INVALID_INPUT, 'input', 'Expected matching (N,3) arrays')
    n = len(a)
    if n < 8:
        raise MaFailure(MaStatus.INSUFFICIENT_POINTS, 'input', 'At least eight observations are required')
    try:
        ids = np.asarray(observations.point_ids)
    except (TypeError, ValueError) as error:
        raise MaFailure(MaStatus.INVALID_INPUT, 'input', 'Invalid point IDs') from error
    if (ids.shape != (n,) or ids.dtype.kind not in 'iu' or np.any(ids < 0)
            or np.any(ids > np.iinfo(np.int64).max) or len(np.unique(ids)) != n):
        raise MaFailure(MaStatus.INVALID_INPUT, 'input', 'Expected unique nonnegative int64 point IDs')
    norms = _finite(np.linalg.norm(a, axis=1))
    if np.any(np.abs(norms - 1.) > options.bearing_atol):
        raise MaFailure(MaStatus.INVALID_INPUT, 'input', 'Nonunit bearing')
    rates = _finite(np.linalg.norm(u, axis=1))
    if np.any(np.abs(np.sum(a * u, axis=1)) > options.tangent_atol + options.tangent_rtol * rates):
        raise MaFailure(MaStatus.INVALID_INPUT, 'input', 'Nontangent optical flow')
    # Preserve values (including zero flow); do not normalize, project or filter.
    return replace(observations, bearings=_readonly(a), optical_flow=_readonly(u),
                   point_ids=_readonly(ids, np.int64))


def build_design_matrix(observations: MaObservations) -> F64:
    """Equation (50), coefficient order (v1,v2,v3,s1,s2,s3,s4,s5,s6)."""
    a, u = observations.bearings, observations.optical_flow
    x, y, z = a.T
    return np.column_stack((np.cross(a, u), x*x, 2*x*y, 2*x*z, y*y, 2*y*z, z*z))


def estimate_essential(A: F64, options: MaOptions) -> EssentialFit:
    A = _real_array(A, 'svd')
    if A.ndim != 2 or A.shape[1] != 9 or len(A) < 8:
        raise MaFailure(MaStatus.INVALID_INPUT, 'svd', 'Expected N-by-9 matrix with N >= 8')
    # For 8x9 only, reduced Vh omits the null vector. For N>=9 avoid NxN U.
    _, values, vh = np.linalg.svd(A, full_matrices=(len(A) == 8))
    _finite(values); _finite(vh)
    e = vh[-1].copy()
    if e[np.argmax(np.abs(e))] < 0:
        e *= -1
    d = np.append(values, 0.) if len(A) == 8 else values
    tolerance = max(options.rank_rtol, max(len(A), 9)*np.finfo(float).eps)*d[0]
    gap = float((d[7]-d[8])/max(d[7], tolerance)) if max(d[7], tolerance) > 0 else 0.
    fit = EssentialFit(_readonly(e), _readonly(d), len(A) == 8,
                       int(np.count_nonzero(d > tolerance)), float(tolerance), gap,
                       float(_finite(np.linalg.norm(A @ e))))
    if d[0] <= 0 or d[7] <= tolerance:
        raise MaFailure(MaStatus.RANK_DEFICIENT, 'svd', 'Non-identifiable essential vector', snapshot=fit)
    if gap < options.gap_rtol:
        raise MaFailure(MaStatus.ILL_CONDITIONED, 'svd', 'Insufficient smallest singular-value separation', snapshot=fit)
    return fit


def normalize_essential(fit: EssentialFit, options: MaOptions) -> NormalizedEssential:
    e = _real_array(fit.e_unit, 'normalization')
    if e.shape != (9,):
        raise MaFailure(MaStatus.NORMALIZATION_FAILED, 'normalization', 'Expected nine essential coefficients')
    c = float(np.linalg.norm(e[:3]))
    if not math.isfinite(c) or c <= options.normalization_min:
        raise MaFailure(MaStatus.NORMALIZATION_FAILED, 'normalization', 'Translation block is too small')
    e = _finite(e / c)  # Note 4: rescale ALL nine coefficients, not just v.
    s1, s2, s3, s4, s5, s6 = e[3:]
    S = [[s1, s2, s3], [s2, s4, s5], [s3, s5, s6]]
    return NormalizedEssential(c, _readonly(e), _readonly(e[:3]), _readonly(S))


def project_special_symmetric(S: F64, options: MaOptions) -> SpecialProjection:
    S = _real_array(S, 'projection')
    if S.shape != (3, 3):
        raise MaFailure(MaStatus.PROJECTION_FAILED, 'projection', 'Expected 3x3 symmetric block')
    tol = options.omega_zero_atol + options.spectral_rtol*np.linalg.norm(S)
    if np.linalg.norm(S-S.T) > tol:
        raise MaFailure(MaStatus.PROJECTION_FAILED, 'projection', 'Nonsymmetric input block')
    values, basis = np.linalg.eigh(S)
    values, basis = values[::-1].copy(), basis[:, ::-1].copy()
    if np.linalg.det(basis) < 0:
        basis[:, -1] *= -1
    work = values.copy()
    work[0], work[2] = max(work[0], 0.), min(work[2], 0.)  # Remark 1.
    a, b, c = work
    sigma = _finite(np.array([(2*a+b-c)/3, (a+2*b+c)/3, (2*c+b-a)/3]))
    projected = _finite((basis * sigma) @ basis.T)
    out = SpecialProjection(_readonly(basis), _readonly(values), _readonly(work),
                            _readonly(sigma), _readonly(projected), bool(np.any(values != work)),
                            float(_finite(np.linalg.norm(projected-S))))
    tol = options.omega_zero_atol + options.spectral_rtol*max(np.linalg.norm(S), np.linalg.norm(projected))
    if (sigma[0] < -tol or sigma[2] > tol or np.any(np.diff(sigma) > tol)
            or abs(sigma[1]-sigma[0]-sigma[2]) > tol):
        raise MaFailure(MaStatus.PROJECTION_FAILED, 'projection', 'Invalid special symmetric spectrum', snapshot=out)
    return out


def recover_candidates(projection: SpecialProjection, options: MaOptions) -> tuple[MotionCandidate, ...]:
    """Equation (65); U is in O(3), and must NOT be repaired to SO(3)."""
    sigma = projection.eigenvalues_after
    lam = float(sigma[0]-sigma[2])
    if not math.isfinite(lam) or lam <= 0:
        raise MaFailure(MaStatus.DECOMPOSITION_FAILED, 'candidates', 'Positive rotation scale required')
    cosine = float(-sigma[1]/lam)
    if not math.isfinite(cosine) or abs(cosine) > 1 + options.acos_atol:
        raise MaFailure(MaStatus.DECOMPOSITION_FAILED, 'candidates', 'Invalid acos argument')
    theta = math.acos(float(np.clip(cosine, -1., 1.)))
    V = projection.basis @ _rotation_y(theta/2-math.pi/2).T
    U = -V @ _rotation_y(theta)
    D1, Dl = np.diag([1., 1., 0.]), np.diag([lam, lam, 0.])
    norm_s = float(np.linalg.norm(projection.s_projected))
    tolerance = options.omega_zero_atol + options.reconstruction_rtol*norm_s
    candidates = []
    for name, left, right in [('uv', U, V), ('vu', V, U)]:
        for sign, tag in [(1, '+'), (-1, '-')]:
            Z = _rotation_z(sign*math.pi/2)
            W, T = _finite(left @ Z @ Dl @ left.T), _finite(right @ Z @ D1 @ right.T)
            if (np.linalg.norm(W+W.T) > options.omega_zero_atol + options.reconstruction_rtol*lam
                    or np.linalg.norm(T+T.T) > options.reconstruction_rtol):
                raise MaFailure(MaStatus.DECOMPOSITION_FAILED, 'candidates', 'Non-skew candidate matrix')
            omega, v = _vee((W-W.T)/2), _vee((T-T.T)/2)
            recon = (_hat(omega) @ _hat(v) + _hat(v) @ _hat(omega))/2
            error = float(_finite(np.linalg.norm(recon-projection.s_projected)))
            if (abs(np.linalg.norm(v)-1) > options.reconstruction_rtol
                    or abs(np.linalg.norm(omega)-lam) > options.omega_zero_atol + options.reconstruction_rtol*lam
                    or error > tolerance):
                raise MaFailure(MaStatus.DECOMPOSITION_FAILED, 'candidates', 'Candidate reconstruction failed')
            ident = name+tag
            candidate = MotionCandidate(ident, (ident,), _readonly(omega), _readonly(v), error)
            for j, prior in enumerate(candidates):
                if (np.linalg.norm(v-prior.v_ma) <= options.candidate_rtol
                        and np.linalg.norm(omega-prior.omega_ma) <= options.omega_zero_atol + options.candidate_rtol*lam):
                    candidates[j] = replace(prior, source_ids=prior.source_ids+(ident,))
                    break
            else:
                candidates.append(candidate)
    return tuple(candidates)


def select_candidate(candidates: tuple[MotionCandidate, ...], v0: F64,
                     options: MaOptions) -> int:
    if not candidates:
        raise MaFailure(MaStatus.DECOMPOSITION_FAILED, 'selection', 'No velocity candidates')
    scores = _finite(np.array([c.v_ma @ v0 for c in candidates]))
    order = np.argsort(-scores, kind='stable')
    if len(order) > 1 and scores[order[0]]-scores[order[1]] <= options.candidate_gap_min:
        raise MaFailure(MaStatus.AMBIGUOUS_CANDIDATE, 'selection', 'Velocity candidates are indistinguishable')
    return int(order[0])


def select_translation_sign(observations: MaObservations, omega_ma: F64,
                            v0: F64, options: MaOptions) -> SignDecision:
    a = observations.bearings
    eta = _finite(observations.optical_flow-np.cross(omega_ma, a))
    projected = v0-a*(a @ v0)[:, None]
    norm2 = _finite(np.sum(projected*projected, axis=1))
    use = norm2 > options.sign_projection_min**2
    z = np.zeros(len(a))
    np.divide(np.sum(projected*eta, axis=1), norm2, out=z, where=use)
    _finite(z)
    tol = float(options.sign_rate_atol+options.sign_rate_rtol*_rms(eta))
    positive, negative = int(np.count_nonzero(use & (z > tol))), int(np.count_nonzero(use & (z < -tol)))
    votes = positive+negative
    margin = abs(positive-negative)/votes if votes else 0.
    sign = None
    if votes >= options.sign_min_votes and positive != negative and margin >= options.sign_min_margin:
        sign = 1 if positive > negative else -1
    return SignDecision(sign, positive, negative, len(a)-votes, int(np.count_nonzero(use)), float(margin), tol)


def estimate(observations: MaObservations, options: MaOptions | None = None) -> MaResult:
    """Production entry; expected failures retain completed stage diagnostics."""
    diag = MaDiagnostics()
    if isinstance(observations, MaObservations):
        shape = getattr(observations.bearings, 'shape', ())
        if len(shape) == 2:
            diag = replace(diag, n_input=int(shape[0]))
    try:
        opts = validate_options(MaOptions() if options is None else options)
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            obs = validate_observations(observations, opts)
            rate = _rms(obs.optical_flow)
            diag = replace(diag, n_input=len(obs.bearings), n_used=len(obs.bearings), flow_rate_rms=rate)
            A = build_design_matrix(obs)
            diag = replace(diag, stage='svd', svd_calls=1)
            fit = estimate_essential(A, opts)
            diag = replace(diag, fit=fit, stage='normalization')
            normalized = normalize_essential(fit, opts)
            diag = replace(diag, normalized=normalized, stage='projection', eigh_calls=1)
            projection = project_special_symmetric(normalized.s_raw, opts)
            t0 = opts.omega_zero_atol+opts.omega_zero_rtol*rate
            warnings = ('remark1_spectrum_clipped',) if projection.remark1_applied else ()
            diag = replace(diag, projection=projection, stage='candidates', zero_omega_threshold=t0, warnings=warnings)
            lam = projection.eigenvalues_after[0]-projection.eigenvalues_after[2]
            v_star = None
            if lam <= t0:
                if np.linalg.norm(normalized.s_raw) > t0:
                    raise MaFailure(MaStatus.DECOMPOSITION_FAILED, 'candidates', 'Near-zero projected scale contradicts raw block')
                omega = _readonly(np.zeros(3))
                diag = replace(diag, zero_rotation_boundary=True)
            else:
                candidates = recover_candidates(projection, opts)
                diag = replace(diag, candidates=candidates, stage='selection')
                selected = candidates[select_candidate(candidates, normalized.v0, opts)]
                omega, v_star = selected.omega_ma, selected.v_ma
                diag = replace(diag, selected_candidate_id=selected.candidate_id)
            diag = replace(diag, stage='sign')
            decision = select_translation_sign(obs, omega, normalized.v0, opts)
            diag = replace(diag, sign_decision=decision)
            if decision.sign is None:
                return MaResult(MaStatus.AMBIGUOUS_SIGN, omega, normalized.v0, v_star,
                                omega_valid=True, axis_valid=True, diagnostics=diag)
            return MaResult(MaStatus.OK, omega, normalized.v0, v_star,
                            _readonly(decision.sign*normalized.v0), True, True, True,
                            replace(diag, stage='complete'))
    except MaFailure as error:
        diag = replace(diag, stage=error.stage, message=error.message)
        if isinstance(error.snapshot, EssentialFit):
            diag = replace(diag, fit=error.snapshot)
        elif isinstance(error.snapshot, SpecialProjection):
            diag = replace(diag, projection=error.snapshot)
        return MaResult(error.status, diagnostics=diag)
    except (np.linalg.LinAlgError, FloatingPointError, OverflowError) as error:
        return MaResult(MaStatus.NUMERICAL_FAILURE, diagnostics=replace(diag, message=str(error)))
