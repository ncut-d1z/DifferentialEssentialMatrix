"""Value types for Ma, Kosecka & Sastry (IJCV 2000), equations 48--67.

No simulator, ground truth or laboratory imports. Frozen records returned by the
core own read-only arrays; constructors themselves do not validate array values.
Numerical tolerances are project policy, not thresholds supplied by the paper.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Literal

import numpy as np
from numpy.typing import NDArray

F64 = NDArray[np.float64]
I64 = NDArray[np.int64]
Stage = Literal['input', 'svd', 'normalization', 'projection', 'candidates',
                'selection', 'sign', 'complete']
METHOD_ID = 'comparison.ma-2000.native'
NUMERIC_POLICY = 'ma2000-numeric-v1'
OBSERVATION_SCHEMA = 'ma2000-observation-v1'
RESULT_SCHEMA = 'ma2000-result-v1'
SIGN_RULE = 'positive-inverse-range-vote-v1'
BACKEND = 'svd9-eigh3'


class MaStatus(str, Enum):
    OK = 'ok'
    INVALID_INPUT = 'invalid_input'
    UNSUPPORTED_INPUT = 'unsupported_input'
    INSUFFICIENT_POINTS = 'insufficient_points'
    RANK_DEFICIENT = 'rank_deficient'
    ILL_CONDITIONED = 'ill_conditioned'
    NORMALIZATION_FAILED = 'normalization_failed'
    PROJECTION_FAILED = 'projection_failed'
    DECOMPOSITION_FAILED = 'decomposition_failed'
    AMBIGUOUS_CANDIDATE = 'ambiguous_candidate'
    AMBIGUOUS_SIGN = 'ambiguous_sign'
    NUMERICAL_FAILURE = 'numerical_failure'


@dataclass(frozen=True, slots=True)
class MaOptions:
    bearing_atol: float = 1e-8
    tangent_atol: float = 1e-10       # s^-1
    tangent_rtol: float = 1e-8
    rank_rtol: float = 1e-10
    gap_rtol: float = 1e-8
    normalization_min: float = 1e-12
    spectral_rtol: float = 1e-10
    omega_zero_atol: float = 1e-12    # rad/s
    omega_zero_rtol: float = 1e-10
    reconstruction_rtol: float = 1e-8
    acos_atol: float = 1e-10
    candidate_rtol: float = 1e-6  # calibrated for ill-conditioned repeated spectra
    candidate_gap_min: float = 1e-8
    sign_projection_min: float = 1e-8 # norm, not squared norm
    sign_rate_atol: float = 1e-10     # s^-1
    sign_rate_rtol: float = 1e-8
    sign_min_votes: int = 3
    sign_min_margin: float = 0.0


class MaFailure(Exception):
    """Expected numerical rejection; snapshot retains a failed stage's evidence."""
    def __init__(self, status: MaStatus, stage: Stage, message: str,
                 *, snapshot: object | None = None) -> None:
        super().__init__(message)
        self.status, self.stage, self.message = status, stage, message
        self.snapshot = snapshot


@dataclass(frozen=True, slots=True)
class MaObservations:
    bearings: F64
    optical_flow: F64
    point_ids: I64
    source_protocol: str
    endpoint: Literal['k'] = 'k'
    coordinate_frame: Literal['camera_k'] = 'camera_k'
    projection: Literal['sphere'] = 'sphere'
    flow_kind: Literal['continuous'] = 'continuous'
    flow_units: Literal['s^-1'] = 's^-1'
    schema_version: str = OBSERVATION_SCHEMA


@dataclass(frozen=True, slots=True)
class EssentialFit:
    e_unit: F64
    singular_values: F64
    implicit_zero: bool
    rank: int
    rank_tolerance: float
    gap: float
    residual_norm: float


@dataclass(frozen=True, slots=True)
class NormalizedEssential:
    scale: float
    e_scaled: F64
    v0: F64
    s_raw: F64


@dataclass(frozen=True, slots=True)
class SpecialProjection:
    basis: F64
    eigenvalues_before: F64
    eigenvalues_work: F64
    eigenvalues_after: F64
    s_projected: F64
    remark1_applied: bool
    projection_error: float


@dataclass(frozen=True, slots=True)
class MotionCandidate:
    candidate_id: str
    source_ids: tuple[str, ...]
    omega_ma: F64
    v_ma: F64
    reconstruction_error: float


@dataclass(frozen=True, slots=True)
class SignDecision:
    sign: Literal[-1, 1] | None
    positive: int
    negative: int
    uninformative: int
    projectable: int
    margin: float
    rate_tolerance: float


@dataclass(frozen=True, slots=True)
class MaDiagnostics:
    stage: Stage = 'input'
    n_input: int = 0
    n_used: int = 0
    flow_rate_rms: float | None = None
    zero_omega_threshold: float | None = None
    fit: EssentialFit | None = None
    normalized: NormalizedEssential | None = None
    projection: SpecialProjection | None = None
    candidates: tuple[MotionCandidate, ...] = ()
    selected_candidate_id: str | None = None
    sign_decision: SignDecision | None = None
    zero_rotation_boundary: bool = False
    warnings: tuple[str, ...] = ()
    svd_calls: int = 0
    eigh_calls: int = 0
    message: str = ''


@dataclass(frozen=True, slots=True)
class MaResult:
    status: MaStatus
    omega_ma: F64 | None = None
    v0_ma: F64 | None = None
    v_star_ma: F64 | None = None
    direction_ma: F64 | None = None
    omega_valid: bool = False
    axis_valid: bool = False
    direction_valid: bool = False
    diagnostics: MaDiagnostics = MaDiagnostics()
    schema_version: str = RESULT_SCHEMA
