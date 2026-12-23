"""Batched version of Eqs. (50), (61)--(66) on finite perspective simulations."""
import numpy as np
from experiments.model import solve
from spherical_flow.domain.ma_2000 import MaOptions


def norm(x):
    return np.linalg.norm(x, axis=-1)


def dot(a, b):
    return np.sum(a*b, axis=-1)


def matrix(q, u):
    x, y = q[..., 0], q[..., 1]
    a, b = u[..., 0], u[..., 1]
    return np.stack((-b, a, x*b-y*a, x*x, 2*x*y, 2*x, y*y, 2*y, np.ones_like(x)), -1)


def paired(q, u):
    """Signed pair, status, angular velocity. No truth, depth or noise input.

    Synthetic perspective inputs only. q_z=1 and u_z=0, at least nine points.
    Near ties and numerical boundaries use the original scalar implementation.
    """
    if q.shape != u.shape or q.ndim != 3 or q.shape[1] < 9 or q.shape[2] != 3:
        raise ValueError("Expected matched B x N x 3 arrays, N>=9")
    opts = MaOptions()
    _, d, vh = np.linalg.svd(matrix(q, u), full_matrices=False)
    e = vh[:, -1]
    length = norm(e[:, :3])
    e = e / np.maximum(length[:, None], opts.normalization_min)
    v = e[:, :3]
    S = e[:, [[3,4,5],[4,6,7],[5,7,8]]]
    L, basis = np.linalg.eigh(S)
    lo, mid, hi = np.minimum(L[:, 0], 0), L[:, 1], np.maximum(L[:, 2], 0)
    top, bottom = (2*hi+mid-lo)/3, (2*lo+mid-hi)/3
    scale = top - bottom
    # The extreme eigenvectors are the sum/difference bisectors in (65).
    # All four signs are allowed. Maximize the two dot products separately.
    def component(index, weight):
        axis = basis[:, :, index]
        size = np.sqrt(np.maximum(weight, 0) / np.maximum(scale, opts.omega_zero_atol))
        return axis * np.copysign(size, dot(axis, v))[:, None]
    p, m = component(2, -bottom), component(0, top)
    star = p + m
    w = (p-m)*scale[:, None]
    qnorm = norm(q)[..., None]
    a = q/qnorm
    b = (u - a*dot(a,u)[..., None])/qnorm
    eta = b - np.cross(w[:, None], a)
    proj = v[:, None] - a*dot(a, v[:, None])[..., None]
    mag = dot(proj, proj)
    use = mag > opts.sign_projection_min**2
    z = np.divide(dot(proj, eta), mag, where=use, out=np.zeros_like(mag))
    eps = opts.sign_rate_atol + opts.sign_rate_rtol*np.sqrt(dot(eta, eta).mean(1))
    pos, neg = (z > eps[:, None]).sum(1), (z < -eps[:, None]).sum(1)
    sign = np.sign(pos-neg)
    pairs = np.stack((v, star), axis=1)*sign[:, None, None]
    status = np.full(len(v), "ok", dtype="<U32")
    tiny = (d[:, -2] <= opts.rank_rtol*d[:, 0]) | (length <= opts.normalization_min)
    close = (d[:, -2]-d[:, -1]) <= opts.gap_rtol*d[:, -2]
    tied = np.minimum(dot(p,v), dot(m,v)) <= opts.candidate_gap_min
    check = (tiny | close | tied | (scale < 1e-9) | (sign == 0) |
             (pos+neg < opts.sign_min_votes) | (np.minimum(norm(p), norm(m)) < 1e-6))
    for j in np.flatnonzero(check):
        r = solve(q[j], u[j], "perspective")
        status[j] = r.status
        if r.status == "ok":
            pairs[j] = (r.v0, r.star)
            w[j] = r.omega
        else:
            pairs[j] = np.nan
            w[j] = np.nan
    return pairs, status, w
