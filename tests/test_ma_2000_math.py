"""Independent analytic fixtures, not outputs from another estimator."""
import dataclasses
import unittest
from unittest.mock import patch
import numpy as np

from spherical_flow.domain.ma_2000 import (
    MaObservations, MaOptions, MaStatus, MaFailure, MotionCandidate, EssentialFit,
)
from spherical_flow.estimators import ma_2000 as ma


def scene(n=50, seed=10, omega=(.2, -.1, .3), velocity=(.8, .2, -.1)):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, 3))
    if n:
        a /= np.linalg.norm(a, axis=1)[:, None]
    w, v = np.array(omega, float), np.array(velocity, float)
    rho = rng.uniform(.5, 12., n)
    u = np.cross(w, a) + (v-a*(a @ v)[:, None])/rho[:, None]
    return MaObservations(a, u, np.arange(n, dtype=np.int64), 'analytic-continuous-v1'), w, v


def symmetric(w, v):
    # Independent vector identity for 1/2(hat(w)hat(v)+hat(v)hat(w)).
    return (np.outer(w, v)+np.outer(v, w))/2 - (w @ v)*np.eye(3)


class MaMathTests(unittest.TestCase):
    def setUp(self):
        self.options = MaOptions()

    def test_design_rows_match_original_residual(self):
        obs, _, _ = scene()
        rng = np.random.default_rng(7)
        w, v = rng.normal(size=(2, 3))
        S = symmetric(w, v)
        e = np.r_[v, S[0, 0], S[0, 1], S[0, 2], S[1, 1], S[1, 2], S[2, 2]]
        residual = np.array([u @ np.cross(v, a) + a @ np.cross(w, np.cross(v, a))
                             for a, u in zip(obs.bearings, obs.optical_flow)])
        np.testing.assert_allclose(ma.build_design_matrix(obs) @ e, residual, atol=1e-14)

    def test_noiseless_general_motion(self):
        for n in (8, 9, 50, 200):
            for seed in range(12):
                with self.subTest(n=n, seed=seed):
                    obs, w, v = scene(n, seed)
                    result = ma.estimate(obs)
                    self.assertEqual(result.status, MaStatus.OK, result.diagnostics.message)
                    np.testing.assert_allclose(result.omega_ma, w, atol=1e-8)
                    np.testing.assert_allclose(result.direction_ma, v/np.linalg.norm(v), atol=1e-8)
                    self.assertEqual(result.diagnostics.n_used, n)
                    self.assertEqual(result.diagnostics.fit.implicit_zero, n == 8)
                    self.assertEqual(result.diagnostics.fit.singular_values.shape, (9,))

    def test_complete_right_nullspace_and_linear_memory(self):
        original = np.linalg.svd
        for n in (8, 9, 10000):
            obs, _, _ = scene(n)
            with patch.object(ma.np.linalg, 'svd', wraps=original) as spy:
                result = ma.estimate(obs)
            self.assertEqual(result.status, MaStatus.OK)
            self.assertEqual(spy.call_args.kwargs['full_matrices'], n == 8)
            self.assertEqual(result.diagnostics.fit.e_unit.shape, (9,))

    def test_full_rank_noisy_matrix_is_allowed(self):
        obs, _, _ = scene(100)
        rng = np.random.default_rng(1)
        noise = rng.normal(scale=.001, size=obs.optical_flow.shape)
        noise -= obs.bearings*np.sum(obs.bearings*noise, axis=1)[:, None]
        result = ma.estimate(dataclasses.replace(obs, optical_flow=obs.optical_flow+noise))
        self.assertEqual(result.diagnostics.fit.rank, 9)
        self.assertEqual(result.status, MaStatus.OK)
        np.testing.assert_allclose(result.direction_ma,
                                   result.diagnostics.sign_decision.sign*result.v0_ma)
        self.assertGreater(np.linalg.norm(result.v0_ma-result.v_star_ma), 1e-7)

    def test_normalization_scales_all_nine_coefficients(self):
        obs, w, v = scene()
        v /= np.linalg.norm(v)
        S = symmetric(w, v)
        e = np.r_[v, S[0, 0], S[0, 1], S[0, 2], S[1, 1], S[1, 2], S[2, 2]]
        for factor in (1., 2., .1, -1., -19.):
            fit = EssentialFit(factor*e, np.zeros(9), False, 8, 0., 1., 0.)
            normal = ma.normalize_essential(fit, self.options)
            np.testing.assert_allclose(normal.e_scaled, np.sign(factor)*e, atol=1e-14)
            proj = ma.project_special_symmetric(normal.s_raw, self.options)
            candidates = ma.recover_candidates(proj, self.options)
            selected = candidates[ma.select_candidate(candidates, normal.v0, self.options)]
            np.testing.assert_allclose(selected.omega_ma, w, atol=1e-12)
            decision = ma.select_translation_sign(obs, selected.omega_ma, normal.v0, self.options)
            np.testing.assert_allclose(decision.sign*normal.v0, v, atol=1e-12)

    def test_random_special_projection_and_candidate_reconstruction(self):
        rng = np.random.default_rng(101)
        for _ in range(100):
            w, v = rng.normal(size=(2, 3)); v /= np.linalg.norm(v)
            S = symmetric(w, v)
            proj = ma.project_special_symmetric(S, self.options)
            np.testing.assert_allclose(proj.s_projected, S, atol=2e-14)
            self.assertAlmostEqual(np.linalg.det(proj.basis), 1.)
            candidates = ma.recover_candidates(proj, self.options)
            self.assertEqual(len(candidates), 4)
            for candidate in candidates:
                np.testing.assert_allclose(symmetric(candidate.omega_ma, candidate.v_ma), S, atol=3e-14)
                self.assertAlmostEqual(np.linalg.norm(candidate.omega_ma), np.linalg.norm(w))
                self.assertAlmostEqual(np.linalg.norm(candidate.v_ma), 1.)

    def test_basis_signs_preserve_candidate_set(self):
        obs, w, v = scene()
        v /= np.linalg.norm(v)
        proj = ma.project_special_symmetric(symmetric(w, v), self.options)
        expected = ma.recover_candidates(proj, self.options)
        for flips in ((1, -1, -1), (-1, 1, -1), (-1, -1, 1)):
            changed = dataclasses.replace(proj, basis=proj.basis*np.array(flips))
            actual = ma.recover_candidates(changed, self.options)
            for candidate in expected:
                self.assertLess(min(np.linalg.norm(candidate.v_ma-c.v_ma)+
                                    np.linalg.norm(candidate.omega_ma-c.omega_ma) for c in actual), 1e-12)

    def test_remark1_records_original_spectrum_and_error(self):
        for S in (np.diag([1., 2., 3.]), -np.diag([1., 2., 3.])):
            proj = ma.project_special_symmetric(S, self.options)
            self.assertTrue(proj.remark1_applied)
            self.assertFalse(np.array_equal(proj.eigenvalues_before, proj.eigenvalues_work))
            self.assertAlmostEqual(proj.projection_error, np.linalg.norm(S-proj.s_projected))
            d = proj.eigenvalues_after
            self.assertAlmostEqual(d[1], d[0]+d[2])
            ma.recover_candidates(proj, self.options)

    def test_pure_translation_zero_rotation_boundary(self):
        obs, w, v = scene(60, omega=(0., 0., 0.))
        result = ma.estimate(obs)
        self.assertEqual(result.status, MaStatus.OK)
        self.assertTrue(result.diagnostics.zero_rotation_boundary)
        self.assertIsNone(result.v_star_ma)
        np.testing.assert_array_equal(result.omega_ma, np.zeros(3))
        np.testing.assert_allclose(result.direction_ma, v/np.linalg.norm(v), atol=1e-12)

    def test_parallel_antiparallel_and_repeated_eigenvalues(self):
        for factor in (1., -1.):
            for seed in range(5):
                obs, w, v = scene(seed=seed, omega=(0., 0., factor*.3), velocity=(0., 0., 2.))
                result = ma.estimate(obs)
                self.assertEqual(result.status, MaStatus.OK, result.diagnostics.message)
                np.testing.assert_allclose(result.omega_ma, w, atol=3e-7)
                np.testing.assert_allclose(result.direction_ma, v/np.linalg.norm(v), atol=1e-10)
                self.assertEqual(sum(len(c.source_ids) for c in result.diagnostics.candidates), 4)

    def test_pure_rotation_and_stationary_are_not_fake_successes(self):
        for w in ((0., 0., 0.), (.3, -.2, .5)):
            obs, _, _ = scene(100, omega=w, velocity=(0., 0., 0.))
            result = ma.estimate(obs)
            self.assertEqual(result.status, MaStatus.RANK_DEFICIENT)
            self.assertIsNone(result.direction_ma)
            self.assertFalse(result.omega_valid)
            self.assertLess(result.diagnostics.fit.rank, 8)

    def test_common_so3_coordinates(self):
        obs, w, v = scene(200)
        Q, _ = np.linalg.qr(np.random.default_rng(42).normal(size=(3, 3)))
        Q[:, 2] *= np.linalg.det(Q)
        transformed = dataclasses.replace(obs, bearings=obs.bearings @ Q.T,
                                         optical_flow=obs.optical_flow @ Q.T)
        result = ma.estimate(transformed)
        self.assertEqual(result.status, MaStatus.OK)
        np.testing.assert_allclose(result.omega_ma, Q @ w, atol=1e-12)
        np.testing.assert_allclose(result.direction_ma, Q @ v/np.linalg.norm(v), atol=1e-12)

    def test_noiseless_rate_units(self):
        obs, w, v = scene(200)
        for scale in (.01, 10., 100.):
            result = ma.estimate(dataclasses.replace(obs, optical_flow=scale*obs.optical_flow))
            self.assertEqual(result.status, MaStatus.OK)
            np.testing.assert_allclose(result.omega_ma, scale*w, rtol=1e-9, atol=1e-10)
            np.testing.assert_allclose(result.direction_ma, v/np.linalg.norm(v), atol=1e-10)

    def test_sign_positive_negative_and_no_information(self):
        obs, w, v = scene()
        v /= np.linalg.norm(v)
        for sign in (1, -1):
            decision = ma.select_translation_sign(obs, w, sign*v, self.options)
            self.assertEqual(decision.sign, sign)
        rotation = dataclasses.replace(obs, optical_flow=np.cross(w, obs.bearings))
        decision = ma.select_translation_sign(rotation, w, v, self.options)
        self.assertIsNone(decision.sign)
        self.assertEqual(decision.uninformative, len(obs.bearings))

    def test_sign_tie_and_partial_result(self):
        obs, w, v = scene(50)
        eta = obs.optical_flow-np.cross(w, obs.bearings)
        eta[:25] *= -1
        mixed = dataclasses.replace(obs, optical_flow=np.cross(w, obs.bearings)+eta)
        result = ma.estimate(mixed)
        self.assertEqual(result.status, MaStatus.AMBIGUOUS_SIGN)
        self.assertTrue(result.omega_valid and result.axis_valid)
        self.assertFalse(result.direction_valid)
        self.assertIsNone(result.direction_ma)
        np.testing.assert_allclose(result.omega_ma, w, atol=1e-12)

    def test_projectable_count(self):
        a = np.tile([1., 0., 0.], (8, 1))
        obs = MaObservations(a, np.zeros_like(a), np.arange(8), 'analytic-continuous-v1')
        decision = ma.select_translation_sign(obs, np.zeros(3), np.array([1., 0., 0.]), self.options)
        self.assertEqual(decision.projectable, 0)
        self.assertIsNone(decision.sign)

    def test_candidate_tie_is_not_resolved_by_list_order(self):
        candidates = tuple(MotionCandidate(str(i), (str(i),), np.zeros(3), np.array(v), 0.)
                           for i, v in enumerate(([1., 0., 0.], [0., 1., 0.])))
        with self.assertRaises(MaFailure) as error:
            ma.select_candidate(candidates, np.array([1., 1., 0.])/np.sqrt(2), self.options)
        self.assertEqual(error.exception.status, MaStatus.AMBIGUOUS_CANDIDATE)

    def test_rank_and_gap_failures_keep_evidence(self):
        for A, expected in ((np.eye(9), MaStatus.ILL_CONDITIONED),
                            (np.zeros((8, 9)), MaStatus.RANK_DEFICIENT)):
            with self.assertRaises(MaFailure) as error:
                ma.estimate_essential(A, self.options)
            self.assertEqual(error.exception.status, expected)
            self.assertIsNotNone(error.exception.snapshot)

    def test_normalization_failure(self):
        fit = EssentialFit(np.r_[np.zeros(3), np.ones(6)], np.zeros(9), False, 8, 0., 1., 0.)
        with self.assertRaises(MaFailure) as error:
            ma.normalize_essential(fit, self.options)
        self.assertEqual(error.exception.status, MaStatus.NORMALIZATION_FAILED)

    def test_acos_rejects_material_violation(self):
        proj = ma.project_special_symmetric(np.diag([1., 0., -1.]), self.options)
        invalid = dataclasses.replace(proj, eigenvalues_after=np.array([1., 3., -1.]))
        with self.assertRaises(MaFailure):
            ma.recover_candidates(invalid, self.options)


if __name__ == '__main__':
    unittest.main()
