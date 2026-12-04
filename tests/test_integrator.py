import unittest

import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np

from rvlrs.integrator import SinhTrapezoidInfIntegrator


class TestSinhTrapezoidInfIntegrator(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.N = 201
        cls.T = 4.0
        cls.integrator = SinhTrapezoidInfIntegrator(cls.N, T=cls.T)

        cls.n_s = 10
        cls.scales = jnp.linspace(0.5, 1.5, cls.n_s)

    def log_normal_integrand(self, grid):

        return jsp.stats.norm.logpdf(grid.reshape(1, -1), loc=0, scale=self.scales.reshape(-1, 1))

    def test_init(self):

        self.assertEqual(self.integrator.N, self.N, msg='Requested number of integration points not retained')
        self.assertEqual(self.integrator.T, self.T, msg='Requested half-width not retained')

        # The grid holds exactly the requested number of points
        self.assertEqual(self.integrator.grid.shape[0], self.N, msg='Grid does not hold exactly N points')

        self.assertAlmostEqual(self.integrator.delta_x, 2 * self.T / (self.N - 1), places=10, msg='Spacing on the hyperbolic sine scale is incorrect')

        self.assertEqual(SinhTrapezoidInfIntegrator(51).T, 3, msg='Half-width should default to three')

    def test_init_rejects_a_nonpositive_half_width(self):

        for T in [0.0, -1.0]:
            with self.assertRaises(ValueError, msg='A nonpositive half-width should raise'):
                SinhTrapezoidInfIntegrator(self.N, T=T)

    def test_grid(self):

        grid = np.asarray(self.integrator.grid)

        # The grid is equidistant in t and pushed through the hyperbolic sine, so it is
        # sorted, symmetric about the origin, and reaches out to sinh(T) on either side
        self.assertTrue(np.all(np.diff(grid) > 0), msg='Grid should be sorted and free of duplicates')
        self.assertTrue(np.allclose(grid, -np.flip(grid)), msg='Grid should be symmetric about the origin')

        self.assertAlmostEqual(grid.max(), float(np.sinh(self.T)), places=10, msg='Grid does not reach as far as the transform allows')
        self.assertAlmostEqual(grid.min(), -float(np.sinh(self.T)), places=10, msg='Grid does not reach as far as the transform allows')

        # Undoing the transform recovers the equidistant grid it was built from
        self.assertTrue(np.allclose(np.diff(np.arcsinh(grid)), self.integrator.delta_x), msg='Grid is not equidistant on the hyperbolic sine scale')

    def test_grid_factor_is_the_log_jacobian(self):

        t = np.linspace(-self.T, self.T, self.N)

        # The factor is applied to values already on the log scale, so it holds the log
        # of the Jacobian cosh(t) rather than the Jacobian itself
        self.assertTrue(np.allclose(np.asarray(self.integrator.grid_factor), np.log(np.cosh(t))), msg='Grid factor is not the log Jacobian of the transform')

    def test_quadrature_weights_sum_to_the_domain_length(self):

        # Integrating a constant recovers the length of the domain the grid covers. The
        # transform puts the largest weights at the two endpoints, so this is also what
        # pins down the halving the trapezoid rule applies to them
        I = self.integrator.integrate(log_f_evals=jnp.zeros((1, self.N)))

        self.assertAlmostEqual(float(I[0]) / float(np.log(2 * np.sinh(self.T))), 1.0, places=4, msg='Quadrature weights do not integrate a constant')

    def test_integrate(self):

        I = self.integrator.integrate(self.log_normal_integrand)

        self.assertEqual(I.shape[0], self.n_s, msg='Output shape from integrator is incorrect')

        # A density integrates to one over the real line, so the log integral is zero.
        # The normal is smooth and decays quickly, so the trapezoid rule is exact here to
        # the precision of the summation
        for i in range(self.n_s):
            self.assertAlmostEqual(I[i], np.log(1.0), places=10, msg='Integral not close enough')

    def test_integrate_second_moment(self):

        def log_integrand(grid):

            grid = grid.reshape(1, -1)

            return 2 * jnp.log(jnp.abs(grid)) + jsp.stats.norm.logpdf(grid, loc=0, scale=self.scales.reshape(-1, 1))

        I = self.integrator.integrate(log_integrand)

        # The second moment of a centered normal is its variance
        for i in range(self.n_s):
            self.assertAlmostEqual(I[i], 2 * float(jnp.log(self.scales[i])), places=8, msg='Second moment not close enough')

    def test_integrate_converges_on_a_kinked_integrand(self):

        def log_integrand(grid):

            return -jnp.abs(grid.reshape(1, -1)) - jnp.log(2.0)

        # The Laplace density is kinked at its mode, which falls between grid points, so
        # the trapezoid rule converges slowly rather than to machine precision
        error = [abs(float(SinhTrapezoidInfIntegrator(N, T=self.T).integrate(log_integrand)[0])) for N in [51, 201, 801]]

        self.assertTrue(np.all(np.diff(error) < 0), msg='Refining the grid did not improve a kinked integral')
        self.assertLess(error[-1], 1E-4, msg='Kinked integral not close enough on the finest grid')

    def test_integrate_matches_pre_evaluated_grid(self):

        direct = self.integrator.integrate(self.log_normal_integrand)
        pre_evaluated = self.integrator.integrate(log_f_evals=self.integrator.evaluate_on_grid(self.log_normal_integrand))

        self.assertTrue(np.allclose(direct, pre_evaluated), msg='Pre-evaluating the integrand on the grid changed the integral')

    def test_integrate_does_not_consume_the_pre_evaluated_grid(self):

        evals = self.integrator.evaluate_on_grid(self.log_normal_integrand)

        first = self.integrator.integrate(log_f_evals=evals)
        second = self.integrator.integrate(log_f_evals=evals)

        self.assertTrue(np.allclose(first, second), msg='Pre-evaluated integrand was modified in place')

    def test_integrate_requires_an_integrand(self):

        with self.assertRaises(RuntimeError, msg='Integrating without an integrand should raise'):
            self.integrator.integrate()

    def test_integrate_signed(self):

        n_l = 10
        locs = jnp.linspace(-1, 1, n_l)

        def log_integrand(grid):

            grid = grid.reshape(1, -1)
            log_abs = jnp.log(jnp.abs(grid)) + jsp.stats.norm.logpdf(grid, loc=locs.reshape(-1, 1), scale=1)

            return log_abs, jnp.sign(grid) * jnp.ones((n_l, 1))

        abs_I, sign_I = self.integrator.integrate_signed(log_integrand)

        # The first moment of a normal density is its location, which is negative over
        # the first half of the batch and positive over the second
        recovered = np.asarray(sign_I) * np.exp(np.asarray(abs_I))

        self.assertTrue(np.allclose(recovered, np.asarray(locs)), msg='First moment not close enough')

    def test_integrate_signed_matches_unsigned_on_a_positive_integrand(self):

        # A constant is included alongside the normal densities, because it is the only
        # one of the two that puts any weight on the halved endpoints
        evals = jnp.vstack((self.integrator.evaluate_on_grid(self.log_normal_integrand), jnp.zeros((1, self.N))))
        signs = jnp.ones_like(evals)

        abs_I, sign_I = self.integrator.integrate_signed(log_f_evals=(evals, signs))

        self.assertTrue(np.allclose(abs_I, self.integrator.integrate(log_f_evals=evals)), msg='Signed integral disagrees with the unsigned one on a positive integrand')
        self.assertTrue(np.all(np.asarray(sign_I) > 0), msg='A positive integrand should integrate to a positive value')

    def test_integrate_signed_does_not_consume_the_pre_evaluated_grid(self):

        evals = self.integrator.evaluate_on_grid(self.log_normal_integrand)
        signs = jnp.ones_like(evals)

        first = self.integrator.integrate_signed(log_f_evals=(evals, signs))
        second = self.integrator.integrate_signed(log_f_evals=(evals, signs))

        self.assertTrue(np.allclose(first[0], second[0]), msg='Pre-evaluated integrand was modified in place')

    def test_integrate_signed_requires_an_integrand(self):

        with self.assertRaises(RuntimeError, msg='Integrating without an integrand should raise'):
            self.integrator.integrate_signed()

    def test_half_width_reaches_heavy_tails(self):

        def log_integrand(grid):

            return jsp.stats.cauchy.logpdf(grid.reshape(1, -1))

        # The Cauchy density has tails heavy enough that a short grid truncates real
        # mass, and raising T pushes the grid exponentially further out
        error = [abs(float(SinhTrapezoidInfIntegrator(2001, T=T).integrate(log_integrand)[0])) for T in [3, 6, 10]]

        self.assertTrue(np.all(np.diff(error) < 0), msg='Increasing the half-width did not improve a heavy-tailed integral')

    def test_integrate_is_differentiable(self):

        def log_partition(scale):

            def log_integrand(grid):

                return jsp.stats.norm.logpdf(grid, loc=0, scale=scale).reshape(1, -1)

            return self.integrator.integrate(log_integrand)[0]

        # A normal density is normalized at every scale, so the log integral is constant
        # in the scale and its derivative vanishes
        self.assertAlmostEqual(float(jax.grad(log_partition)(1.3)), 0.0, places=4, msg='Gradient through the integral is incorrect')

    def test_integrate_is_jittable(self):

        def log_partition(scale):

            def log_integrand(grid):

                return jsp.stats.norm.logpdf(grid, loc=0, scale=scale).reshape(1, -1)

            return self.integrator.integrate(log_integrand)[0]

        self.assertAlmostEqual(float(jax.jit(log_partition)(1.3)), float(log_partition(1.3)), places=10, msg='Integrating inside jit changed the result')

    def test_repr(self):

        text = repr(self.integrator)

        self.assertIn(f'N={self.N}', text, msg='Repr should report the number of integration points')
        self.assertIn('T=4', text, msg='Repr should report the half-width')


if __name__ == '__main__':

    unittest.main()
