import os
import shutil
import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from rvlrs import LinearInterp
from rvlrs.simulation import Simulation


class TestLinearInterp(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.n = 1000
        cls.m = 100
        cls.p = 20
        cls.omega = 0.1
        cls.min_R = 5
        cls.max_R = 5
        cls.beta_mean = -0.1
        cls.beta_sd = 0.01
        cls.lambd_sd = 0.1
        cls.output_prefix = Path('data/test/test_simulation')
        cls.simulation = Simulation(
            cls.n, cls.m, cls.p, cls.omega, min_R=cls.min_R, max_R=cls.max_R,
            beta_mean=cls.beta_mean, beta_sd=cls.beta_sd, lambd_sd=cls.lambd_sd, seed=42
        )

        cls.simulation.simulate(cls.output_prefix, verbose=False)

        cls.eval_n = 20
        cls.eval_lb = -5
        cls.eval_ub = 5
        cls.beta_grid = np.linspace(cls.eval_lb, cls.eval_ub, cls.eval_n)
        cls.profiles, _ = cls.simulation.profiles(cls.beta_grid, 0, max_iter=1000, alpha=0.5, verbose=False)

        # A smooth curve on the same grid, for the properties that hold exactly and do not
        # need a simulated profile log-likelihood
        cls.curvature = np.array([0.5, 0.2, 1.5]).reshape(-1, 1)
        cls.mode = np.array([0.3, -1.0, 0.0]).reshape(-1, 1)
        cls.quadratic = -cls.curvature * (cls.beta_grid.reshape(1, -1) - cls.mode)**2

    def test_init(self):

        interp = LinearInterp(self.beta_grid, self.profiles)

        self.assertTrue(np.allclose(interp.eval_grid, self.beta_grid), msg='Evaluation grid not set correctly')
        self.assertTrue(np.allclose(interp.log_lik, self.profiles), msg='Log-likelihood evaluations not set correctly')
        self.assertEqual(interp.m, self.m, msg='Number of markers not set correctly')

    def test_init_coerces_to_jax_arrays(self):

        # `numpy` input has to be converted, because evaluating inside `jax.jit` indexes the
        # evaluations with a traced gene mask
        interp = LinearInterp(self.beta_grid, self.profiles)

        self.assertIsInstance(interp.eval_grid, jax.Array, msg='Evaluation grid not converted to a `jax` array')
        self.assertIsInstance(interp.log_lik, jax.Array, msg='Log-likelihood evaluations not converted to a `jax` array')

        self.assertEqual(interp.log_lik.dtype, jnp.float64, msg='Conversion should preserve double precision')

    def test_fit(self):

        interp = LinearInterp(self.beta_grid, self.profiles)
        interp.fit()

        # Only the two tail slopes are estimated, and each is the slope of an end segment
        m_left = (self.profiles[:, 1] - self.profiles[:, 0]) / (self.beta_grid[1] - self.beta_grid[0])
        m_right = (self.profiles[:, -1] - self.profiles[:, -2]) / (self.beta_grid[-1] - self.beta_grid[-2])

        self.assertEqual(interp.m_left.shape, (self.m,), msg='Left tail slopes have the wrong dimensions')
        self.assertEqual(interp.m_right.shape, (self.m,), msg='Right tail slopes have the wrong dimensions')

        self.assertTrue(np.allclose(interp.m_left, m_left), msg='Left tail slopes are not the slopes of the first segments')
        self.assertTrue(np.allclose(interp.m_right, m_right), msg='Right tail slopes are not the slopes of the last segments')

    def test_log_likelihood(self):

        interp = LinearInterp(self.beta_grid, self.profiles)
        interp.fit()

        ell_hat = interp.log_likelihood(self.beta_grid)

        self.assertEqual(ell_hat.shape, (self.m, self.eval_n), msg='Approximated log-likelihood has the wrong dimensions')
        self.assertTrue(np.allclose(ell_hat, self.profiles), msg='Approximation does not pass through the evaluated points')

        grid = np.linspace(-10, 10, 1001)

        self.assertEqual(interp.log_likelihood(grid).shape, (self.m, 1001), msg='Approximated log-likelihood has the wrong dimensions')

    def test_log_likelihood_is_piecewise_linear(self):

        interp = LinearInterp(self.beta_grid, self.quadratic)
        interp.fit()

        # Halfway between two evaluations, linear interpolation returns the average of them
        midpoints = (self.beta_grid[:-1] + self.beta_grid[1:]) / 2
        expected = (self.quadratic[:, :-1] + self.quadratic[:, 1:]) / 2

        self.assertTrue(np.allclose(interp.log_likelihood(midpoints), expected), msg='Approximation is not linear between the evaluated points')

    def test_log_likelihood_reproduces_a_line(self):

        # Interpolating a line linearly returns the line, inside and outside the grid
        slope, intercept = 2.0, 1.0
        line = (slope * self.beta_grid + intercept).reshape(1, -1) * np.ones((2, 1))

        interp = LinearInterp(self.beta_grid, line)
        interp.fit()

        grid = np.linspace(-30, 30, 101)
        expected = (slope * grid + intercept).reshape(1, -1) * np.ones((2, 1))

        self.assertTrue(np.allclose(interp.log_likelihood(grid), expected), msg='A linear log-likelihood is not reproduced exactly')

    def test_log_likelihood_extrapolates_with_the_tail_slopes(self):

        interp = LinearInterp(self.beta_grid, self.quadratic)
        interp.fit()

        # Beyond the last evaluation the approximation continues with the slope of the end
        # segment, anchored at the boundary evaluation
        left_grid = np.array([-30.0, -12.5, self.eval_lb - 1E-3])
        right_grid = np.array([self.eval_ub + 1E-3, 12.5, 30.0])

        left = self.quadratic[:, [0]] + interp.m_left.reshape(-1, 1) * (left_grid - self.eval_lb).reshape(1, -1)
        right = self.quadratic[:, [-1]] + interp.m_right.reshape(-1, 1) * (right_grid - self.eval_ub).reshape(1, -1)

        self.assertTrue(np.allclose(interp.log_likelihood(left_grid), left), msg='Left tail is not extrapolated with the left slope')
        self.assertTrue(np.allclose(interp.log_likelihood(right_grid), right), msg='Right tail is not extrapolated with the right slope')

    def test_log_likelihood_on_a_non_uniform_grid(self):

        # The recommended grid is dense near zero and coarse in the tails, where the
        # log-likelihood is nearly linear anyway
        beta_grid = np.concatenate((
            np.linspace(-50, -6, 12),
            np.linspace(-5, 5, 101),
            np.linspace(6, 50, 12)
        ))
        log_lik = -0.5 * (beta_grid.reshape(1, -1) - self.mode)**2

        interp = LinearInterp(beta_grid, log_lik)
        interp.fit()

        self.assertTrue(np.allclose(interp.log_likelihood(beta_grid), log_lik), msg='Approximation does not pass through the evaluated points of an unequally spaced grid')

    def test_log_likelihood_gene_mask(self):

        interp = LinearInterp(self.beta_grid, self.profiles)
        interp.fit()

        full = np.asarray(interp.log_likelihood(self.beta_grid))

        # An index mask selects rows in the order it gives them, which is what lets a prior
        # hand in a shuffled minibatch
        indices = jnp.array([7, 2, 55])
        masked = interp.log_likelihood(self.beta_grid, gene_mask=indices)

        self.assertEqual(masked.shape, (len(indices), self.eval_n), msg='Masked log-likelihood has the wrong dimensions')
        self.assertTrue(np.allclose(masked, full[[7, 2, 55]]), msg='Index mask does not select the requested markers')

        # A boolean mask selects the markers it flags
        boolean = np.zeros(self.m, dtype=bool)
        boolean[[2, 7, 55]] = True
        masked = interp.log_likelihood(self.beta_grid, gene_mask=boolean)

        self.assertEqual(masked.shape, (3, self.eval_n), msg='Masked log-likelihood has the wrong dimensions')
        self.assertTrue(np.allclose(masked, full[[2, 7, 55]]), msg='Boolean mask does not select the requested markers')

    def test_log_likelihood_without_a_gene_mask_selects_every_marker(self):

        interp = LinearInterp(self.beta_grid, self.profiles)
        interp.fit()

        every = interp.log_likelihood(self.beta_grid, gene_mask=jnp.arange(self.m))

        self.assertTrue(np.allclose(interp.log_likelihood(self.beta_grid), every), msg='Omitting the gene mask should select every marker')

    def test_log_likelihood_single_marker(self):

        interp = LinearInterp(self.beta_grid, self.profiles[:1])
        interp.fit()

        self.assertEqual(interp.m, 1, msg='Number of markers not set correctly for a single marker')
        self.assertEqual(interp.log_likelihood(self.beta_grid).shape, (1, self.eval_n), msg='Approximated log-likelihood has the wrong dimensions for a single marker')

    def test_log_likelihood_under_jit(self):

        # This is the only approximation that evaluates under `jax`, and prior fitting calls
        # it from inside `jax.jit`. `numpy` input is converted on construction, so it works
        # here too, rather than failing on the traced gene mask
        interp = LinearInterp(self.beta_grid, self.profiles)
        interp.fit()

        grid = jnp.linspace(-10, 10, 101)
        jitted = jax.jit(interp.log_likelihood)

        self.assertTrue(np.allclose(jitted(grid), interp.log_likelihood(grid)), msg='Evaluating inside jit changed the result')

    def test_log_likelihood_is_differentiable(self):

        interp = LinearInterp(self.beta_grid, self.quadratic)
        interp.fit()

        def log_likelihood(beta):

            return interp.log_likelihood(jnp.array([beta]))[0, 0]

        gradient = jax.grad(log_likelihood)

        # Inside the grid the derivative is the slope of the containing segment
        segment = (self.quadratic[0, 1] - self.quadratic[0, 0]) / (self.beta_grid[1] - self.beta_grid[0])
        midpoint = (self.beta_grid[0] + self.beta_grid[1]) / 2

        self.assertAlmostEqual(float(gradient(midpoint)), segment, places=6, msg='Derivative inside the grid is not the slope of the segment')

        # Outside it the derivative is the tail slope the approximation extrapolates with
        self.assertAlmostEqual(float(gradient(-30.0)), float(interp.m_left[0]), places=6, msg='Derivative in the left tail is not the left slope')
        self.assertAlmostEqual(float(gradient(30.0)), float(interp.m_right[0]), places=6, msg='Derivative in the right tail is not the right slope')

    def test_log_likelihood_tail_slopes(self):

        interp = LinearInterp(self.beta_grid, self.profiles)
        interp.fit()

        grid = np.linspace(-10, 10, 1001)
        log_likelihood = np.asarray(interp.log_likelihood(grid))

        left = grid < self.eval_lb
        right = grid > self.eval_ub

        left_slope = np.diff(log_likelihood[:, left], axis=1) / np.diff(grid[left]).reshape(1, -1)
        right_slope = np.diff(log_likelihood[:, right], axis=1) / np.diff(grid[right]).reshape(1, -1)

        # The log-likelihood approaches a linear boundary from below on either side, so the
        # left tail cannot fall away and the right tail cannot climb
        self.assertTrue(np.all(left_slope > -1E-1), msg='Left tails have negative slopes')
        self.assertTrue(np.all(right_slope < 1E-1), msg='Right tails have positive slopes')

    @classmethod
    def tearDownClass(cls):

        # Remove simulated genotypes and phenotypes from disk
        if os.path.isdir(cls.output_prefix.parent):
            shutil.rmtree(cls.output_prefix.parent)


if __name__ == '__main__':

    unittest.main()
