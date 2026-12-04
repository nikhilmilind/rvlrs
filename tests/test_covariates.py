import unittest
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import scipy as sp

import rvlrs.covariates as cov


def pooled_over_genes(log_T):

    # The pooling the maximization step performs, written out in linear space
    return np.log(np.exp(np.asarray(log_T)).sum(axis=0)) - np.log(np.asarray(log_T).shape[0])


class CovariatesTestCase(unittest.TestCase):

    r'''Shared fixture of one synthetic gene whose covariate values are known.'''

    @classmethod
    def setUpClass(cls):

        cls.generator = np.random.default_rng(42)

        cls.R = 12
        cls.R_max = 16

        # Draw the covariate values, then read the summary statistics off them, so that
        # the truth is known to satisfy the constraints exactly
        cls.eta_true = cls.generator.normal(-2.0, 1.0, cls.R)
        pi = sp.special.expit(cls.eta_true)

        cls.A = float(pi.sum() + 3.0)
        cls.S = 3.0
        cls.V = float((pi * (1 - pi)).sum())

        cls.mask = jnp.where(jnp.arange(cls.R_max) < cls.R, 1.0, 0.0)
        cls.phi = cov.GeneSumStats(
            jnp.array(cls.A), jnp.array(float(cls.R)),
            jnp.array(cls.S), jnp.array(cls.V), cls.mask
        )

        # The padded coordinates are unconstrained, so the truth extends by anything
        cls.eta_padded = jnp.array(np.concatenate((cls.eta_true, np.zeros(cls.R_max - cls.R))))

        cls.sigma_grid = jnp.array([0.5, 1.0, 2.0])
        cls.theta = cov.Parameters(jnp.array(-2.0), jnp.array([0.3, 0.5, 0.2]))

        # Short chains, so that the suite stays quick
        cls.options = cov.EBOptions(hmc_options=cov.HMCOptions(num_warmup=50, num_samples=25))

    @classmethod
    def feasible_start(cls, seed=0):

        eta, _, _ = cov._get_feasible_start(jax.random.PRNGKey(seed), cls.phi, cls.R_max, cls.options)

        return eta


class TestOptions(CovariatesTestCase):

    def test_defaults(self):

        options = cov.EBOptions()

        self.assertIsInstance(options.unimodal_upsilon_init_options, cov.UnimodalUpsilonInitOptions)
        self.assertIsInstance(options.check_convergence_options, cov.CheckConvergenceOptions)
        self.assertIsInstance(options.em_update_options, cov.EMUpdateOptions)
        self.assertIsInstance(options.hmc_options, cov.HMCOptions)

        # The nested option objects have to be built per instance, not shared
        self.assertIsInstance(options.hmc_options.hmc_integrator_options, cov.HMCIntegratorOptions)
        self.assertIsNot(cov.EBOptions().hmc_options, options.hmc_options, msg='Nested options should not be shared between instances')

    def test_is_a_pytree(self):

        options = cov.EBOptions()

        leaves, treedef = jax.tree_util.tree_flatten(options)

        self.assertGreater(len(leaves), 0, msg='Options should expose their numerical fields as leaves')
        self.assertEqual(jax.tree_util.tree_unflatten(treedef, leaves), options, msg='Options do not survive a flatten and unflatten')

    def test_static_fields_are_not_leaves(self):

        # The window sizes set array shapes, so they have to be static rather than traced
        leaves, _ = jax.tree_util.tree_flatten(cov.CheckConvergenceOptions())
        options = cov.CheckConvergenceOptions()

        self.assertNotIn(options.window, leaves, msg='The convergence window should be static')
        self.assertNotIn(options.min_consecutive, leaves, msg='The consecutive iteration count should be static')

    def test_can_be_passed_through_jit(self):

        step_size_scale = jax.jit(lambda options: jnp.array(options.em_update_options.step_size_scale))

        self.assertAlmostEqual(float(step_size_scale(cov.EBOptions())), cov.EMUpdateOptions().step_size_scale, places=10, msg='Options cannot be traced')


class TestConstraints(CovariatesTestCase):

    def test_constraints_vanish_at_the_truth(self):

        g = cov._constraints(self.eta_padded, self.phi)

        self.assertEqual(g.shape, (2,), msg='There should be one violation per constraint')
        self.assertTrue(np.allclose(g, 0.0, atol=1E-12), msg='The covariate values the statistics were built from should satisfy the constraints')

    def test_constraints_recover_the_score_and_information(self):

        g = np.asarray(cov._constraints(self.eta_padded, self.phi))
        pi = sp.special.expit(self.eta_true)

        self.assertAlmostEqual(g[0] + (self.A - self.S), pi.sum(), places=10, msg='The first constraint is not the score')
        self.assertAlmostEqual(g[1] + self.V, (pi * (1 - pi)).sum(), places=10, msg='The second constraint is not the Fisher information')

    def test_constraints_ignore_the_padding(self):

        # Only the first R coordinates are carriers, so the rest must not contribute
        eta = self.eta_padded.at[self.R:].set(50.0)

        self.assertTrue(np.allclose(cov._constraints(eta, self.phi), cov._constraints(self.eta_padded, self.phi)), msg='Padded coordinates should not enter the constraints')

    def test_vector_jacobian_product(self):

        jacobian = jax.jacobian(partial(cov._constraints, phi=self.phi))(self.eta_padded)
        v = jnp.array([0.7, -1.3])

        self.assertTrue(np.allclose(cov._constraints_vjp(self.eta_padded, v, self.phi), jacobian.T @ v), msg='The vector-Jacobian product is incorrect')

    def test_jacobian_vector_product(self):

        jacobian = jax.jacobian(partial(cov._constraints, phi=self.phi))(self.eta_padded)
        v = jnp.array(self.generator.normal(size=self.R_max))

        self.assertTrue(np.allclose(cov._constraints_jvp(self.eta_padded, v, self.phi), jacobian @ v), msg='The Jacobian-vector product is incorrect')

    def test_jacobian_gram_matrix(self):

        eta_left = self.eta_padded
        eta_right = self.eta_padded + 0.1

        jacobian_left = jax.jacobian(partial(cov._constraints, phi=self.phi))(eta_left)
        jacobian_right = jax.jacobian(partial(cov._constraints, phi=self.phi))(eta_right)

        gram = cov._constraints_jac_gram(eta_left, eta_right, self.phi)

        self.assertEqual(gram.shape, (2, 2), msg='The Gram matrix has the wrong dimensions')
        self.assertTrue(np.allclose(gram, jacobian_left @ jacobian_right.T), msg='The Gram matrix is incorrect')


class TestPotential(CovariatesTestCase):

    def test_potential(self):

        U = cov._potential(self.eta_padded, self.theta, self.sigma_grid, self.phi)

        components = np.asarray(self.theta.upsilon) * sp.stats.norm.pdf(
            np.asarray(self.eta_padded)[:, None],
            float(self.theta.mu), np.asarray(self.sigma_grid)
        )
        neg_log_prior = -np.sum(np.log(components.sum(axis=1)))

        # The rows of the constraint Jacobian, written out by hand
        pi = sp.special.expit(np.asarray(self.eta_padded))
        slope = pi * (1 - pi) * np.asarray(self.mask)
        jacobian = np.stack([slope, slope * (1 - 2 * pi)])
        _, log_det_gram = np.linalg.slogdet(jacobian @ jacobian.T)

        expected = neg_log_prior + 0.5 * log_det_gram

        self.assertEqual(U.shape, (), msg='The potential energy should be a scalar')
        self.assertAlmostEqual(float(U), expected, places=8, msg='The potential energy is not the negative log prior plus half the log determinant of the Gram matrix')

    def test_potential_gradient(self):

        gradient = cov._potential_grad(self.eta_padded, self.theta, self.sigma_grid, self.phi)

        h = 1E-6
        expected = np.empty(self.R_max)
        for i in range(self.R_max):
            step = jnp.zeros(self.R_max).at[i].set(h)
            forward = cov._potential(self.eta_padded + step, self.theta, self.sigma_grid, self.phi)
            backward = cov._potential(self.eta_padded - step, self.theta, self.sigma_grid, self.phi)
            expected[i] = (float(forward) - float(backward)) / (2 * h)

        self.assertEqual(gradient.shape, (self.R_max,), msg='The gradient has the wrong dimensions')
        self.assertTrue(np.allclose(gradient, expected, atol=1E-6), msg='The gradient of the potential energy is incorrect')

    def test_hamiltonian(self):

        p = jnp.array(self.generator.normal(size=self.R_max))

        H = cov._hamiltonian(self.eta_padded, p, self.theta, self.sigma_grid, self.phi)
        U = cov._potential(self.eta_padded, self.theta, self.sigma_grid, self.phi)

        self.assertAlmostEqual(float(H), float(U) + 0.5 * float(jnp.sum(p**2)), places=10, msg='The Hamiltonian is not the potential plus the kinetic energy')


class TestFeasibleStart(CovariatesTestCase):

    def test_get_feasible_start(self):

        eta, n_iter, error = cov._get_feasible_start(jax.random.PRNGKey(0), self.phi, self.R_max, self.options)

        self.assertEqual(eta.shape, (self.R_max,), msg='The starting point has the wrong dimensions')
        self.assertTrue(np.all(np.isfinite(np.asarray(eta))), msg='The starting point is not finite')

        # The search runs on the squared norm of the constraints, so the tolerance there
        # is the square of the accuracy of any single constraint
        options = self.options.hmc_options.hmc_feasible_start_options
        loss = float(jnp.sum(cov._constraints(eta, self.phi)**2))

        self.assertLess(loss, options.tol, msg='The starting point does not satisfy the constraints')
        self.assertAlmostEqual(float(error), loss, places=20, msg='The reported residual is not the residual at the starting point')
        self.assertLessEqual(int(n_iter), options.max_steps, msg='The search exceeded its step budget')

    def test_get_feasible_start_converges_quadratically(self):

        # Gauss-Newton on the two constraints, rather than steepest descent on their
        # squared norm, so this is a handful of steps rather than thousands
        _, n_iter, error = cov._get_feasible_start(jax.random.PRNGKey(0), self.phi, self.R_max, self.options)

        self.assertLess(int(n_iter), 25, msg='The projection took far more steps than Gauss-Newton should need')
        self.assertLess(float(error), 1E-16, msg='The projection did not reach the constraint surface')

    def test_get_feasible_start_near_the_information_bound(self):

        # The largest Fisher information a carrier count allows is reached when every
        # covariate value is equal, and just inside it the two constraint gradients are
        # nearly parallel. This is where steepest descent stalls
        mean_pi = float((self.phi.A - self.phi.S) / self.phi.R)
        bound = float(self.phi.R) * mean_pi * (1 - mean_pi)

        phi = self.phi._replace(V=jnp.asarray(0.995 * bound))

        _, n_iter, error = cov._get_feasible_start(jax.random.PRNGKey(0), phi, self.R_max, self.options)

        self.assertLess(float(error), self.options.hmc_options.hmc_feasible_start_options.tol, msg='A gene near the information bound did not reach the constraint surface')
        self.assertLess(int(n_iter), 50, msg='A gene near the information bound took too many steps')

    def test_get_feasible_start_near_the_lower_information_bound(self):

        # The smallest Fisher information a score allows is reached when all but one
        # carrier probability sits at zero or one. Just inside it, an uncapped first step
        # saturates most carriers and the projection stalls, which happened on about
        # half of all keys for these statistics
        R = 13
        mask = jnp.where(jnp.arange(self.R_max) < R, 1.0, 0.0)
        phi = cov.GeneSumStats(
            jnp.array(7.0), jnp.array(float(R)),
            jnp.array(-0.431386), jnp.array(0.368949), mask
        )

        keys = jax.random.split(jax.random.PRNGKey(0), 100)
        eta, _, error = jax.vmap(
            cov._get_feasible_start, in_axes=(0, None, None, None)
        )(keys, phi, self.R_max, self.options)

        options = self.options.hmc_options.hmc_feasible_start_options

        self.assertTrue(np.all(np.asarray(error) < options.tol), msg='A gene near the lower information bound did not reach the constraint surface from every key')
        self.assertLess(float(jnp.abs(eta[:, :R]).max()), 20.0, msg='The starting points saturated the carrier probabilities')

    def test_get_feasible_start_reports_an_unreachable_target(self):

        # Above the bound there is no feasible point at all, so the search has to report
        # a residual rather than a starting point that looks usable
        mean_pi = float((self.phi.A - self.phi.S) / self.phi.R)
        bound = float(self.phi.R) * mean_pi * (1 - mean_pi)

        phi = self.phi._replace(V=jnp.asarray(2.0 * bound))

        _, _, error = cov._get_feasible_start(jax.random.PRNGKey(0), phi, self.R_max, self.options)

        self.assertGreater(float(error), self.options.hmc_options.hmc_feasible_start_options.tol, msg='An unreachable target was reported as feasible')

    def test_get_feasible_start_is_reproducible(self):

        first = self.feasible_start(seed=5)
        second = self.feasible_start(seed=5)

        self.assertTrue(np.allclose(first, second), msg='The starting point is not reproducible from a key')

    def test_get_feasible_start_differs_between_keys(self):

        # The starting point is jittered, so different keys explore different points of
        # the constraint surface
        self.assertFalse(np.allclose(self.feasible_start(seed=1), self.feasible_start(seed=2)), msg='Different keys should give different starting points')


class TestIntegrator(CovariatesTestCase):

    @classmethod
    def setUpClass(cls):

        super().setUpClass()

        cls.eta_0 = cls.feasible_start()
        cls.p_0 = cov._sample_tangent_momentum(jax.random.PRNGKey(2), cls.eta_0, cls.phi, cls.R_max)
        cls.state_0 = cov.IntegratorState(
            cls.eta_0, cls.p_0,
            cov._potential(cls.eta_0, cls.theta, cls.sigma_grid, cls.phi),
            cov._potential_grad(cls.eta_0, cls.theta, cls.sigma_grid, cls.phi),
            True
        )

    def test_sample_tangent_momentum(self):

        self.assertEqual(self.p_0.shape, (self.R_max,), msg='The momentum has the wrong dimensions')

        # A momentum in the tangent space is annihilated by the constraint Jacobian, which
        # is what keeps the trajectory on the surface
        self.assertTrue(np.allclose(cov._constraints_jvp(self.eta_0, self.p_0, self.phi), 0.0, atol=1E-10), msg='The momentum does not lie in the tangent space')

    def test_integrator_stays_on_the_constraint_surface(self):

        state = cov._integrator(self.state_0, 0.01, self.phi, self.theta, self.sigma_grid, self.options)

        options = self.options.hmc_options.hmc_integrator_options

        self.assertTrue(bool(state.newton_success), msg='The Newton solve did not converge')
        self.assertLess(float(jnp.max(jnp.abs(cov._constraints(state.eta, self.phi)))), options.tol, msg='One leapfrog step left the constraint surface')

    def test_integrator_trajectory_stays_on_the_constraint_surface(self):

        state = cov._integrator_trajectory(self.state_0, 0.01, self.phi, self.theta, self.sigma_grid, 20, self.options)

        options = self.options.hmc_options.hmc_integrator_options

        self.assertTrue(bool(state.newton_success), msg='The Newton solve did not converge')
        self.assertLess(float(jnp.max(jnp.abs(cov._constraints(state.eta, self.phi)))), options.tol, msg='The trajectory left the constraint surface')
        self.assertFalse(np.allclose(state.eta, self.eta_0), msg='The trajectory did not move')

    def test_integrator_conserves_energy(self):

        H_0 = cov._hamiltonian(self.state_0.eta, self.state_0.p, self.theta, self.sigma_grid, self.phi)

        errors = []
        for dt in [0.04, 0.02, 0.01]:
            state = cov._integrator_trajectory(self.state_0, dt, self.phi, self.theta, self.sigma_grid, 20, self.options)
            H = cov._hamiltonian(state.eta, state.p, self.theta, self.sigma_grid, self.phi)
            errors.append(abs(float(H) - float(H_0)))

        # The integrator is symplectic, so the energy error is bounded rather than
        # accumulating, and it shrinks as the step size does
        self.assertTrue(np.all(np.diff(errors) < 0), msg='The energy error does not shrink with the step size')
        self.assertLess(errors[-1], 1E-3, msg='The energy is not conserved along a trajectory')

    def test_integrator_is_reversible(self):

        forward = cov._integrator_trajectory(self.state_0, 0.01, self.phi, self.theta, self.sigma_grid, 10, self.options)

        reversed_state = cov.IntegratorState(forward.eta, -forward.p, forward.U, forward.U_grad, True)
        backward = cov._integrator_trajectory(reversed_state, 0.01, self.phi, self.theta, self.sigma_grid, 10, self.options)

        # Running the trajectory backwards returns to the start, up to the tolerance the
        # Newton solves are held to
        self.assertTrue(np.allclose(backward.eta, self.eta_0, atol=1E-3), msg='The integrator is not reversible')

    def test_integrator_rejects_an_impossible_step(self):

        # A step size this large cannot be corrected back onto the surface, and the failure
        # has to be reported rather than silently accepted
        state = cov._integrator(self.state_0, 1E6, self.phi, self.theta, self.sigma_grid, self.options)

        self.assertFalse(bool(state.newton_success), msg='A failed Newton solve should be reported')
        self.assertTrue(np.allclose(state.eta, self.eta_0), msg='A failed step should leave the position unchanged')
        self.assertEqual(float(state.U), np.inf, msg='A failed step should have infinite potential energy')

    def test_init_step_size(self):

        step_size = cov._init_step_size(jax.random.PRNGKey(4), self.eta_0, self.phi, self.R_max, self.theta, self.sigma_grid, self.options)

        self.assertTrue(np.isfinite(float(step_size)), msg='The initial step size is not finite')
        self.assertGreater(float(step_size), 0.0, msg='The initial step size should be positive')


class TestHMC(CovariatesTestCase):

    def test_hmc_step(self):

        eta_0 = self.feasible_start()

        eta, accept, accept_prob = cov._hmc_step(
            jax.random.PRNGKey(6), eta_0, self.phi, self.R_max,
            self.theta, self.sigma_grid, 0.01, 10, self.options
        )

        self.assertEqual(eta.shape, (self.R_max,), msg='The new position has the wrong dimensions')
        self.assertIn(bool(accept), [True, False], msg='Acceptance should be a boolean')
        self.assertGreaterEqual(float(accept_prob), 0.0, msg='The acceptance probability is not a probability')
        self.assertLessEqual(float(accept_prob), 1.0, msg='The acceptance probability is not a probability')

        options = self.options.hmc_options.hmc_integrator_options

        self.assertLess(float(jnp.max(jnp.abs(cov._constraints(eta, self.phi)))), options.tol, msg='The new position is off the constraint surface')

    def test_hmc_step_rejects_an_impossible_proposal(self):

        eta_0 = self.feasible_start()

        eta, accept, accept_prob = cov._hmc_step(
            jax.random.PRNGKey(6), eta_0, self.phi, self.R_max,
            self.theta, self.sigma_grid, 1E6, 10, self.options
        )

        self.assertFalse(bool(accept), msg='A proposal whose Newton solve failed should be rejected')
        self.assertAlmostEqual(float(accept_prob), 0.0, places=12, msg='A failed proposal should have zero acceptance probability')
        self.assertTrue(np.allclose(eta, eta_0), msg='A rejected proposal should leave the position unchanged')

    def test_get_eta_samples(self):

        trace = cov._get_eta_samples(
            jax.random.PRNGKey(1), self.phi, self.R_max,
            self.theta, self.sigma_grid, self.options
        )

        eta_samples, accept_prob, step_size, start_error = trace

        num_samples = self.options.hmc_options.num_samples

        # A named tuple, so it is a pytree and unpacks positionally as well
        self.assertIsInstance(trace, cov.SamplerTrace, msg='The sampler did not return a trace')
        self.assertEqual(len(jax.tree.leaves(trace)), 4, msg='The trace does not hold four arrays')

        # The run began on the constraint surface, which is the precondition for every
        # number that follows it
        self.assertEqual(start_error.shape, (), msg='The starting residual should be a scalar')
        self.assertLess(float(start_error), self.options.hmc_options.hmc_feasible_start_options.tol, msg='The sampler started off the constraint surface')

        self.assertEqual(eta_samples.shape, (num_samples, self.R_max), msg='The samples have the wrong dimensions')
        self.assertEqual(accept_prob.shape, (num_samples,), msg='The acceptance probabilities have the wrong dimensions')
        self.assertTrue(np.all(np.isfinite(np.asarray(eta_samples))), msg='The samples are not finite')

        # The averaged step size from warmup, which the sampling phase holds fixed
        self.assertEqual(step_size.shape, (), msg='The step size should be a scalar')
        self.assertGreater(float(step_size), 0.0, msg='The tuned step size is not positive')

    def test_get_eta_samples_satisfy_the_constraints(self):

        eta_samples = cov._get_eta_samples(
            jax.random.PRNGKey(1), self.phi, self.R_max,
            self.theta, self.sigma_grid, self.options
        ).eta_samples

        violations = jax.vmap(lambda eta: cov._constraints(eta, self.phi))(eta_samples)

        options = self.options.hmc_options.hmc_integrator_options

        # Every sample has to reproduce the score and the Fisher information it came from
        self.assertLess(float(jnp.max(jnp.abs(violations))), options.tol, msg='The samples do not satisfy the constraints')

    def test_get_eta_samples_explore(self):

        trace = cov._get_eta_samples(
            jax.random.PRNGKey(1), self.phi, self.R_max,
            self.theta, self.sigma_grid, self.options
        )

        accept_prob = trace.accept_prob
        eta_samples = np.asarray(trace.eta_samples)

        self.assertGreater(float(accept_prob.mean()), 0.5, msg='The sampler is rejecting most of its proposals')
        self.assertTrue(np.all(eta_samples[:, :self.R].std(axis=0) > 0), msg='The carrier coordinates are not moving')

        # The padded coordinates enter the prior but not the constraints, so they are
        # sampled freely rather than pinned
        self.assertTrue(np.all(eta_samples[:, self.R:].std(axis=0) > 0), msg='The padded coordinates are not moving')

    def test_get_eta_samples_maps_over_chains(self):

        num_chains = 3
        chain_keys = jax.random.split(jax.random.PRNGKey(1), num_chains)

        # The trace is a pytree, so mapping the sampler over a batch of keys gives a
        # trace of batched chains rather than a batch of traces
        trace = jax.vmap(
            cov._get_eta_samples, in_axes=(0, None, None, None, None, None)
        )(chain_keys, self.phi, self.R_max, self.theta, self.sigma_grid, self.options)

        num_samples = self.options.hmc_options.num_samples

        self.assertIsInstance(trace, cov.SamplerTrace, msg='Mapping over chains did not preserve the trace')
        self.assertEqual(trace.eta_samples.shape, (num_chains, num_samples, self.R_max), msg='The mapped samples have the wrong dimensions')
        self.assertEqual(trace.accept_prob.shape, (num_chains, num_samples), msg='The mapped acceptance probabilities have the wrong dimensions')
        self.assertEqual(trace.step_size.shape, (num_chains,), msg='The mapped step sizes have the wrong dimensions')
        self.assertEqual(trace.start_error.shape, (num_chains,), msg='The mapped starting residuals have the wrong dimensions')

        # Independent keys, so no two chains coincide
        chains = np.asarray(trace.eta_samples)
        self.assertFalse(np.array_equal(chains[0], chains[1]), msg='Two chains produced identical draws')

    def test_get_eta_samples_is_reproducible(self):

        first = cov._get_eta_samples(jax.random.PRNGKey(9), self.phi, self.R_max, self.theta, self.sigma_grid, self.options).eta_samples
        second = cov._get_eta_samples(jax.random.PRNGKey(9), self.phi, self.R_max, self.theta, self.sigma_grid, self.options).eta_samples

        self.assertTrue(np.array_equal(np.asarray(first), np.asarray(second)), msg='Sampling is not reproducible from a key')


class TestSufficientStatistics(CovariatesTestCase):

    @classmethod
    def setUpClass(cls):

        super().setUpClass()

        cls.log_T_1, cls.log_T_2, cls.sign_T_2 = cov._get_gene_sufficient_statistics(
            jax.random.PRNGKey(3), cls.phi, cls.R_max,
            cls.theta, cls.sigma_grid, cls.options
        )

    def test_shapes(self):

        n_components = len(self.sigma_grid)

        self.assertEqual(self.log_T_1.shape, (n_components,), msg='The first statistic has the wrong dimensions')
        self.assertEqual(self.log_T_2.shape, (n_components,), msg='The second statistic has the wrong dimensions')
        self.assertEqual(self.sign_T_2.shape, (n_components,), msg='The signs have the wrong dimensions')

    def test_responsibilities_are_normalized(self):

        # The responsibilities of one carrier sum to one over components, and the masked
        # carriers contribute nothing, so summing the first statistic recovers the number
        # of carriers
        self.assertAlmostEqual(float(jnp.exp(self.log_T_1).sum()), float(self.R), places=8, msg='The mixture responsibilities do not sum to the number of carriers')

    def test_statistics_are_finite(self):

        self.assertTrue(np.all(np.isfinite(np.asarray(self.log_T_1))), msg='The first statistic is not finite')
        self.assertTrue(np.all(np.isfinite(np.asarray(self.log_T_2))), msg='The second statistic is not finite')
        self.assertTrue(np.all(np.isin(np.asarray(self.sign_T_2), [-1.0, 0.0, 1.0])), msg='The signs are not signs')

    def test_second_statistic_tracks_the_covariate_values(self):

        # The covariate values are all negative here, so the statistic that weights them
        # by responsibility has to be negative too
        self.assertTrue(np.all(np.asarray(self.sign_T_2) < 0), msg='The sign of the second statistic does not follow the covariate values')


class TestUpdateThetaHat(CovariatesTestCase):

    @classmethod
    def setUpClass(cls):

        super().setUpClass()

        log_T_1, log_T_2, sign_T_2 = cov._get_gene_sufficient_statistics(
            jax.random.PRNGKey(3), cls.phi, cls.R_max,
            cls.theta, cls.sigma_grid, cls.options
        )

        cls.n_genes = 5
        cls.log_T_1 = jnp.stack([log_T_1] * cls.n_genes)
        cls.log_T_2 = jnp.stack([log_T_2] * cls.n_genes)
        cls.sign_T_2 = jnp.stack([sign_T_2] * cls.n_genes)

        cls.n_components = len(cls.sigma_grid)

    def update(self, iteration, log_T_hat_1=None, log_T_hat_2=None, sign_T_hat_2=None):

        if log_T_hat_1 is None:
            log_T_hat_1 = jnp.full(self.n_components, -jnp.inf)
        if log_T_hat_2 is None:
            log_T_hat_2 = jnp.full(self.n_components, -jnp.inf)
        if sign_T_hat_2 is None:
            sign_T_hat_2 = jnp.ones(self.n_components)

        return cov._update_theta_hat(
            iteration, self.n_genes, jnp.log(jnp.array(float(self.R))), self.sigma_grid,
            self.log_T_1, self.log_T_2, self.sign_T_2,
            log_T_hat_1, log_T_hat_2, sign_T_hat_2,
            self.options
        )

    def test_weights_lie_on_the_simplex(self):

        theta_hat, _, _, _ = self.update(1)

        self.assertEqual(theta_hat.upsilon.shape, (self.n_components,), msg='The weights have the wrong dimensions')
        self.assertAlmostEqual(float(theta_hat.upsilon.sum()), 1.0, places=8, msg='The mixture weights do not sum to one')
        self.assertTrue(np.all(np.asarray(theta_hat.upsilon) >= 0), msg='The mixture weights are not non-negative')

    def test_location_is_recovered(self):

        theta_hat, _, _, _ = self.update(1)

        # Every gene carries the same statistics here, drawn under a prior located at the
        # true value, so the update should land near it
        self.assertTrue(np.isfinite(float(theta_hat.mu)), msg='The location is not finite')
        self.assertAlmostEqual(float(theta_hat.mu), float(self.theta.mu), delta=0.5, msg='The location is far from the one the samples came from')

    def test_step_size_is_held_then_decayed(self):

        options = self.options.em_update_options

        # During the burn-in the smoothing takes the new statistics outright, so the
        # running estimate equals the pooled statistics of this iteration
        _, log_T_hat_1_burn_in, _, _ = self.update(1)
        pooled = pooled_over_genes(self.log_T_1)

        self.assertTrue(np.allclose(log_T_hat_1_burn_in, pooled), msg='The burn-in step size should take the new statistics outright')

        # After the burn-in the estimate is a mixture of the old and the new, so a
        # different starting value has to leave a trace
        start = jnp.full(self.n_components, 0.0)
        _, log_T_hat_1_decayed, _, _ = self.update(options.init_no_decay_steps + 2, log_T_hat_1=start)

        self.assertFalse(np.allclose(log_T_hat_1_decayed, pooled), msg='The decayed step size should retain some of the previous estimate')


class TestCheckConvergence(CovariatesTestCase):

    @classmethod
    def setUpClass(cls):

        super().setUpClass()

        cls.convergence_options = cls.options.check_convergence_options
        cls.iters_needed = 2 * cls.convergence_options.window + (cls.convergence_options.min_consecutive - 1)

        cls.n_components = len(cls.sigma_grid)
        cls.history_length = cls.iters_needed + 5

    def test_not_converged_before_the_windows_fill(self):

        mu_history = jnp.full(self.history_length, 0.5)
        upsilon_history = jnp.full((self.history_length, self.n_components), 1 / self.n_components)

        converged, rel_mu, rel_upsilon = cov._check_convergence_sustained(self.iters_needed - 1, mu_history, upsilon_history, self.options)

        self.assertFalse(bool(converged), msg='Convergence should not be declared before both windows are filled')
        self.assertTrue(np.isnan(float(rel_mu)), msg='The relative change should be nan before both windows are filled')
        self.assertTrue(np.isnan(float(rel_upsilon)), msg='The relative change should be nan before both windows are filled')

    def test_converged_on_a_flat_history(self):

        mu_history = jnp.full(self.history_length, 0.5)
        upsilon_history = jnp.full((self.history_length, self.n_components), 1 / self.n_components)

        converged, rel_mu, rel_upsilon = cov._check_convergence_sustained(self.iters_needed, mu_history, upsilon_history, self.options)

        self.assertTrue(bool(converged), msg='A history that never changes should be converged')
        self.assertAlmostEqual(float(rel_mu), 0.0, places=12, msg='The relative change should vanish on a flat history')
        self.assertAlmostEqual(float(rel_upsilon), 0.0, places=12, msg='The relative change should vanish on a flat history')

    def test_not_converged_on_a_drifting_location(self):

        mu_history = jnp.arange(self.history_length, dtype=float) * 0.1 + 1.0
        upsilon_history = jnp.full((self.history_length, self.n_components), 1 / self.n_components)

        converged, rel_mu, _ = cov._check_convergence_sustained(self.iters_needed, mu_history, upsilon_history, self.options)

        self.assertFalse(bool(converged), msg='A drifting location should not be converged')
        self.assertGreater(float(rel_mu), self.convergence_options.tol_mu, msg='A drifting location should exceed its tolerance')

    def test_not_converged_on_drifting_weights(self):

        mu_history = jnp.full(self.history_length, 0.5)
        drift = jnp.arange(self.history_length, dtype=float)[:, None] * 0.01 + 0.1
        upsilon_history = jnp.tile(drift, (1, self.n_components))

        converged, _, rel_upsilon = cov._check_convergence_sustained(self.iters_needed, mu_history, upsilon_history, self.options)

        self.assertFalse(bool(converged), msg='Drifting weights should not be converged')
        self.assertGreater(float(rel_upsilon), self.convergence_options.tol_upsilon, msg='Drifting weights should exceed their tolerance')

    def test_noise_below_tolerance_still_converges(self):

        # The expectation step is stochastic, so the criterion has to tolerate a trace
        # that jitters without drifting
        generator = np.random.default_rng(7)
        mu_history = jnp.array(0.5 + generator.normal(0, 1E-5, self.history_length))
        upsilon_history = jnp.full((self.history_length, self.n_components), 1 / self.n_components)

        converged, _, _ = cov._check_convergence_sustained(self.iters_needed, mu_history, upsilon_history, self.options)

        self.assertTrue(bool(converged), msg='A trace that only jitters should be converged')


class TestUnimodalUpsilonInit(CovariatesTestCase):

    def test_grid_geometry(self):

        options = cov.UnimodalUpsilonInitOptions()

        for sigma2_eta_hat in [0.2, 1.0, 3.0]:
            sigma2_grid, _ = cov._unimodal_upsilon_init(sigma2_eta_hat)
            sigma2_grid = np.asarray(sigma2_grid)

            self.assertEqual(sigma2_grid.shape, (options.n_components,), msg='The grid has the wrong number of components')
            self.assertTrue(np.all(np.diff(sigma2_grid) > 0), msg='The grid is not increasing')

            # Equidistant on a log scale, centered on the target variance
            log_grid = np.log(sigma2_grid)

            self.assertTrue(np.allclose(np.diff(log_grid), log_grid[1] - log_grid[0]), msg='The grid is not equidistant on a log scale')
            self.assertAlmostEqual(log_grid.mean(), np.log(sigma2_eta_hat), places=10, msg='The grid is not centered on the target variance')
            self.assertAlmostEqual(log_grid[0], np.log(sigma2_eta_hat) - options.scale_factor, places=10, msg='The grid does not span the requested width')

    def test_degrees_of_freedom_must_admit_a_variance(self):

        # The inverse gamma scale is proportional to t_dof / 2 - 1, so it vanishes at two
        # degrees of freedom and turns negative below. The density is then undefined and
        # the weights come back as nan, which is worse than refusing outright
        for t_dof in (2, 1):

            options = cov.EBOptions(
                unimodal_upsilon_init_options=cov.UnimodalUpsilonInitOptions(t_dof=t_dof)
            )

            with self.assertRaises(ValueError, msg='A t distribution with no variance should be refused'):
                cov._unimodal_upsilon_init(0.1, options)

    def test_the_smallest_admissible_degrees_of_freedom(self):

        # Just above the bound the weights are still usable, so the guard is not turning
        # away a legitimate choice
        options = cov.EBOptions(
            unimodal_upsilon_init_options=cov.UnimodalUpsilonInitOptions(t_dof=2.5)
        )

        _, upsilon = cov._unimodal_upsilon_init(0.1, options)
        upsilon = np.asarray(upsilon)

        self.assertTrue(np.all(np.isfinite(upsilon)), msg='The weights are not finite just above the bound')
        self.assertAlmostEqual(upsilon.sum(), 1.0, places=8, msg='The weights do not sum to one just above the bound')

    def test_weights_lie_on_the_simplex(self):

        for sigma2_eta_hat in [0.2, 1.0, 3.0]:
            _, upsilon = cov._unimodal_upsilon_init(sigma2_eta_hat)
            upsilon = np.asarray(upsilon)

            self.assertAlmostEqual(upsilon.sum(), 1.0, places=8, msg='The initial weights do not sum to one')
            self.assertTrue(np.all(upsilon >= -1E-10), msg='The initial weights are not non-negative')

    def test_weights_reproduce_the_target_variance(self):

        for sigma2_eta_hat in [0.2, 1.0, 3.0]:
            sigma2_grid, upsilon = cov._unimodal_upsilon_init(sigma2_eta_hat)

            variance = float(np.asarray(sigma2_grid) @ np.asarray(upsilon))

            self.assertAlmostEqual(variance, sigma2_eta_hat, places=6, msg='The initial weights do not reproduce the target variance')

    def test_weights_are_unimodal(self):

        for sigma2_eta_hat in [0.2, 1.0, 3.0]:
            _, upsilon = cov._unimodal_upsilon_init(sigma2_eta_hat)

            differences = np.diff(np.asarray(upsilon))
            signs = np.sign(differences)
            signs = signs[signs != 0]

            # Unimodal means the weights rise and then fall, so the sign of the
            # differences changes at most once
            self.assertLessEqual(int(np.sum(np.diff(signs) != 0)), 1, msg='The initial weights are not unimodal')

    def test_subproblem_reports_failure(self):

        options = cov.EBOptions()
        f_opt = options.unimodal_upsilon_init_options

        sigma2_grid = np.exp(np.linspace(-f_opt.scale_factor, f_opt.scale_factor, f_opt.n_components))
        ig_density = np.full(f_opt.n_components, 1 / f_opt.n_components)

        # The target variance is far outside the span of the grid, so the equality
        # constraints cannot be met and the caller has to be told
        result = cov._unimodal_upsilon_init_subproblem(sigma2_grid, ig_density, 1E6, 0, options)

        self.assertFalse(result.success, msg='An infeasible subproblem should report failure')


class TestMixingStatistics(unittest.TestCase):

    r'''The convergence statistics, on draws whose answer is known in advance.

    The statistics themselves come from arviz_stats, so what is tested here is the wrapping:
    the trimming to real carriers, the single chain split, and the cases arviz_stats reports
    something other than a refusal for.
    '''

    @classmethod
    def setUpClass(cls):

        cls.rng = np.random.default_rng(0)

    @staticmethod
    def diagnostics_for(draws, R=None):

        # One gene, in a stratum of its own, which is the smallest object the statistics
        # can be asked of
        draws = np.asarray(draws)
        num_chains, num_samples, R_max = draws.shape

        return cov.EBDiagnostics(
            jnp.array([0]), jnp.array([R_max if R is None else R]), jnp.array([R_max]),
            jnp.zeros((1, num_chains, num_samples)), jnp.ones((1, num_chains)),
            jnp.zeros((1, num_chains)),
            {R_max: jnp.asarray(draws)[None]}, {R_max: jnp.array([0])}
        )

    def test_independent_draws(self):

        n_chains, n_samples = 4, 500
        diagnostics = self.diagnostics_for(self.rng.normal(size=(n_chains, n_samples, 3)))

        rhat = np.asarray(diagnostics.rhat_for_gene(0))
        ess = np.asarray(diagnostics.ess_for_gene(0))

        # Independent draws from one distribution: the statistic sits at one and the
        # effective sample size recovers the number of draws
        self.assertEqual(rhat.shape, (3,), msg='The statistic is not reported per coordinate')
        self.assertTrue(np.all(np.abs(rhat - 1.0) < 0.01), msg='Independent draws did not give a statistic of one')
        self.assertTrue(np.all(np.abs(ess / (n_chains * n_samples) - 1.0) < 0.1), msg='Independent draws did not recover their own count')

    def test_correlated_draws(self):

        n_chains, n_samples, rho = 4, 4000, 0.9

        draws = np.zeros((n_chains, n_samples, 1))
        for t in range(1, n_samples):
            draws[:, t, 0] = rho * draws[:, t - 1, 0] + self.rng.normal(size=n_chains)

        # A first order autoregressive chain has a known integrated autocorrelation time,
        # so its effective sample size is known too
        expected = n_chains * n_samples * (1 - rho) / (1 + rho)
        ess = float(self.diagnostics_for(draws).ess_for_gene(0)[0])

        self.assertLess(abs(ess / expected - 1.0), 0.15, msg='The effective sample size does not match the known autocorrelation time')
        self.assertLess(ess, n_chains * n_samples, msg='Correlated draws are worth more than independent ones')

    def test_chains_that_disagree(self):

        # Chains that never met, which is the failure the statistic exists to catch
        draws = np.stack([self.rng.normal(loc=loc, size=(500, 1)) for loc in (0.0, 10.0, 0.0, 10.0)])
        diagnostics = self.diagnostics_for(draws)

        self.assertGreater(float(diagnostics.rhat_for_gene(0)[0]), 1.1, msg='Chains sampling different distributions were not flagged')
        self.assertLess(float(diagnostics.ess_for_gene(0)[0]), 100.0, msg='Chains sampling different distributions kept a large effective sample size')

    def test_drift_within_one_chain(self):

        # arviz_stats refuses a single chain, so this is only caught because the chain is split
        # in half before it is handed over
        draws = (np.arange(1000) / 100.0 + self.rng.normal(size=1000)).reshape(1, 1000, 1)

        self.assertGreater(float(self.diagnostics_for(draws).rhat_for_gene(0)[0]), 1.1, msg='A drifting chain was not flagged')

    def test_one_stationary_chain(self):

        # The other side of that split: one well behaved chain still has to produce a
        # statistic, and it has to be close to one
        diagnostics = self.diagnostics_for(self.rng.normal(size=(1, 1000, 2)))

        rhat = np.asarray(diagnostics.rhat_for_gene(0))

        self.assertTrue(np.all(np.isfinite(rhat)), msg='A single chain gave no statistic')
        self.assertTrue(np.all(np.abs(rhat - 1.0) < 0.05), msg='A single stationary chain was flagged')

    def test_a_coordinate_that_never_moved(self):

        draws = np.ones((2, 100, 2))
        draws[:, :, 1] = self.rng.normal(size=(2, 100))

        diagnostics = self.diagnostics_for(draws)

        # arviz_stats refuses the statistic on a static coordinate but reports its effective
        # sample size as every draw, which is what has to be caught here
        self.assertTrue(np.isnan(diagnostics.rhat_for_gene(0)[0]), msg='A static coordinate was given a statistic')
        self.assertTrue(np.isnan(diagnostics.ess_for_gene(0)[0]), msg='A static coordinate was given an effective sample size')

        self.assertFalse(np.isnan(diagnostics.rhat_for_gene(0)[1]), msg='A moving coordinate was refused a statistic')
        self.assertFalse(np.isnan(diagnostics.ess_for_gene(0)[1]), msg='A moving coordinate was refused an effective sample size')

    def test_chains_that_are_too_short(self):

        diagnostics = self.diagnostics_for(self.rng.normal(size=(1, 3, 2)))

        self.assertTrue(np.all(np.isnan(np.asarray(diagnostics.rhat_for_gene(0)))), msg='A chain too short to split was given a statistic')
        self.assertTrue(np.all(np.isnan(np.asarray(diagnostics.ess_for_gene(0)))), msg='A chain too short to split was given an effective sample size')

    def test_the_padded_coordinates_are_dropped(self):

        draws = self.rng.normal(size=(2, 200, 8))

        # Only the real carriers are handed to arviz_stats, so the statistics are reported for
        # those and the padding never reaches it
        diagnostics = self.diagnostics_for(draws, R=5)

        self.assertEqual(diagnostics.rhat_for_gene(0).shape, (5,), msg='The statistic covers the padded coordinates')
        self.assertEqual(diagnostics.ess_for_gene(0).shape, (5,), msg='The effective sample size covers the padded coordinates')


if __name__ == '__main__':

    unittest.main()
