import unittest

import jax
import jax.numpy as jnp
import numpy as np
import scipy as sp

from rvlrs.util import (
    _ndtri_log,
    b_pivot_ci,
    latent_beta,
    log_binom,
    log_cumsum,
    log_mid_p_value,
    log_p_value,
    log_p_value_lower,
    log_p_value_upper,
    log_poisson_binomial_pmf,
    log_poisson_binomial_pmf_fft,
    log_responsibilities,
    pb_pivot_ci,
    posterior_frame,
    posterior_summaries
)


def latent_beta_reference(log_odds_beta, omega):

    # An independent implementation of the same map, built on the log-space normal
    # quantile that `scipy` provides, rather than on the one under test
    log_half = np.log(0.5)

    expit_input = -np.asarray(log_odds_beta, dtype=float) - np.log(omega / (1 - omega))

    log_p = -np.logaddexp(0.0, -expit_input)
    log_one_minus_p = -np.logaddexp(0.0, expit_input)

    z = np.where(
        expit_input > 0,
        -sp.special.ndtri_exp(np.minimum(log_one_minus_p, log_half)),
        sp.special.ndtri_exp(np.minimum(log_p, log_half))
    )

    return -sp.special.ndtri_exp(np.log(omega)) - z


class TestLogBinom(unittest.TestCase):

    def test_known_values(self):

        self.assertAlmostEqual(float(log_binom(5.0, 2.0)), np.log(10.0), places=10, msg='Log binomial coefficient is incorrect')
        self.assertAlmostEqual(float(log_binom(1.0, 1.0)), 0.0, places=10, msg='Log binomial coefficient is incorrect')

        y = jnp.arange(0.0, 11.0)
        expected = np.log(sp.special.comb(10, np.arange(0, 11)))

        self.assertTrue(np.allclose(log_binom(10.0, y), expected), msg='Log binomial coefficients disagree with `scipy`')

    def test_edges(self):

        x = jnp.array([1.0, 5.0, 20.0, 100.0])

        self.assertTrue(np.allclose(log_binom(x, 0.0), 0.0), msg='Choosing none should give a coefficient of one')
        self.assertTrue(np.allclose(log_binom(x, x), 0.0), msg='Choosing everything should give a coefficient of one')

    def test_symmetry(self):

        x = 30.0
        y = jnp.arange(0.0, x + 1)

        self.assertTrue(np.allclose(log_binom(x, y), log_binom(x, x - y)), msg='Log binomial coefficients are not symmetric')

    def test_out_of_range(self):

        # Outside 0 <= y <= x the coefficient is zero, which is negative infinity in logs
        out_of_range = log_binom(5.0, jnp.array([-2.0, -1.0, 6.0, 7.0]))

        self.assertTrue(np.all(np.asarray(out_of_range) == -np.inf), msg='Out-of-range coefficients should be negative infinity')

        in_range = log_binom(5.0, jnp.array([0.0, 1.0, 4.0, 5.0]))

        self.assertTrue(np.all(np.isfinite(np.asarray(in_range))), msg='In-range coefficients should be finite')

    def test_large_arguments(self):

        # The point of working in log space is that these coefficients overflow otherwise
        x, y = 2000.0, 1000.0
        expected = sp.special.gammaln(x + 1) - sp.special.gammaln(y + 1) - sp.special.gammaln(x - y + 1)

        self.assertTrue(np.isfinite(float(log_binom(x, y))), msg='Large log binomial coefficient is not finite')
        self.assertAlmostEqual(float(log_binom(x, y)), expected, places=8, msg='Large log binomial coefficient is incorrect')

    def test_shape(self):

        y = jnp.arange(0.0, 6.0)

        self.assertEqual(log_binom(5.0, y).shape, y.shape, msg='Log binomial coefficient has the wrong dimensions')


class TestLogCumsum(unittest.TestCase):

    def test_log_cumsum(self):

        x = np.array([0.1, 0.2, 0.3, 0.4])
        log_y = log_cumsum(jnp.log(x))

        self.assertEqual(log_y.shape, x.shape, msg='Cumulative sums have the wrong dimensions')
        self.assertTrue(np.allclose(np.exp(np.asarray(log_y)), np.cumsum(x)), msg='Cumulative sums are incorrect')

    def test_log_cumsum_is_monotone(self):

        generator = np.random.default_rng(42)
        log_x = generator.standard_normal(50) * 5

        log_y = np.asarray(log_cumsum(jnp.array(log_x)))

        # Every summand is positive, so the cumulative sums can only increase
        self.assertTrue(np.all(np.diff(log_y) >= 0), msg='Cumulative sums are not monotone')

    def test_log_cumsum_underflows_gracefully(self):

        # These summands are far below the smallest representable double, which is the
        # reason for accumulating in log space at all
        log_x = np.full(3, -800.0)
        log_y = np.asarray(log_cumsum(jnp.array(log_x)))

        self.assertTrue(np.all(np.isfinite(log_y)), msg='Cumulative sums of tiny summands are not finite')
        self.assertTrue(np.allclose(log_y, -800.0 + np.log(np.arange(1, 4))), msg='Cumulative sums of tiny summands are incorrect')

    def test_log_cumsum_with_zero_summands(self):

        # A summand of negative infinity is a zero, which leaves the running total alone
        log_y = np.asarray(log_cumsum(jnp.array([-jnp.inf, 0.0, -jnp.inf, 0.0])))

        self.assertEqual(log_y[0], -np.inf, msg='A leading zero summand should leave the total at zero')
        self.assertTrue(np.allclose(log_y[1:], np.log([1.0, 1.0, 2.0])), msg='Zero summands are not handled correctly')

    def test_log_cumsum_of_all_zeros(self):

        log_y = np.asarray(log_cumsum(jnp.full(4, -jnp.inf)))

        self.assertTrue(np.all(log_y == -np.inf), msg='Cumulative sums of zeros should all be zero')


def poisson_binomial_pmf_reference(p):

    # The distribution of a sum of independent Bernoulli trials is the convolution of
    # their individual distributions
    pmf = np.array([1.0])
    for p_i in p:
        pmf = np.convolve(pmf, [1 - p_i, p_i])

    return pmf


class TestLogPoissonBinomialPmf(unittest.TestCase):

    def test_shape(self):

        for n in [1, 2, 5, 30]:
            p = jnp.full(n, 0.4)
            self.assertEqual(log_poisson_binomial_pmf(p).shape, (n + 1,), msg='Log PMF has the wrong dimensions')

    def test_single_trial(self):

        log_pmf = np.asarray(log_poisson_binomial_pmf(jnp.array([0.3])))

        self.assertTrue(np.allclose(log_pmf, np.log([0.7, 0.3])), msg='A single trial should give a Bernoulli distribution')

    def test_matches_the_convolution(self):

        generator = np.random.default_rng(42)

        for n in [2, 3, 10, 50]:
            p = generator.uniform(size=n)
            pmf = np.exp(np.asarray(log_poisson_binomial_pmf(jnp.array(p))))

            self.assertTrue(np.allclose(pmf, poisson_binomial_pmf_reference(p), rtol=0.0, atol=1e-12), msg='Log PMF disagrees with the direct convolution')

    def test_sums_to_one(self):

        generator = np.random.default_rng(42)
        p = generator.uniform(size=100)

        log_pmf = log_poisson_binomial_pmf(jnp.array(p))

        self.assertAlmostEqual(float(jax.scipy.special.logsumexp(log_pmf)), 0.0, places=10, msg='Log PMF does not sum to one')

    def test_equal_probabilities_give_the_binomial(self):

        n, q = 20, 0.3
        log_pmf = np.asarray(log_poisson_binomial_pmf(jnp.full(n, q)))
        expected = sp.stats.binom.logpmf(np.arange(n + 1), n, q)

        self.assertTrue(np.allclose(log_pmf, expected), msg='Equal probabilities should give the binomial distribution')

    def test_mean_and_variance(self):

        generator = np.random.default_rng(42)
        p = generator.uniform(size=40)

        pmf = np.exp(np.asarray(log_poisson_binomial_pmf(jnp.array(p))))
        k = np.arange(p.size + 1)
        mean = np.sum(k * pmf)
        variance = np.sum((k - mean) ** 2 * pmf)

        self.assertAlmostEqual(mean, np.sum(p), places=10, msg='Mean should be the sum of the probabilities')
        self.assertAlmostEqual(variance, np.sum(p * (1 - p)), places=10, msg='Variance should be the sum of the Bernoulli variances')

    def test_is_invariant_to_the_order_of_the_trials(self):

        generator = np.random.default_rng(42)
        p = generator.uniform(size=25)

        log_pmf = np.asarray(log_poisson_binomial_pmf(jnp.array(p)))
        log_pmf_permuted = np.asarray(log_poisson_binomial_pmf(jnp.array(generator.permutation(p))))

        self.assertTrue(np.allclose(log_pmf, log_pmf_permuted), msg='Log PMF should not depend on the order of the trials')

    def test_certain_trials(self):

        # Trials that always or never succeed shift the distribution without spreading it
        log_pmf = np.asarray(log_poisson_binomial_pmf(jnp.array([0.0, 1.0, 0.5])))

        self.assertEqual(log_pmf[0], -np.inf, msg='No successes should be impossible with a certain trial')
        self.assertEqual(log_pmf[3], -np.inf, msg='All successes should be impossible with a trial that never succeeds')
        self.assertTrue(np.allclose(log_pmf[1:3], np.log(0.5)), msg='Certain trials are not handled correctly')

    def test_many_trials_do_not_underflow(self):

        # The tails of this distribution are far below the smallest representable double
        n = 2000
        log_pmf = np.asarray(log_poisson_binomial_pmf(jnp.full(n, 0.5)))
        expected = sp.stats.binom.logpmf(np.arange(n + 1), n, 0.5)

        self.assertTrue(np.all(np.isfinite(log_pmf)), msg='Log PMF of many trials is not finite')
        self.assertTrue(np.allclose(log_pmf, expected, rtol=1e-10), msg='Log PMF of many trials is incorrect')

    def test_forward_derivative(self):

        # Removing trial i leaves a distribution r, and d P(K = k) / d p_i = r(k - 1) - r(k)
        p = np.array([0.2, 0.7, 0.4, 0.9])
        jacobian = np.asarray(jax.jacfwd(lambda p: jnp.exp(log_poisson_binomial_pmf(p)))(jnp.array(p)))

        for i in range(p.size):
            r = poisson_binomial_pmf_reference(np.delete(p, i))
            expected = np.concatenate(([0.0], r)) - np.concatenate((r, [0.0]))

            self.assertTrue(np.allclose(jacobian[:, i], expected), msg='Forward-mode derivative is incorrect')

    def test_under_vmap(self):

        p = jnp.array([[0.2, 0.3, 0.9], [0.5, 0.5, 0.5]])
        log_pmf = jax.vmap(log_poisson_binomial_pmf)(p)

        self.assertEqual(log_pmf.shape, (2, 4), msg='Batched log PMF has the wrong dimensions')
        for row in range(p.shape[0]):
            self.assertTrue(np.allclose(log_pmf[row], log_poisson_binomial_pmf(p[row])), msg='Batched log PMF disagrees with the unbatched one')

    def test_explicit_number_of_trials_matches_the_default(self):

        p = jnp.array([0.2, 0.7, 0.4, 0.9])

        self.assertTrue(np.array_equal(np.asarray(log_poisson_binomial_pmf(p, p.size)), np.asarray(log_poisson_binomial_pmf(p))), msg='Passing every trial explicitly should match the default')

    def test_padded_trials_are_ignored(self):

        generator = np.random.default_rng(42)
        p = generator.uniform(size=5)

        # Padding values that would break the recursion if they were ever read
        for padding in [0.0, 1.0, np.nan]:
            p_padded = jnp.array(np.concatenate((p, np.full(3, padding))))
            log_pmf = np.asarray(log_poisson_binomial_pmf(p_padded, p.size))

            self.assertEqual(log_pmf.shape, (9,), msg='The padded log PMF should have the padded length')
            self.assertTrue(np.allclose(np.exp(log_pmf[:6]), poisson_binomial_pmf_reference(p), rtol=0.0, atol=1e-12), msg='The padding changed the log PMF of the real trials')
            self.assertTrue(np.all(np.isneginf(log_pmf[6:])), msg='More successes than trials should be impossible')

    def test_traced_number_of_trials_under_vmap(self):

        # Genes in one stratum share a padded length but not a number of carriers
        generator = np.random.default_rng(42)
        p = generator.uniform(size=(3, 8))
        n = jnp.array([1, 5, 8])

        log_pmf = np.asarray(jax.vmap(log_poisson_binomial_pmf)(jnp.array(p), n))

        self.assertEqual(log_pmf.shape, (3, 9), msg='Batched padded log PMF has the wrong dimensions')
        for row, n_row in enumerate([1, 5, 8]):
            self.assertTrue(np.allclose(np.exp(log_pmf[row, :n_row + 1]), poisson_binomial_pmf_reference(p[row, :n_row]), rtol=0.0, atol=1e-12), msg='Batched padded log PMF disagrees with the direct convolution')
            self.assertTrue(np.all(np.isneginf(log_pmf[row, n_row + 1:])), msg='Batched padded log PMF should be impossible past the number of trials')

    def test_traced_number_of_trials_under_scan(self):

        generator = np.random.default_rng(42)
        p = jnp.array(generator.uniform(size=(3, 8)))
        n = jnp.array([2, 8, 4])

        _, log_pmf = jax.lax.scan(lambda _, x: (None, log_poisson_binomial_pmf(*x)), None, (p, n))
        expected = jax.vmap(log_poisson_binomial_pmf)(p, n)

        self.assertTrue(np.array_equal(np.asarray(log_pmf), np.asarray(expected)), msg='Scanning over genes disagrees with batching them')

    def test_forward_derivative_with_padding(self):

        p = np.array([0.2, 0.7, 0.4, 0.9])
        p_padded = jnp.array(np.concatenate((p, [0.5, 0.5])))

        jacobian = np.asarray(jax.jacfwd(lambda q: jnp.exp(log_poisson_binomial_pmf(q, p.size)))(p_padded))
        expected = np.asarray(jax.jacfwd(lambda q: jnp.exp(log_poisson_binomial_pmf(q)))(jnp.array(p)))

        self.assertTrue(np.allclose(jacobian[:5, :4], expected), msg='Forward-mode derivative of the real trials changed with padding')
        self.assertFalse(np.any(jacobian[:, 4:]), msg='The padded trials should not affect the log PMF')
        self.assertFalse(np.any(jacobian[5:, :]), msg='The impossible counts should have no derivative')


class TestLogPoissonBinomialPmfFft(unittest.TestCase):

    def test_shape(self):

        for n in [1, 2, 5, 30]:
            p = jnp.full(n, 0.4)
            self.assertEqual(log_poisson_binomial_pmf_fft(p, n).shape, (n + 1,), msg='Log PMF has the wrong dimensions')

    def test_single_trial(self):

        log_pmf = np.asarray(log_poisson_binomial_pmf_fft(jnp.array([0.3]), 1))

        self.assertTrue(np.allclose(log_pmf, np.log([0.7, 0.3])), msg='A single trial should give a Bernoulli distribution')

    def test_no_trials(self):

        log_pmf = np.asarray(log_poisson_binomial_pmf_fft(jnp.array([0.3, 0.4]), 0))

        self.assertEqual(log_pmf[0], 0.0, msg='No trials should give no successes with certainty')
        self.assertTrue(np.all(np.isneginf(log_pmf[1:])), msg='Any success should be impossible with no trials')

    def test_matches_the_convolution(self):

        generator = np.random.default_rng(42)

        for n in [2, 3, 10, 50, 200]:
            p = generator.uniform(size=n)
            pmf = np.exp(np.asarray(log_poisson_binomial_pmf_fft(jnp.array(p), n)))

            self.assertTrue(np.allclose(pmf, poisson_binomial_pmf_reference(p), rtol=0.0, atol=1e-12), msg='Log PMF disagrees with the direct convolution')

    def test_matches_the_recursion_in_the_bulk(self):

        generator = np.random.default_rng(42)
        p = generator.uniform(size=40)

        log_pmf = np.asarray(log_poisson_binomial_pmf_fft(jnp.array(p), p.size))
        expected = np.asarray(log_poisson_binomial_pmf(jnp.array(p)))

        # Only probabilities well above the rounding error are accurate in log space
        bulk = expected > np.log(1e-8)
        self.assertTrue(np.allclose(log_pmf[bulk], expected[bulk], rtol=0.0, atol=1e-6), msg='Log PMF disagrees with the recursion where the probabilities are large')

    def test_sums_to_one(self):

        generator = np.random.default_rng(42)
        p = generator.uniform(size=100)

        log_pmf = log_poisson_binomial_pmf_fft(jnp.array(p), p.size)

        self.assertAlmostEqual(float(jax.scipy.special.logsumexp(log_pmf)), 0.0, places=10, msg='Log PMF does not sum to one')

    def test_equal_probabilities_give_the_binomial(self):

        n, q = 20, 0.3
        pmf = np.exp(np.asarray(log_poisson_binomial_pmf_fft(jnp.full(n, q), n)))
        expected = sp.stats.binom.pmf(np.arange(n + 1), n, q)

        self.assertTrue(np.allclose(pmf, expected, rtol=0.0, atol=1e-12), msg='Equal probabilities should give the binomial distribution')

    def test_mean_and_variance(self):

        generator = np.random.default_rng(42)
        p = generator.uniform(size=40)

        pmf = np.exp(np.asarray(log_poisson_binomial_pmf_fft(jnp.array(p), p.size)))
        k = np.arange(p.size + 1)
        mean = np.sum(k * pmf)
        variance = np.sum((k - mean) ** 2 * pmf)

        self.assertAlmostEqual(mean, np.sum(p), places=10, msg='Mean should be the sum of the probabilities')
        self.assertAlmostEqual(variance, np.sum(p * (1 - p)), places=10, msg='Variance should be the sum of the Bernoulli variances')

    def test_certain_trials(self):

        # The impossible counts only reach the rounding error, not zero
        log_pmf = np.asarray(log_poisson_binomial_pmf_fft(jnp.array([0.0, 1.0, 0.5]), 3))

        self.assertTrue(np.all(np.isfinite(log_pmf)), msg='Log PMF of the trials should be finite')
        self.assertTrue(np.all(log_pmf[[0, 3]] < np.log(1e-14)), msg='Counts made impossible by certain trials should be negligible')
        self.assertTrue(np.allclose(log_pmf[1:3], np.log(0.5)), msg='Certain trials are not handled correctly')

    def test_tails_are_floored(self):

        # The tails of this distribution are far below the smallest representable double
        n = 2000
        log_pmf = np.asarray(log_poisson_binomial_pmf_fft(jnp.full(n, 0.5), n))
        floor = np.log(np.finfo(float).tiny)

        self.assertTrue(np.all(np.isfinite(log_pmf)), msg='Log PMF of many trials is not finite')
        self.assertTrue(np.all(log_pmf >= floor), msg='Log PMF should not fall below the floor')
        self.assertAlmostEqual(log_pmf[n // 2], sp.stats.binom.logpmf(n // 2, n, 0.5), places=10, msg='Log PMF at the mode of many trials is incorrect')

    def test_forward_and_reverse_derivatives(self):

        # Removing trial i leaves a distribution r, and d P(K = k) / d p_i = r(k - 1) - r(k)
        p = np.array([0.2, 0.7, 0.4, 0.9])
        pmf = lambda q: jnp.exp(log_poisson_binomial_pmf_fft(q, p.size))

        expected = np.empty((p.size + 1, p.size))
        for i in range(p.size):
            r = poisson_binomial_pmf_reference(np.delete(p, i))
            expected[:, i] = np.concatenate(([0.0], r)) - np.concatenate((r, [0.0]))

        self.assertTrue(np.allclose(np.asarray(jax.jacfwd(pmf)(jnp.array(p))), expected), msg='Forward-mode derivative is incorrect')
        self.assertTrue(np.allclose(np.asarray(jax.jacrev(pmf)(jnp.array(p))), expected), msg='Reverse-mode derivative is incorrect')

    def test_padded_trials_are_ignored(self):

        generator = np.random.default_rng(42)
        p = generator.uniform(size=5)

        for padding in [0.0, 1.0, np.nan]:
            p_padded = jnp.array(np.concatenate((p, np.full(3, padding))))
            log_pmf = np.asarray(log_poisson_binomial_pmf_fft(p_padded, p.size))

            self.assertEqual(log_pmf.shape, (9,), msg='The padded log PMF should have the padded length')
            self.assertTrue(np.allclose(np.exp(log_pmf[:6]), poisson_binomial_pmf_reference(p), rtol=0.0, atol=1e-12), msg='The padding changed the log PMF of the real trials')
            self.assertTrue(np.all(np.isneginf(log_pmf[6:])), msg='More successes than trials should be impossible')

    def test_traced_number_of_trials_under_vmap(self):

        generator = np.random.default_rng(42)
        p = generator.uniform(size=(3, 8))
        n = jnp.array([1, 5, 8])

        log_pmf = np.asarray(jax.vmap(log_poisson_binomial_pmf_fft)(jnp.array(p), n))

        self.assertEqual(log_pmf.shape, (3, 9), msg='Batched padded log PMF has the wrong dimensions')
        for row, n_row in enumerate([1, 5, 8]):
            self.assertTrue(np.allclose(np.exp(log_pmf[row, :n_row + 1]), poisson_binomial_pmf_reference(p[row, :n_row]), rtol=0.0, atol=1e-12), msg='Batched padded log PMF disagrees with the direct convolution')
            self.assertTrue(np.all(np.isneginf(log_pmf[row, n_row + 1:])), msg='Batched padded log PMF should be impossible past the number of trials')

    def test_traced_number_of_trials_under_scan(self):

        generator = np.random.default_rng(42)
        p = jnp.array(generator.uniform(size=(3, 8)))
        n = jnp.array([2, 8, 4])

        _, log_pmf = jax.lax.scan(lambda _, x: (None, log_poisson_binomial_pmf_fft(*x)), None, (p, n))
        expected = jax.vmap(log_poisson_binomial_pmf_fft)(p, n)

        self.assertTrue(np.allclose(np.asarray(log_pmf), np.asarray(expected), rtol=0.0, atol=1e-12), msg='Scanning over genes disagrees with batching them')

    def test_derivative_with_padding(self):

        p = np.array([0.2, 0.7, 0.4, 0.9])
        p_padded = jnp.array(np.concatenate((p, [np.nan, np.nan])))

        jacobian = np.asarray(jax.jacrev(lambda q: jnp.exp(log_poisson_binomial_pmf_fft(q, p.size)))(p_padded))
        expected = np.asarray(jax.jacrev(lambda q: jnp.exp(log_poisson_binomial_pmf_fft(q, p.size)))(jnp.array(p)))

        self.assertTrue(np.allclose(jacobian[:5, :4], expected), msg='Derivative of the real trials changed with padding')
        self.assertFalse(np.any(jacobian[:, 4:]), msg='The padded trials should not affect the log PMF')
        self.assertFalse(np.any(jacobian[5:, :]), msg='The impossible counts should have no derivative')


class TestLogMidPValue(unittest.TestCase):

    @staticmethod
    def binomial_log_pmf(R, q):

        return jnp.array(sp.stats.binom.logpmf(np.arange(R + 1), R, q))

    def test_matches_the_definition(self):

        R, q = 15, 0.3
        pmf = sp.stats.binom.pmf(np.arange(R + 1), R, q)

        for A in range(R + 1):
            less = pmf[pmf < pmf[A] * (1 - 1E-7)].sum()
            tie = pmf[np.abs(pmf - pmf[A]) <= pmf[A] * 1E-7].sum()

            log_mid_p = float(log_mid_p_value(self.binomial_log_pmf(R, q), jnp.asarray(A)))

            self.assertAlmostEqual(np.exp(log_mid_p), less + 0.5 * tie, places=12, msg='The mid-p-value disagrees with its definition')

    def test_is_the_exact_p_value_less_half_the_ties(self):

        R, q = 20, 0.15
        pmf = sp.stats.binom.pmf(np.arange(R + 1), R, q)

        for A in range(R + 1):
            tie = pmf[np.abs(pmf - pmf[A]) <= pmf[A] * 1E-7].sum()
            expected = sp.stats.binomtest(A, R, q).pvalue - 0.5 * tie

            log_mid_p = float(log_mid_p_value(self.binomial_log_pmf(R, q), jnp.asarray(A)))

            self.assertAlmostEqual(np.exp(log_mid_p), expected, places=10, msg='The mid-p-value is not the exact p-value less half the ties')

    def test_averages_one_half_under_the_null(self):

        R, q = 12, 0.3
        log_pmf = self.binomial_log_pmf(R, q)

        mid_p = np.exp([float(log_mid_p_value(log_pmf, jnp.asarray(A))) for A in range(R + 1)])

        self.assertAlmostEqual(float(np.sum(np.exp(np.asarray(log_pmf)) * mid_p)), 0.5, places=12, msg='The mid-p-value should average one half under the null')

    def test_the_mode(self):

        # Every other count is less likely, so only the mode itself is halved
        R, q = 12, 0.3
        log_pmf = self.binomial_log_pmf(R, q)
        mode = int(np.argmax(np.asarray(log_pmf)))

        mid_p = np.exp(float(log_mid_p_value(log_pmf, jnp.asarray(mode))))

        self.assertAlmostEqual(mid_p, 1 - 0.5 * np.exp(float(log_pmf[mode])), places=12, msg='The mid-p-value of the mode should be one less half its probability')

    def test_two_tied_modes(self):

        # With (R + 1) q whole, the binomial has two equally likely modes, which rounding
        # separates slightly and the tolerance has to rejoin
        R, q = 9, 0.5
        log_pmf = self.binomial_log_pmf(R, q)

        for mode in [4, 5]:
            mid_p = np.exp(float(log_mid_p_value(log_pmf, jnp.asarray(mode))))

            self.assertAlmostEqual(mid_p, 1 - np.exp(float(log_pmf[4])), places=12, msg='Both tied modes should be halved')

    def test_padded_support_is_ignored(self):

        # Counts past the number of trials are impossible, as in a padded Poisson binomial PMF
        R, q = 8, 0.4
        log_pmf = self.binomial_log_pmf(R, q)
        padded = jnp.concatenate((log_pmf, jnp.full(5, -jnp.inf)))

        for A in [0, 3, 8]:
            self.assertAlmostEqual(float(log_mid_p_value(padded, jnp.asarray(A))), float(log_mid_p_value(log_pmf, jnp.asarray(A))), places=12, msg='Impossible counts changed the mid-p-value')

    def test_batches_over_leading_axes(self):

        # One observed count against a PMF per row, as for the draws of one gene
        log_pmf = jnp.stack([self.binomial_log_pmf(10, q) for q in [0.1, 0.3, 0.5]])
        A = jnp.asarray(3)

        batched = np.asarray(log_mid_p_value(log_pmf, A))

        self.assertEqual(batched.shape, (3,), msg='The batched mid-p-value has the wrong dimensions')
        for row in range(3):
            self.assertAlmostEqual(float(batched[row]), float(log_mid_p_value(log_pmf[row], A)), places=12, msg='The batched mid-p-value disagrees with the unbatched one')

    def test_accepts_a_float_count(self):

        log_pmf = self.binomial_log_pmf(10, 0.3)

        self.assertEqual(float(log_mid_p_value(log_pmf, jnp.asarray(4.0))), float(log_mid_p_value(log_pmf, jnp.asarray(4))), msg='A float count should give the same mid-p-value as an integer one')

    def test_under_jit_and_vmap(self):

        log_pmf = jnp.stack([self.binomial_log_pmf(10, 0.3)] * 3)
        A = jnp.array([1, 3, 7])

        batched = np.asarray(jax.jit(jax.vmap(log_mid_p_value))(log_pmf, A))

        for row in range(3):
            self.assertAlmostEqual(float(batched[row]), float(log_mid_p_value(log_pmf[row], A[row])), places=12, msg='The mid-p-value changed under jit and vmap')


def binomial_log_pmf(R, q, size=None):

    r'''The binomial log PMF from `scipy`, padded with impossible counts up to `size`.'''

    size = R + 1 if size is None else size

    return jnp.array(sp.stats.binom.logpmf(np.arange(size), R, q))


def binomial_confidence_interval_reference(A, R, eta_bar, alpha=0.05):

    r'''The exact binomial confidence interval of the log odds ratio, by root-finding with `scipy`.'''

    def tail(beta, upper):
        q = sp.special.expit(beta + eta_bar)
        return sp.stats.binom.sf(A - 1, R, q) if upper else sp.stats.binom.cdf(A, R, q)

    lower = -np.inf if A == 0 else sp.optimize.brentq(lambda beta: tail(beta, True) - alpha / 2, -60, 60, xtol=1E-10)
    upper = np.inf if A == R else sp.optimize.brentq(lambda beta: tail(beta, False) - alpha / 2, -60, 60, xtol=1E-10)

    return lower, upper


def averaged_tail_confidence_interval_reference(eta, A, alpha=0.05):

    r'''The confidence interval that inverts the tails of the PMF averaged over the rows of `eta`.'''

    def tails(beta):
        pmfs = [poisson_binomial_pmf_reference(sp.special.expit(row + beta)) for row in eta]
        return np.mean([pmf[:A + 1].sum() for pmf in pmfs]), np.mean([pmf[A:].sum() for pmf in pmfs])

    R = eta.shape[-1]
    lower = -np.inf if A == 0 else sp.optimize.brentq(lambda beta: tails(beta)[1] - alpha / 2, -60, 60, xtol=1E-10)
    upper = np.inf if A == R else sp.optimize.brentq(lambda beta: tails(beta)[0] - alpha / 2, -60, 60, xtol=1E-10)

    return lower, upper


class TestLogPValueTails(unittest.TestCase):

    def test_lower_tail_matches_the_cumulative_distribution(self):

        R, q = 15, 0.3

        for A in range(R + 1):
            self.assertAlmostEqual(np.exp(float(log_p_value_lower(binomial_log_pmf(R, q), A))), sp.stats.binom.cdf(A, R, q), places=12, msg='The lower tail disagrees with the cumulative distribution')

    def test_upper_tail_matches_the_survival_function(self):

        R, q = 15, 0.3

        for A in range(R + 1):
            self.assertAlmostEqual(np.exp(float(log_p_value_upper(binomial_log_pmf(R, q), A))), sp.stats.binom.sf(A - 1, R, q), places=12, msg='The upper tail disagrees with the survival function')

    def test_tails_both_include_the_observed_count(self):

        R, q = 10, 0.4
        log_pmf = binomial_log_pmf(R, q)

        for A in range(R + 1):
            total = np.exp(float(log_p_value_lower(log_pmf, A))) + np.exp(float(log_p_value_upper(log_pmf, A)))
            self.assertAlmostEqual(total, 1 + np.exp(float(log_pmf[A])), places=12, msg='The two tails should overlap at the observed count alone')

    def test_tails_at_the_edges_of_the_support(self):

        R, q = 10, 0.4
        log_pmf = binomial_log_pmf(R, q)

        self.assertAlmostEqual(float(log_p_value_upper(log_pmf, 0)), 0.0, places=12, msg='Every count is at least zero')
        self.assertAlmostEqual(float(log_p_value_lower(log_pmf, R)), 0.0, places=12, msg='Every count is at most the number of trials')

    def test_padded_support_is_ignored(self):

        R, q = 8, 0.4
        log_pmf = binomial_log_pmf(R, q)
        padded = binomial_log_pmf(R, q, size=R + 6)

        for tail in [log_p_value_lower, log_p_value_upper]:
            for A in [0, 3, 8]:
                self.assertAlmostEqual(float(tail(padded, A)), float(tail(log_pmf, A)), places=12, msg='Impossible counts changed a tail')

    def test_batches_over_leading_axes(self):

        log_pmf = jnp.stack([binomial_log_pmf(10, q) for q in [0.1, 0.3, 0.5]])

        for tail in [log_p_value_lower, log_p_value_upper]:
            batched = np.asarray(tail(log_pmf, 3))

            self.assertEqual(batched.shape, (3,), msg='The batched tail has the wrong dimensions')
            for row in range(3):
                self.assertAlmostEqual(float(batched[row]), float(tail(log_pmf[row], 3)), places=12, msg='The batched tail disagrees with the unbatched one')

    def test_accepts_a_float_count(self):

        log_pmf = binomial_log_pmf(10, 0.3)

        for tail in [log_p_value_lower, log_p_value_upper]:
            self.assertEqual(float(tail(log_pmf, jnp.asarray(4.0))), float(tail(log_pmf, jnp.asarray(4))), msg='A float count should give the same tail as an integer one')


class TestLogPValue(unittest.TestCase):

    def test_is_twice_the_smaller_tail(self):

        R, q = 20, 0.15

        for A in range(R + 1):
            expected = min(1.0, 2 * min(sp.stats.binom.cdf(A, R, q), sp.stats.binom.sf(A - 1, R, q)))

            self.assertAlmostEqual(np.exp(float(log_p_value(binomial_log_pmf(R, q), A))), expected, places=12, msg='The p-value is not twice the smaller tail')

    def test_never_exceeds_one(self):

        # Near the mode both tails exceed one half, so doubling the smaller one overshoots
        R, q = 9, 0.5
        log_pmf = binomial_log_pmf(R, q)

        log_p = np.array([float(log_p_value(log_pmf, A)) for A in range(R + 1)])

        self.assertTrue(np.all(log_p <= 0.0), msg='A p-value exceeds one')
        self.assertAlmostEqual(float(log_p[4]), 0.0, places=12, msg='The p-value at the mode should be capped at one')

    def test_is_valid_under_the_null(self):

        # The probability of rejecting at level alpha should not exceed alpha
        R, q = 30, 0.2
        log_pmf = binomial_log_pmf(R, q)
        pmf = np.exp(np.asarray(log_pmf))
        p = np.exp([float(log_p_value(log_pmf, A)) for A in range(R + 1)])

        for alpha in [0.01, 0.05, 0.1]:
            self.assertLessEqual(float(pmf[p <= alpha].sum()), alpha, msg=f'The test rejects too often at level {alpha}')

    def test_padded_support_is_ignored(self):

        R, q = 8, 0.4

        for A in [0, 3, 8]:
            self.assertAlmostEqual(float(log_p_value(binomial_log_pmf(R, q, size=R + 6), A)), float(log_p_value(binomial_log_pmf(R, q), A)), places=12, msg='Impossible counts changed the p-value')

    def test_under_jit_and_vmap(self):

        log_pmf = jnp.stack([binomial_log_pmf(10, 0.3)] * 3)
        A = jnp.array([1, 3, 7])

        batched = np.asarray(jax.jit(jax.vmap(log_p_value))(log_pmf, A))

        for row in range(3):
            self.assertAlmostEqual(float(batched[row]), float(log_p_value(log_pmf[row], A[row])), places=12, msg='The p-value changed under jit and vmap')


class TestBPivotCI(unittest.TestCase):

    def assert_matches_the_reference(self, A, R, eta_bar, alpha=0.05, R_max=None):

        # The default tolerances are too loose to compare with the reference to four places
        beta_lb, beta_ub = b_pivot_ci(eta_bar, A, R, alpha, R if R_max is None else R_max, rtol=1E-5, atol=1E-5)
        expected_lb, expected_ub = binomial_confidence_interval_reference(A, R, eta_bar, alpha)

        for name, got, expected in [('lower', beta_lb, expected_lb), ('upper', beta_ub, expected_ub)]:
            if np.isinf(expected):
                self.assertEqual(float(got), expected, msg=f'The {name} bound should be infinite for A={A}, R={R}')
            else:
                self.assertAlmostEqual(float(got), expected, places=4, msg=f'The {name} bound disagrees with the binomial inversion for A={A}, R={R}')

    def test_matches_the_binomial_inversion(self):

        for A, R, q in [(3, 10, 0.3), (15, 30, 0.5), (6, 16, 0.2), (40, 200, 0.1), (200, 2000, 0.1)]:
            self.assert_matches_the_reference(A, R, sp.special.logit(q))

    def test_far_from_zero(self):

        # The bounds of nearly saturated counts, or of carriers far from the null rate,
        # sit well away from zero
        for A, R, q in [(1999, 2000, 0.1), (99, 100, 0.1), (1, 2000, 0.1), (250, 500, 0.002), (1, 30, 0.001), (29, 30, 0.999)]:
            self.assert_matches_the_reference(A, R, sp.special.logit(q))

    def test_expands_the_bracket(self):

        # A tiny alpha puts a bound more than 10 from the empirical log odds ratio, outside
        # the initial bracket, so the bisection only finds it by widening the bracket
        eta_bar = sp.special.logit(0.3)

        for A, R, alpha in [(1, 1, 1E-10), (0, 1, 1E-10), (1, 2, 1E-12), (3, 10, 1E-15)]:
            beta_0 = sp.special.logit((A + 0.5) / (R + 1)) - eta_bar
            beta_lb, beta_ub = b_pivot_ci(eta_bar, A, R, alpha, R)
            expected_lb, expected_ub = binomial_confidence_interval_reference(A, R, eta_bar, alpha)

            outside = [(float(got), expected) for got, expected in [(beta_lb, expected_lb), (beta_ub, expected_ub)] if np.isfinite(expected) and abs(expected - beta_0) > 10]
            self.assertTrue(outside, msg=f'No bound lies outside the initial bracket for A={A}, R={R}')

            for got, expected in outside:
                self.assertAlmostEqual(got, expected, delta=1E-3 * abs(expected) + 1E-3, msg=f'A bound outside the initial bracket was not found for A={A}, R={R}')

    def test_is_one_sided_at_the_edges(self):

        for A, R in [(0, 10), (10, 10), (1, 1), (0, 1)]:
            self.assert_matches_the_reference(A, R, sp.special.logit(0.3))

        beta_lb, beta_ub = b_pivot_ci(sp.special.logit(0.3), 0, 10, 0.05, 10)
        self.assertEqual(float(beta_lb), -np.inf, msg='The lower bound should be infinite with no cases')
        self.assertTrue(np.isfinite(float(beta_ub)), msg='The upper bound should be finite with no cases')

        beta_lb, beta_ub = b_pivot_ci(sp.special.logit(0.3), 10, 10, 0.05, 10)
        self.assertTrue(np.isfinite(float(beta_lb)), msg='The lower bound should be finite when every carrier is a case')
        self.assertEqual(float(beta_ub), np.inf, msg='The upper bound should be infinite when every carrier is a case')

    def test_padded_support_is_ignored(self):

        eta_bar = sp.special.logit(0.3)

        for A in [0, 4, 12]:
            padded = b_pivot_ci(eta_bar, A, 12, 0.05, 40)
            unpadded = b_pivot_ci(eta_bar, A, 12, 0.05, 12)

            for got, expected in zip(padded, unpadded):
                self.assertAlmostEqual(float(got), float(expected), places=6, msg='A longer support changed the bounds')

    def test_shifts_with_the_covariate_value(self):

        # The interval is on the log odds ratio, so it moves against the covariate value
        A, R = 6, 20
        base = b_pivot_ci(0.0, A, R, 0.05, R)
        shifted = b_pivot_ci(1.5, A, R, 0.05, R)

        for got, expected in zip(shifted, base):
            self.assertAlmostEqual(float(got), float(expected) - 1.5, places=4, msg='The bounds should shift by the covariate value')

    def test_widens_as_alpha_shrinks(self):

        eta_bar = sp.special.logit(0.3)

        for A, R in [(3, 10), (40, 200)]:
            lb_95, ub_95 = b_pivot_ci(eta_bar, A, R, 0.05, R)
            lb_99, ub_99 = b_pivot_ci(eta_bar, A, R, 0.01, R)

            self.assertLess(float(lb_99), float(lb_95), msg='A smaller alpha should lower the lower bound')
            self.assertGreater(float(ub_99), float(ub_95), msg='A smaller alpha should raise the upper bound')

    def test_agrees_with_the_p_value(self):

        # Zero is outside the interval exactly when the p-value of the same tails is below alpha
        R, eta_bar, alpha = 25, sp.special.logit(0.3), 0.05
        log_pmf = binomial_log_pmf(R, 0.3)

        for A in range(R + 1):
            p = np.exp(float(log_p_value(log_pmf, A)))
            if abs(p - alpha) < 1E-3:
                continue

            beta_lb, beta_ub = b_pivot_ci(eta_bar, A, R, alpha, R)
            excludes_zero = float(beta_lb) > 0 or float(beta_ub) < 0

            self.assertEqual(excludes_zero, p < alpha, msg=f'The interval and the p-value disagree for A={A}')

    def test_traced_counts_under_scan(self):

        A = jnp.array([0, 3, 12, 40])
        R = jnp.array([10, 10, 30, 40])
        eta_bar = jnp.array([-1.0, -0.5, 0.0, 0.5])
        R_max = 40

        def body(_, x):
            return None, b_pivot_ci(x[0], x[1], x[2], 0.05, R_max)

        _, (beta_lb, beta_ub) = jax.lax.scan(body, None, (eta_bar, A, R))

        for i in range(4):
            expected = b_pivot_ci(float(eta_bar[i]), int(A[i]), int(R[i]), 0.05, int(R[i]))
            for got, want in zip([beta_lb[i], beta_ub[i]], expected):
                self.assertAlmostEqual(float(got), float(want), places=6, msg='The bounds changed under scan')


class TestPbPivotCI(unittest.TestCase):

    def assert_matches_the_reference(self, eta, A, alpha=0.05):

        # The default tolerances are too loose to compare with the reference to four places
        beta_lb, beta_ub = pb_pivot_ci(jnp.asarray(eta), A, eta.shape[-1], alpha, rtol=1E-5, atol=1E-5)
        expected_lb, expected_ub = averaged_tail_confidence_interval_reference(eta, A, alpha)

        for name, got, expected in [('lower', beta_lb, expected_lb), ('upper', beta_ub, expected_ub)]:
            if np.isinf(expected):
                self.assertEqual(float(got), expected, msg=f'The {name} bound should be infinite for A={A}')
            else:
                self.assertAlmostEqual(float(got), expected, places=4, msg=f'The {name} bound does not invert the averaged tail for A={A}')

    def test_inverts_the_averaged_tails(self):

        eta = np.random.default_rng(0).normal(-1.0, 0.8, size=(6, 12))

        for A in [0, 1, 4, 9, 12]:
            self.assert_matches_the_reference(eta, A)

    def test_a_single_constant_draw_is_the_binomial_interval(self):

        # Every carrier shares one covariate value, so the count is binomial
        eta_bar, A, R = sp.special.logit(0.3), 4, 15

        pb = pb_pivot_ci(jnp.full((1, R), eta_bar), A, R, 0.05)
        b = b_pivot_ci(eta_bar, A, R, 0.05, R)

        for got, expected in zip(pb, b):
            self.assertAlmostEqual(float(got), float(expected), places=4, msg='A constant draw should give the binomial interval')

    def test_identical_draws_match_a_single_draw(self):

        eta = np.random.default_rng(1).normal(-0.5, 1.0, size=(1, 10))

        single = pb_pivot_ci(jnp.asarray(eta), 3, 10, 0.05)
        repeated = pb_pivot_ci(jnp.asarray(np.repeat(eta, 5, axis=0)), 3, 10, 0.05)

        for got, expected in zip(repeated, single):
            self.assertAlmostEqual(float(got), float(expected), places=6, msg='Repeating a draw changed the bounds')

    def test_padded_carriers_are_ignored(self):

        # Draws padded to a stratum length carry arbitrary values past the carriers
        rng = np.random.default_rng(2)
        eta = rng.normal(-1.0, 0.5, size=(4, 7))
        padded = np.concatenate((eta, rng.normal(5.0, 1.0, size=(4, 9))), axis=1)

        for A in [0, 2, 7]:
            got = pb_pivot_ci(jnp.asarray(padded), A, 7, 0.05)
            expected = pb_pivot_ci(jnp.asarray(eta), A, 7, 0.05)

            for g, e in zip(got, expected):
                self.assertAlmostEqual(float(g), float(e), places=4, msg='Padded carriers changed the bounds')

    def test_far_from_zero(self):

        # Nearly every carrier is a case and the carriers are far below the null rate
        eta = np.random.default_rng(3).normal(-4.0, 0.3, size=(3, 60))

        for A in [1, 59]:
            self.assert_matches_the_reference(eta, A)

    def test_expands_the_bracket(self):

        # A tiny alpha puts a bound more than 10 from the empirical log odds ratio, outside
        # the initial bracket, so the bisection only finds it by widening the bracket
        eta = np.random.default_rng(5).normal(-1.0, 0.3, size=(3, 2))

        for A, alpha in [(1, 1E-10), (2, 1E-12)]:
            beta_0 = sp.special.logit((A + 0.5) / 3) - eta.mean()
            beta_lb, beta_ub = pb_pivot_ci(jnp.asarray(eta), A, 2, alpha)
            expected_lb, expected_ub = averaged_tail_confidence_interval_reference(eta, A, alpha)

            outside = [(float(got), expected) for got, expected in [(beta_lb, expected_lb), (beta_ub, expected_ub)] if np.isfinite(expected) and abs(expected - beta_0) > 10]
            self.assertTrue(outside, msg=f'No bound lies outside the initial bracket for A={A}')

            for got, expected in outside:
                self.assertAlmostEqual(got, expected, delta=1E-3 * abs(expected) + 1E-3, msg=f'A bound outside the initial bracket was not found for A={A}')

    def test_is_one_sided_at_the_edges(self):

        eta = jnp.asarray(np.random.default_rng(4).normal(0.0, 1.0, size=(3, 8)))

        beta_lb, beta_ub = pb_pivot_ci(eta, 0, 8, 0.05)
        self.assertEqual(float(beta_lb), -np.inf, msg='The lower bound should be infinite with no cases')
        self.assertTrue(np.isfinite(float(beta_ub)), msg='The upper bound should be finite with no cases')

        beta_lb, beta_ub = pb_pivot_ci(eta, 8, 8, 0.05)
        self.assertTrue(np.isfinite(float(beta_lb)), msg='The lower bound should be finite when every carrier is a case')
        self.assertEqual(float(beta_ub), np.inf, msg='The upper bound should be infinite when every carrier is a case')

    def test_under_vmap(self):

        rng = np.random.default_rng(5)
        eta = jnp.asarray(rng.normal(-1.0, 0.5, size=(3, 4, 10)))
        A = jnp.array([0, 3, 6])
        R = jnp.array([10, 8, 10])

        beta_lb, beta_ub = jax.vmap(pb_pivot_ci, in_axes=(0, 0, 0, None))(eta, A, R, 0.05)

        for i in range(3):
            expected = pb_pivot_ci(eta[i], int(A[i]), int(R[i]), 0.05)
            for got, want in zip([beta_lb[i], beta_ub[i]], expected):
                self.assertAlmostEqual(float(got), float(want), places=6, msg='The bounds changed under vmap')


class TestNdtriLog(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        # Log probabilities spanning the representable range and far past the point where
        # the probability itself underflows, which is at about -745. The largest of them
        # sits just below log(1/2), which is the top of the domain
        cls.log_p = -np.concatenate((
            np.logspace(np.log10(0.7), 2.8, 60),
            np.logspace(2.9, 6, 60)
        ))

    def test_matches_scipy(self):

        z = np.asarray(_ndtri_log(jnp.array(self.log_p)))
        expected = sp.special.ndtri_exp(self.log_p)

        self.assertTrue(np.all(np.isfinite(z)), msg='Quantiles are not finite')
        self.assertTrue(np.allclose(z, expected, rtol=1E-9), msg='Quantiles disagree with `scipy`')

    def test_inverts_the_log_cumulative_density(self):

        z = _ndtri_log(jnp.array(self.log_p))

        # The defining property, checked without reference to any other implementation
        self.assertTrue(np.allclose(jax.scipy.special.log_ndtr(z), self.log_p, rtol=1E-12), msg='Quantiles do not invert the log cumulative density')

    def test_is_monotone(self):

        z = np.asarray(_ndtri_log(jnp.array(np.sort(self.log_p))))

        self.assertTrue(np.all(np.diff(z) > 0), msg='Quantiles are not increasing in the log probability')
        self.assertTrue(np.all(z <= 0), msg='Quantiles of probabilities below one half should not be positive')

    def test_derivative_is_exact(self):

        # The derivative comes from the implicit function theorem rather than from
        # differentiating the iteration, so it should hold to machine precision
        for log_p in [-1E-3, -1.0, -50.0, -1E3, -1E5]:
            z = float(_ndtri_log(jnp.array(log_p)))
            expected = float(np.exp(log_p - sp.stats.norm.logpdf(z)))

            self.assertAlmostEqual(float(jax.grad(_ndtri_log)(log_p)) / expected, 1.0, places=10, msg='Derivative of the log quantile is incorrect')


class TestLatentBeta(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.omega = 0.1

        # A grid wide enough to cover what the priors are documented to use, and then some
        cls.beta_grid = jnp.linspace(-200.0, 200.0, 401)

    def test_null_effect_maps_to_zero(self):

        # A log-odds ratio of zero is no effect on either scale, whatever the prevalence
        for omega in [1E-6, 1E-4, 0.01, 0.1, 0.25, 0.4, 0.7]:
            beta_grid_latent, _ = latent_beta(jnp.array([0.0]), omega)
            self.assertAlmostEqual(float(beta_grid_latent[0]), 0.0, places=12, msg='A null log-odds ratio should map to a null latent effect')

    def test_shape(self):

        beta_grid_latent, log_inv_jac = latent_beta(self.beta_grid, self.omega)

        self.assertEqual(beta_grid_latent.shape, self.beta_grid.shape, msg='Latent effect sizes have the wrong dimensions')
        self.assertEqual(log_inv_jac.shape, self.beta_grid.shape, msg='Log inverse Jacobian has the wrong dimensions')

    def test_is_monotone(self):

        # The map is a composition of increasing functions, so it preserves the ordering
        # and the sign of an effect, over the whole real line rather than a window
        for omega in [1E-4, 0.01, 0.1, 0.4]:
            beta_grid_latent, _ = latent_beta(self.beta_grid, omega)

            self.assertTrue(np.all(np.isfinite(np.asarray(beta_grid_latent))), msg='Latent effect sizes are not finite')
            self.assertTrue(np.all(np.diff(np.asarray(beta_grid_latent)) > 0), msg='The map is not increasing')

    def test_matches_the_definition(self):

        for omega in [1E-4, 0.01, 0.1, 0.4]:
            beta_grid_latent, _ = latent_beta(self.beta_grid, omega)

            self.assertTrue(np.allclose(beta_grid_latent, latent_beta_reference(self.beta_grid, omega), atol=1E-8), msg='Latent effect sizes do not match the definition of the map')

    def test_sign_is_preserved(self):

        beta_grid_latent, _ = latent_beta(self.beta_grid, self.omega)

        beta_grid = np.asarray(self.beta_grid)
        beta_grid_latent = np.asarray(beta_grid_latent)

        self.assertTrue(np.all(beta_grid_latent[beta_grid > 0] > 0), msg='A positive log-odds ratio should map to a positive latent effect')
        self.assertTrue(np.all(beta_grid_latent[beta_grid < 0] < 0), msg='A negative log-odds ratio should map to a negative latent effect')

    def test_log_inverse_jacobian(self):

        _, log_inv_jac = latent_beta(self.beta_grid, self.omega)

        # The Jacobian has to agree with the derivative of the map it belongs to
        h = 1E-4
        forward, _ = latent_beta(self.beta_grid + h, self.omega)
        backward, _ = latent_beta(self.beta_grid - h, self.omega)
        derivative = (np.asarray(forward) - np.asarray(backward)) / (2 * h)

        self.assertTrue(np.allclose(np.exp(np.asarray(log_inv_jac)), derivative, rtol=1E-6), msg='Log inverse Jacobian is not the derivative of the map')

    def test_is_differentiable(self):

        gradient = jax.vmap(jax.grad(lambda beta: latent_beta(jnp.array([beta]), self.omega)[0][0]))(self.beta_grid)

        _, log_inv_jac = latent_beta(self.beta_grid, self.omega)

        # Differentiating the map has to give back the Jacobian it reports, everywhere on
        # the grid rather than only where the logistic term is well conditioned
        self.assertTrue(np.all(np.isfinite(np.asarray(gradient))), msg='Derivatives of the map are not finite')
        self.assertTrue(np.allclose(gradient, np.exp(np.asarray(log_inv_jac)), rtol=1E-10), msg='Derivatives of the map disagree with the reported Jacobian')

    def test_is_differentiable_in_the_prevalence(self):

        gradient = jax.grad(lambda omega: latent_beta(jnp.array([1.0]), omega)[0][0])(self.omega)

        self.assertTrue(np.isfinite(float(gradient)), msg='Derivative with respect to the prevalence is not finite')

    def test_under_jit(self):

        jitted = jax.jit(lambda beta_grid: latent_beta(beta_grid, self.omega))

        beta_grid_latent, log_inv_jac = latent_beta(self.beta_grid, self.omega)
        jitted_latent, jitted_jac = jitted(self.beta_grid)

        self.assertTrue(np.allclose(jitted_latent, beta_grid_latent), msg='Evaluating inside jit changed the latent effect sizes')
        self.assertTrue(np.allclose(jitted_jac, log_inv_jac), msg='Evaluating inside jit changed the Jacobian')


class TestLogResponsibilities(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        # Three markers against a null component and two alternatives, with the evidence
        # ordered so that the first marker looks null and the last looks non-null
        cls.log_g = jnp.array([
            [0.0, -3.0, -4.0],
            [-1.0, -1.0, -2.0],
            [-6.0, 0.0, -0.5]
        ])
        cls.log_pi = jnp.log(jnp.array([0.8, 0.15, 0.05]))

    def responsibilities(self, use_pi_0_hat):

        return np.asarray(jnp.exp(log_responsibilities(self.log_g, self.log_pi, use_pi_0_hat=use_pi_0_hat)))

    def test_shape(self):

        self.assertEqual(self.responsibilities(True).shape, self.log_g.shape, msg='The responsibilities have the wrong dimensions')

    def test_matches_the_fitted_mixture(self):

        weighted = np.exp(np.asarray(self.log_pi)) * np.exp(np.asarray(self.log_g))
        expected = weighted / weighted.sum(axis=1, keepdims=True)

        self.assertTrue(np.allclose(self.responsibilities(True), expected), msg='The responsibilities do not match the fitted mixture')

    def test_rows_sum_to_one(self):

        for use_pi_0_hat in [True, False]:
            pi_tilde = self.responsibilities(use_pi_0_hat)
            self.assertTrue(np.allclose(pi_tilde.sum(axis=1), 1.0), msg='The responsibilities of a marker should sum to one')
            self.assertTrue(np.all(pi_tilde >= 0.0), msg='The responsibilities should be non-negative')

    def test_conservative_null_matches_the_bound(self):

        weighted = np.exp(np.asarray(self.log_pi)) * np.exp(np.asarray(self.log_g))
        expected = np.minimum(np.exp(np.asarray(self.log_g))[:, 0] / weighted.sum(axis=1), 1.0)

        self.assertTrue(np.allclose(self.responsibilities(False)[:, 0], expected, atol=1E-6), msg='The null responsibility does not match the bound at one')

    def test_conservative_null_is_never_smaller(self):

        conservative = self.responsibilities(False)[:, 0]
        fitted = self.responsibilities(True)[:, 0]

        self.assertTrue(np.all(conservative >= fitted - 1E-6), msg='The bounded null responsibility should never fall below the fitted one')
        self.assertGreater(float((conservative - fitted).max()), 0.0, msg='The bound should raise the null responsibility of at least one marker')

    def test_conservative_keeps_the_relative_weight_of_the_alternatives(self):

        conservative = self.responsibilities(False)
        fitted = self.responsibilities(True)

        # Only the null responsibility is bounded, so the alternatives keep their fitted
        # proportions and are rescaled by whatever mass is left over
        expected = fitted[:, 1:] / fitted[:, 1:].sum(axis=1, keepdims=True)
        observed = conservative[:, 1:] / conservative[:, 1:].sum(axis=1, keepdims=True)

        self.assertTrue(np.allclose(observed, expected, atol=1E-5), msg='The bound should not reweight the alternative components')

    def test_is_invariant_to_a_shift_of_the_evidence(self):

        shift = jnp.array([[3.0], [-7.0], [11.0]])

        for use_pi_0_hat in [True, False]:
            shifted = np.asarray(jnp.exp(log_responsibilities(self.log_g + shift, self.log_pi, use_pi_0_hat=use_pi_0_hat)))
            self.assertTrue(np.allclose(shifted, self.responsibilities(use_pi_0_hat), atol=1E-6), msg='The responsibilities should not depend on a per-marker shift')

    def test_a_saturated_null_leaves_the_alternatives_finite(self):

        # The null carries the whole posterior once its evidence dominates the marginal,
        # and the alternatives still have to be finite for the summaries downstream
        log_g = jnp.array([[0.0, -50.0, -60.0]])

        pi_tilde = log_responsibilities(log_g, self.log_pi)

        self.assertTrue(np.all(np.isfinite(np.asarray(pi_tilde))), msg='A saturated null should leave finite log responsibilities')
        self.assertAlmostEqual(float(jnp.exp(pi_tilde[0, 0])), 1.0, places=6, msg='A dominant null should carry the whole posterior')

    def test_a_zero_weight_component_stays_at_zero(self):

        log_pi = jnp.log(jnp.array([0.8, 0.2, 0.0]))

        for use_pi_0_hat in [True, False]:
            pi_tilde = np.asarray(jnp.exp(log_responsibilities(self.log_g, log_pi, use_pi_0_hat=use_pi_0_hat)))
            self.assertTrue(np.allclose(pi_tilde[:, 2], 0.0), msg='A component of weight zero should carry no responsibility')
            self.assertTrue(np.allclose(pi_tilde.sum(axis=1), 1.0), msg='The responsibilities of a marker should sum to one')

    def test_under_jit(self):

        jitted = jax.jit(log_responsibilities, static_argnums=2)

        for use_pi_0_hat in [True, False]:
            pi_tilde = np.asarray(jnp.exp(jitted(self.log_g, self.log_pi, use_pi_0_hat)))
            self.assertTrue(np.allclose(pi_tilde, self.responsibilities(use_pi_0_hat)), msg='Evaluating inside jit changed the responsibilities')


class TestPosteriorSummaries(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.ci_grid = np.linspace(-20.0, 20.0, 4001)
        cls.ci_grid_delta = cls.ci_grid[1] - cls.ci_grid[0]

        # A batch of normal posteriors, whose summaries are known in closed form
        cls.mu = np.array([0.0, 1.5, -2.0])
        cls.sigma = np.array([1.0, 0.5, 2.0])
        cls.log_ecdf = jnp.array(sp.stats.norm.logcdf((cls.ci_grid[None, :] - cls.mu[:, None]) / cls.sigma[:, None]))

    def summaries(self, ci_coverage):

        return posterior_summaries(self.log_ecdf, jnp.array(self.ci_grid), self.ci_grid_delta, ci_coverage)

    def test_shape(self):

        ci_lb, ci_ub, lfdr, lfsr = self.summaries(0.95)

        for summary in [ci_lb, ci_ub, lfdr, lfsr]:
            self.assertEqual(summary.shape, self.mu.shape, msg='Posterior summaries have the wrong dimensions')

    def test_credible_interval(self):

        ci_lb, ci_ub, _, _ = self.summaries(0.95)

        quantile = sp.stats.norm.ppf(0.975)

        self.assertTrue(np.allclose(ci_lb, self.mu - quantile * self.sigma, atol=1E-4), msg='Lower credible interval bound is incorrect')
        self.assertTrue(np.allclose(ci_ub, self.mu + quantile * self.sigma, atol=1E-4), msg='Upper credible interval bound is incorrect')

    def test_credible_interval_coverage(self):

        ci_lb, ci_ub, _, _ = self.summaries(0.5)

        quantile = sp.stats.norm.ppf(0.75)

        self.assertTrue(np.allclose(ci_lb, self.mu - quantile * self.sigma, atol=1E-4), msg='Lower credible interval bound is incorrect at 50% coverage')
        self.assertTrue(np.allclose(ci_ub, self.mu + quantile * self.sigma, atol=1E-4), msg='Upper credible interval bound is incorrect at 50% coverage')

    def test_credible_interval_widens_with_coverage(self):

        narrow_lb, narrow_ub, _, _ = self.summaries(0.5)
        wide_lb, wide_ub, _, _ = self.summaries(0.99)

        self.assertTrue(np.all(np.asarray(wide_lb) < np.asarray(narrow_lb)), msg='Wider coverage should lower the lower bound')
        self.assertTrue(np.all(np.asarray(wide_ub) > np.asarray(narrow_ub)), msg='Wider coverage should raise the upper bound')

    def test_local_false_discovery_rate_matches_the_cell_around_zero(self):

        _, _, lfdr, _ = self.summaries(0.95)

        # The rate is the mass at zero, which for a continuous posterior is only the mass
        # of the single grid cell that straddles it
        below = np.searchsorted(self.ci_grid, 0.0, side='left')

        expected = (
            sp.stats.norm.cdf((self.ci_grid[below] - self.mu) / self.sigma)
            - sp.stats.norm.cdf((self.ci_grid[below - 1] - self.mu) / self.sigma)
        )

        self.assertTrue(np.allclose(lfdr, expected), msg='The local false discovery rate is incorrect')
        self.assertTrue(np.all(np.asarray(lfdr) <= self.ci_grid_delta), msg='A continuous posterior should carry no more than one cell of mass at zero')

    def test_local_false_sign_rate_matches_the_normal_tails(self):

        _, _, _, lfsr = self.summaries(0.95)

        # The mass on either side of zero is read off the grid, so each is the posterior
        # mass on one side up to the resolution of a single grid cell
        below = np.searchsorted(self.ci_grid, 0.0, side='left')

        np_d = sp.stats.norm.cdf((self.ci_grid[below] - self.mu) / self.sigma)
        nn_d = 1 - sp.stats.norm.cdf((self.ci_grid[below - 1] - self.mu) / self.sigma)

        self.assertTrue(np.allclose(lfsr, np.minimum(np_d, nn_d)), msg='The local false sign rate is incorrect')
        self.assertTrue(np.all(np.asarray(lfsr) >= 0) and np.all(np.asarray(lfsr) <= 1), msg='The local false sign rate is not a probability')

    def test_local_false_sign_rate(self):

        _, _, _, lfsr = self.summaries(0.95)

        # The rate is the smaller of the mass on either side of zero, so a posterior
        # centered on zero is the least certain about the sign
        lfsr = np.asarray(lfsr)

        self.assertTrue(np.all(lfsr <= 0.5 + self.ci_grid_delta), msg='The local false sign rate should not exceed one half')
        self.assertAlmostEqual(lfsr[0], 0.5, delta=1E-2, msg='A posterior centered on zero should have an even chance of either sign')
        self.assertTrue(lfsr[1] < lfsr[0], msg='A posterior far from zero should be more certain of its sign')
        self.assertTrue(lfsr[2] < lfsr[0], msg='A posterior far from zero should be more certain of its sign')


class TestPosteriorFrame(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        generator = np.random.default_rng(42)

        cls.m = 50
        cls.post_means = generator.normal(0.0, 1.0, cls.m)
        cls.ci_lb = cls.post_means - 1.0
        cls.ci_ub = cls.post_means + 1.0
        cls.lfdr = generator.uniform(0.0, 1.0, cls.m)
        cls.lfsr = generator.uniform(0.0, 0.5, cls.m)

    def frame(self, lfdr=True):

        return posterior_frame(
            self.post_means, self.ci_lb, self.ci_ub,
            self.lfdr if lfdr else None, self.lfsr
        )

    @staticmethod
    def cumulative_mean(rates):

        # The value of each marker is the mean of the rates up to and including it, once
        # the markers are ranked by that rate, mapped back to the original order
        order = np.argsort(rates, kind='stable')
        ranked = np.cumsum(rates[order]) / (np.arange(rates.shape[0]) + 1)

        values = np.empty_like(ranked)
        values[order] = ranked

        return values

    def test_columns(self):

        self.assertEqual(
            self.frame().columns.tolist(),
            ['beta_pm', 'beta_ci_lb', 'beta_ci_ub', 'beta_lfdr', 'beta_lfsr', 'beta_q', 'beta_s'],
            msg='The frame has the wrong columns'
        )

    def test_columns_without_a_null_component(self):

        self.assertEqual(
            self.frame(lfdr=False).columns.tolist(),
            ['beta_pm', 'beta_ci_lb', 'beta_ci_ub', 'beta_lfsr', 'beta_s'],
            msg='A prior with no null component should have no lfdr and no q-value columns'
        )

    def test_shape(self):

        self.assertEqual(self.frame().shape[0], self.m, msg='The frame has one row per marker')

    def test_rows_follow_the_markers(self):

        results = self.frame()

        # Every column has to stay attached to the marker it came from, since the caller
        # lines the frame up against its own table of markers by position
        np.testing.assert_allclose(results.beta_pm.values, self.post_means, err_msg='Posterior means are out of order')
        np.testing.assert_allclose(results.beta_ci_lb.values, self.ci_lb, err_msg='Lower bounds are out of order')
        np.testing.assert_allclose(results.beta_ci_ub.values, self.ci_ub, err_msg='Upper bounds are out of order')
        np.testing.assert_allclose(results.beta_lfdr.values, self.lfdr, err_msg='Local false discovery rates are out of order')
        np.testing.assert_allclose(results.beta_lfsr.values, self.lfsr, err_msg='Local false sign rates are out of order')

    def test_index_is_the_marker_order(self):

        np.testing.assert_array_equal(
            self.frame().index.values, np.arange(self.m),
            err_msg='The index should be the position of each marker'
        )

    def test_q_value(self):

        np.testing.assert_allclose(
            self.frame().beta_q.values, self.cumulative_mean(self.lfdr),
            err_msg='The q-value is not the cumulative mean of the local false discovery rates'
        )

    def test_s_value(self):

        np.testing.assert_allclose(
            self.frame().beta_s.values, self.cumulative_mean(self.lfsr),
            err_msg='The s-value is not the cumulative mean of the local false sign rates'
        )

    def test_s_value_does_not_depend_on_the_null_component(self):

        # The s-values are ranked by the sign rates alone, so adding discovery rates to
        # the frame must not disturb them
        np.testing.assert_allclose(
            self.frame(lfdr=False).beta_s.values, self.frame().beta_s.values,
            err_msg='The s-values should not depend on whether lfdr is given'
        )

    def test_q_value_is_monotone_in_the_local_false_discovery_rate(self):

        ranked = self.frame().sort_values('beta_lfdr')

        self.assertTrue(np.all(np.diff(ranked.beta_q.values) >= 0.0), msg='The q-value should rise with the local false discovery rate')

    def test_s_value_is_monotone_in_the_local_false_sign_rate(self):

        ranked = self.frame().sort_values('beta_lfsr')

        self.assertTrue(np.all(np.diff(ranked.beta_s.values) >= 0.0), msg='The s-value should rise with the local false sign rate')

    def test_q_value_and_s_value_do_not_exceed_their_rates(self):

        results = self.frame()

        # A cumulative mean of a ranked sequence never exceeds its last term
        self.assertTrue(np.all(results.beta_q.values <= results.beta_lfdr.values + 1E-12), msg='The q-value should not exceed the local false discovery rate')
        self.assertTrue(np.all(results.beta_s.values <= results.beta_lfsr.values + 1E-12), msg='The s-value should not exceed the local false sign rate')

    def test_ties_are_ranked_stably(self):

        # Tied rates leave the ranking ambiguous, and the cumulative mean of a tied block
        # still has to be computed over the whole block
        rates = np.array([0.4, 0.1, 0.4, 0.1])
        results = posterior_frame(rates, rates, rates, rates, rates)

        np.testing.assert_allclose(
            results.beta_q.values, self.cumulative_mean(rates),
            err_msg='Tied rates are not ranked stably'
        )

    def test_single_marker(self):

        results = posterior_frame(
            self.post_means[:1], self.ci_lb[:1], self.ci_ub[:1], self.lfdr[:1], self.lfsr[:1]
        )

        self.assertEqual(results.shape[0], 1, msg='A single marker should give a single row')
        self.assertAlmostEqual(results.beta_q.iloc[0], self.lfdr[0], msg='The q-value of a lone marker is its own rate')
        self.assertAlmostEqual(results.beta_s.iloc[0], self.lfsr[0], msg='The s-value of a lone marker is its own rate')


if __name__ == '__main__':

    unittest.main()
