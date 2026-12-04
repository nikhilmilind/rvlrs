r'''Fixtures shared by the test modules of `rvlrs.score`.

This is not a test module itself. `tests.test_score_eb` covers fitting each study, and
`tests.test_score_rvlrs` covers the likelihoods built from the fitted studies, and both
draw their simulated data, reference p-values, and fitted objects from here.
'''

import os
import shutil
import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import scipy as sp

import rvlrs.covariates as cov
from rvlrs import ScoreEB, ScoreRVLRS, ScoreSumStats
from rvlrs.simulation import Simulation

N = 20_000
M = 200
P = 20
PREVALENCE = 0.1
MAX_MAC = 40
INF_MAC = 30

# Every module that simulates writes under here, each into a directory of its own
TEST_DATA_DIR = Path('data/test')

# Short chains and loose tolerances, so that fit_eb converges quickly
FAST_EB_OPTIONS = cov.EBOptions(
    hmc_options=cov.HMCOptions(num_warmup=20, num_samples=10),
    check_convergence_options=cov.CheckConvergenceOptions(window=2, min_consecutive=1, tol_mu=1E9, tol_upsilon=1E9)
)


def simulate_sum_stats(output_prefix):

    r'''Simulates genotypes and phenotypes, runs `regenie` on them, and imports the output.

    Args:
        output_prefix (pathlib.Path): Where the simulated files are written. Use a
            directory no other module writes to, since `remove_simulation` deletes it.

    Returns:
        sum_stats (ScoreSumStats): The corrected summary statistics of the simulation.
    '''

    simulation = Simulation(N, M, P, PREVALENCE, max_R=MAX_MAC, seed=42)
    simulation.simulate(output_prefix, regenie=True, verbose=False)

    simulation.simulate_regenie(
        output_prefix, output_prefix,
        output_prefix.with_suffix('.pheno'),
        output_prefix.with_suffix('.covar'),
        verbose=False
    )

    # The importer reverts Firth correction, so it returns the raw and corrected
    # statistics. The simulated output is never Firth corrected, so the two are the same
    _, sum_stats = ScoreSumStats.from_regenie_output(
        output_prefix.with_suffix('.pheno1.regenie.gz'), verbose=False
    )

    return sum_stats


def remove_simulation(output_prefix):

    r'''Removes the directory `simulate_sum_stats` wrote to, and the shared one if it is empty.'''

    if os.path.isdir(output_prefix.parent):
        shutil.rmtree(output_prefix.parent)

    # Another module may still be writing its own simulation here
    if os.path.isdir(TEST_DATA_DIR) and not os.listdir(TEST_DATA_DIR):
        os.rmdir(TEST_DATA_DIR)


def mid_p_value_reference(pmf, A):

    r'''The two-sided mid-p-value of an observed count, from its null PMF, as the reference.'''

    tie = np.abs(pmf - pmf[A]) <= pmf[A] * 1E-7
    less = (pmf < pmf[A]) & ~tie

    return pmf[less].sum() + 0.5 * pmf[tie].sum()


def exact_p_value_reference(pmf, A):

    r'''The two-sided p-value of an observed count, from its null PMF, as twice the smaller tail.'''

    return min(1.0, 2 * min(pmf[:A + 1].sum(), pmf[A:].sum()))


def confidence_interval_reference(tails, A, R, centre, alpha=0.05):

    r'''The confidence interval of the log odds ratio, by root-finding on the tails with `scipy`.

    `tails` maps a log odds ratio to the probabilities of at most and of at least `A` cases.
    '''

    lower = -np.inf if A == 0 else sp.optimize.brentq(lambda beta: tails(beta)[1] - alpha / 2, centre - 30, centre + 30, xtol=1E-10)
    upper = np.inf if A == R else sp.optimize.brentq(lambda beta: tails(beta)[0] - alpha / 2, centre - 30, centre + 30, xtol=1E-10)

    return lower, upper


def feasibility_eb(n_genes=4, run_fit_contingency_counts=True, drop_infeasible=False, report_A=True):

    r'''A study with one gene whose summary statistics the EB likelihood cannot represent.

    The gene is a real one, from a glaucoma scan on an `M2.0.01` mask, whose information
    is 1.8 times the largest value any assignment of covariate values could produce. The
    global parameters are set by hand, so the prior can be fit straight away.

    Returns:
        eb (ScoreEB): The EB object of the study, with no prior fit.
        sum_stats (ScoreSumStats): Its summary statistics.
    '''

    marker = np.array(['INFEASIBLE', 'GENE1', 'GENE2', 'GENE3'])[:n_genes]
    beta_hat = np.array([0.514539, 0.1, -0.2, 0.3])[:n_genes]
    se_hat = np.array([0.221058, 0.9, 1.1, 0.8])[:n_genes]
    R = np.array([256, 20, 24, 18])[:n_genes]
    A = np.array([22, 2, 1, 3])[:n_genes]

    chrom = np.array(['1', '2', '3', '4'])[:n_genes]

    if drop_infeasible:
        keep = marker != 'INFEASIBLE'
        marker, beta_hat, se_hat, R, chrom, A = (
            x[keep] for x in (marker, beta_hat, se_hat, R, chrom, A)
        )

    sum_stats = ScoreSumStats(marker, chrom, beta_hat, se_hat, R, n=532_708, A=(A if report_A else None), verbose=False)
    sum_stats.omega_hat = jnp.asarray(19_630 / 532_708)
    sum_stats.sigma2_eta_hat = jnp.asarray(0.1)

    if run_fit_contingency_counts:
        sum_stats.fit_contingency_counts(verbose=False)

    return ScoreEB(sum_stats), sum_stats


def x_chromosome_eb(chrom=('X', '1', '2', '3'), run_fit_contingency_counts=True, report_A=True):

    r'''A study whose first gene, `XGENE`, is on the chromosome given first in `chrom`.

    Every gene is otherwise one the EB likelihood can represent, so the only exclusion is
    the chromosome. The global parameters are set by hand.

    Returns:
        eb (ScoreEB): The EB object of the study, with no prior fit.
        sum_stats (ScoreSumStats): Its summary statistics.
    '''

    marker = np.array(['XGENE', 'GENE1', 'GENE2', 'GENE3'])
    beta_hat = np.array([0.15, 0.1, -0.2, 0.3])
    se_hat = np.array([0.9, 0.9, 1.1, 0.8])
    R = np.array([20, 20, 24, 18])
    A = np.array([2, 2, 1, 3])

    sum_stats = ScoreSumStats(marker, np.array(chrom), beta_hat, se_hat, R, n=532_708, A=(A if report_A else None), verbose=False)
    sum_stats.omega_hat = jnp.asarray(19_630 / 532_708)
    sum_stats.sigma2_eta_hat = jnp.asarray(0.1)

    if run_fit_contingency_counts:
        sum_stats.fit_contingency_counts(verbose=False)

    return ScoreEB(sum_stats), sum_stats


class ScoreTestCase(unittest.TestCase):

    r'''Helpers for building objects at each stage of the fit.'''

    @staticmethod
    def unfitted_copy(sum_stats):

        r'''A copy of the summary statistics with nothing fitted on it.

        The global parameters and the contingency counts live on the summary statistics,
        so a test that fits them would otherwise leak that state into every other test
        that shares the fixture.
        '''

        return ScoreSumStats(
            sum_stats.marker, sum_stats.chrom, sum_stats.beta_hat, sum_stats.se_hat,
            sum_stats.R, sum_stats.n, A=sum_stats.A, firth=sum_stats.firth, verbose=False
        )

    @staticmethod
    def copy_without_contingency_counts(sum_stats):

        r'''A copy of the summary statistics with the contingency counts dropped.

        The fixture is imported from `regenie` output that carries them, which is the path
        that skips the mixture. Dropping them is what puts the mixture back in play.
        '''

        return ScoreSumStats(
            sum_stats.marker, sum_stats.chrom, sum_stats.beta_hat, sum_stats.se_hat,
            sum_stats.R, sum_stats.n, A=None, firth=sum_stats.firth, verbose=False
        )

    @classmethod
    def fitted_globals(cls, sum_stats, inf_R=INF_MAC):

        r'''An EB object on an unfitted copy of the summary statistics, with the global parameters fit.

        Returns:
            eb (ScoreEB): The EB object, with no prior fit. Its summary statistics carry
                the global parameters and the reported contingency counts, but not the
                mean covariate values.
            valid (bool): Whether the method of moments estimates are valid.
        '''

        sum_stats = cls.unfitted_copy(sum_stats)
        valid = sum_stats.fit_global_params(inf_R=inf_R, verbose=False)

        return ScoreEB(sum_stats), valid

    @staticmethod
    def single_study_rvlrs(sum_stats, omega_hat=PREVALENCE, sigma2_eta_hat=0.1):

        r'''A single-study likelihood on the simple prior.

        The contingency counts are recovered if they are missing, and the global
        parameters are set to `omega_hat` and `sigma2_eta_hat` only if they are missing.
        The zeroth-order and RSS curves read neither, so the defaults suit any test of
        those. They are only there so the simple prior that `ScoreRVLRS` requires can be
        fit.

        Returns:
            rvlrs (ScoreRVLRS): The likelihood. Its one `ScoreEB` is `rvlrs.ebs[0]`.
        '''

        if sum_stats.A is None or sum_stats.eta_bar_hat is None:
            sum_stats.fit_contingency_counts(verbose=False)

        if sum_stats.omega_hat is None:
            sum_stats.omega_hat = jnp.asarray(omega_hat)

        if sum_stats.sigma2_eta_hat is None:
            sum_stats.sigma2_eta_hat = jnp.asarray(sigma2_eta_hat)

        eb = ScoreEB(sum_stats)
        eb.fit_simple_eb(verbose=False)

        return ScoreRVLRS(eb, verbose=False)

    @classmethod
    def fitted_eb(cls, sum_stats, options=FAST_EB_OPTIONS):

        r'''A subsample of 40 genes with the full prior fit by `fit_eb`.

        Sampling the covariate values of every carrier of every gene is far more expensive
        than the closed-form curve, hence the subsample. The global parameters are fit on
        every MAC of the subsample.

        Returns:
            eb (ScoreEB): The EB object, with the prior saved if the fit converged.
            fit (tuple): What `fit_eb` returned, the convergence flag and the histories of
                the location and of the mixture weights.
        '''

        eb, _ = cls.fitted_globals(sum_stats.sample(jax.random.PRNGKey(0), 40), inf_R=MAX_MAC)
        eb.sum_stats.fit_contingency_counts(verbose=False)

        fit = eb.fit_eb(jax.random.PRNGKey(1), batch_size=20, max_epochs=3, options=options, verbose=False)

        return eb, fit

