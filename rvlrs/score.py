r'''Tools to estimate the APLL from score summary statistics.

Provides three classes. `ScoreEB` can be used to fit the EB prior, using either a simple
approximation or a flexible distribution. `ScoreRVLRS` reconstructs either the
zeroth-order or the EB APLL, for one or multiple studies. `ScoreGMM` is an optional
alternative for estimating the global parameters by a Gaussian mixture that does not
use the contingency counts.

Each study is fit in three stages before it is passed to `ScoreRVLRS`:

1. The local parameters, the contingency count $A$ and the mean covariate value
   $\bar{\eta}$ of the carriers, are recovered per gene by
   `sum_stats.ScoreSumStats.fit_contingency_counts`, and are stored in the summary
   statistics as `sum_stats.A` and `sum_stats.eta_bar_hat`. These are all that
   `ScoreRVLRS.log_likelihood_zero` requires for the zeroth-order APLL.
2. The global parameters, the prevalence $\omega$ and the covariate value variance
   $\sigma^2_\eta$, are shared across every gene and are estimated from the autosomes by
   `sum_stats.ScoreSumStats.fit_global_params`. `ScoreGMM` fits a Gaussian mixture
   instead, which is only recommended if the estimates of $A$ are suspect. The estimates
   are stored in the summary statistics, as `sum_stats.omega_hat` and
   `sum_stats.sigma2_eta_hat`. Assign them there directly if they are already known.
3. A prior on the per-carrier covariate values is fit by a `ScoreEB` built on the
   summary statistics. `ScoreEB.fit_simple_eb` sets a normal prior in closed form, which
   is fast and suits a quick analysis. `ScoreEB.fit_eb` fits a flexible distribution by expectation
   maximization. 

Evaluating either log-likelihood on a grid and interpolating it with the `interp` module
is usually worthwhile, because downstream prior fitting evaluates it many times.

Examples:
    Fit one study through all three stages, and evaluate the zeroth-order APLL:

    ```py
    _, sum_stats = ScoreSumStats.from_regenie_output('data/pheno1.regenie.gz')
    sum_stats.fit_contingency_counts()
    assert sum_stats.fit_global_params()

    eb = ScoreEB(sum_stats)
    eb.fit_simple_eb()

    rvlrs = ScoreRVLRS(eb)

    beta_grid = jnp.linspace(-5, 5, 1001)
    log_lik = rvlrs.log_likelihood_zero(beta_grid)
    ```

    The same call also tests $\beta = 0$ and generates confidence intervals for $\beta$
    for each gene when asked:

    ```py
    log_lik, (log_p, log_mid_p, beta_lb, beta_ub) = rvlrs.log_likelihood_zero(
        beta_grid, inference=True
    )
    ```

    If you suspect a complicated distribution of covariate values, fit the full prior 
    instead of the simple one. The EB APLL always returns the same four per-gene results 
    in addition to the curve:

    ```py
    eb.fit_eb(jax.random.PRNGKey(0))
    log_lik, log_p, log_mid_p, beta_lb, beta_ub, summary = rvlrs.log_likelihood_eb(
        jax.random.PRNGKey(1), beta_grid
    )
    ```

    Several studies are combined by passing one fitted `ScoreEB` per study. A gene
    reported by more than one of them gets a single curve over all of them:

    ```py
    rvlrs = ScoreRVLRS(eb_cohort_a, eb_cohort_b)
    log_lik = rvlrs.log_likelihood_zero(beta_grid)
    ```

    The global parameter estimates are written in `sum_stats` as `omega_hat` and
    `sigma2_eta_hat`. `ScoreEB` reads them from there when its prior
    is fit.

    If the contingency counts are suspect, fit the Gaussian mixture instead of the method
    of moments. Start it at the prevalence in the sample:

    ```py
    gmm = ScoreGMM(sum_stats, inf_R=200)
    assert gmm.fit(init_omega=0.01, init_sigma2_eta=0.1)
    ```
'''

import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
import optimistix as optx
import pandas as pd
import scipy as sp
from tqdm import tqdm

from . import covariates as cov
from .sum_stats import _NO_GLOBAL_PARAM_MARKERS, X_CHROMOSOME
from .util import (
    b_pivot_ci,
    log_mid_p_value,
    log_p_value,
    log_poisson_binomial_pmf,
    pb_pivot_ci,
)

_DEFAULT_EB_OPTIONS = cov.EBOptions()
_DEFAULT_HMC_OPTIONS = cov.HMCOptions()


class ScoreEB:

    r'''The empirical Bayes (EB) prior on the covariate values of one study.

    Fits the prior on the per-carrier covariate values that `ScoreRVLRS.log_likelihood_eb`
    samples from. Build one per study and pass them to `ScoreRVLRS`, which evaluates every
    log-likelihood.

    Two priors are available. `fit_simple_eb` sets a single normal prior in closed form
    from the global parameters, which is fast. `fit_eb` fits a mixture of normals by 
    expectation maximization, and should be used if a complicated distribution of coviarate
    values is suspected. Either needs the global parameters from
    `sum_stats.ScoreSumStats.fit_global_params` (or `ScoreGMM`), and 
    `fit_eb` also needs the contingency counts from `sum_stats.ScoreSumStats.fit_contingency_counts`.

    Attributes:
        sum_stats (ScoreSumStats): The summary statistics of the study. These carry the
            prevalence, the covariate value variance, the contingency counts, and the
            mean covariate values that the prior is fit from.
        min_R (int): The minimum MAC across the markers.
        max_R (int): The maximum MAC across the markers.
        sigma_grid (jax.numpy.array): The grid of scales of the covariate value prior.
            This is set by `fit_eb` and by `fit_simple_eb`.
        eta_prior_hat (covariates.Parameters): The fitted prior on the covariate values.
            This is set by `fit_simple_eb`, and by `fit_eb` if it converges.
        eb_feasible (jax.numpy.array): Whether each gene takes part in the EB likelihood,
            of length `m`. This is set by `fit_eb` and by `fit_simple_eb`. A gene is
            marked `False` if it lies on the X chromosome, where the EB likelihood is
            misspecified, or if its summary statistics are ones no assignment of covariate
            values can reproduce. Either way its `ScoreRVLRS.log_likelihood_eb` curve is
            meaningless. See `fit_eb` for what to do about it.
    '''

    def __init__(self, sum_stats):

        r'''Initializes the EB object of one study.

        The parameters the prior needs are read from the summary statistics as they are
        needed, so they can be estimated before or after this object is built. Use
        `sum_stats.ScoreSumStats.fit_global_params` for the global parameters and
        `sum_stats.ScoreSumStats.fit_contingency_counts` for the local ones.

        Args:
            sum_stats (ScoreSumStats): The logistic regression summary statistics of the
                study.
        '''

        self.sum_stats = sum_stats

        self.min_R = self.sum_stats.R.min().item()
        self.max_R = self.sum_stats.R.max().item()

        self.sigma_grid = None
        self.eta_prior_hat = None
        self.eb_feasible = None

        self._eb_feasibility_checked = False

    def __repr__(self):

        r'''A summary of the study and which parameters have been fit.'''

        fit = []
        if self.sum_stats.omega_hat is not None:
            fit.append(f'omega_hat={self.sum_stats.omega_hat:.4g}')
        if self.sum_stats.sigma2_eta_hat is not None:
            fit.append(f'sigma2_eta_hat={self.sum_stats.sigma2_eta_hat:.4g}')
        fit.extend((
            f'local_params={self.sum_stats.eta_bar_hat is not None}',
            f'eb_params={self.eta_prior_hat is not None}'
        ))

        return (
            f'{type(self).__name__}(m={self.sum_stats.m}, '
            f'R=[{self.min_R}, {self.max_R}], ' + ', '.join(fit) + ')'
        )

    def log_density(self, S_grid, beta, R):
        
        r'''The log density based on the global parameter inference.

        This is the density the global parameters imply for the observed score of a
        single marker. It is the mixture of `ScoreGMM`, evaluated at the estimated
        prevalence and covariate value variance, so it requires `omega_hat` and
        `sigma2_eta_hat` to be set.

        Unlike the rest of this class, this is evaluated with `numpy` and `scipy` rather
        than `jax`, so it is not differentiable.

        Args:
            S_grid (numpy.array): Grid of observed values to evaluate the density at.
            beta (float): The log odds ratio of the marker.
            R (int): The MAC of the rare allele for the marker.

        Returns:
            log_density (numpy.array): The log density at each point of the grid.
        '''

        lik_pi = sp.stats.nchypergeom_fisher.logpmf(
            np.arange(0, R + 1),
            self.sum_stats.n, np.floor(self.sum_stats.n * self.sum_stats.omega_hat), R,
            np.exp(beta)
        )
        lik_pi = np.pad(lik_pi, (0, self.max_R - R), constant_values=(0, -np.inf))

        observable_acs = jnp.arange(0, self.max_R + 1)
        S_l = observable_acs - self.sum_stats.omega_hat * R
        S_l = jnp.where(observable_acs > R, -jnp.inf, S_l)

        P = R * self.sum_stats.omega_hat**2 * (1 - self.sum_stats.omega_hat)**2

        lik_norm = sp.stats.norm.logpdf(
            S_grid[:, None],
            loc=S_l[None, :],
            scale=np.sqrt(self.sum_stats.sigma2_eta_hat * P)
        )

        log_lik = sp.special.logsumexp(lik_pi + lik_norm, axis=-1)

        return log_lik

    def _check_eb_feasibility(self, verbose=True):

        r'''Records which genes the EB likelihood can represent.

        The covariate values of a gene are constrained to reproduce its score and its
        Fisher information,

        \[
            \sum_{i=1}^R \sigma ( \eta_i ) = A - S \,, \quad \sum_{i=1}^R \sigma ( \eta_i )
            \left[ 1 - \sigma ( \eta_i ) \right] = V \,,
        \]

        and the second sum is a sum of Bernoulli variances over the same carriers as the
        first, so it cannot exceed it. Nor can it exceed $( A - S ) [ 1 - ( A - S ) / R ]$,
        which is what it reaches when every covariate value is equal. A gene whose
        reported information is larger than that has no feasible covariate values at all,
        and no amount of sampling will find any.

        This happens when the reported standard error was computed under a genotype coding
        that the reconstruction does not assume, most often a burden score whose carriers
        hold more than one qualifying allele: the information then grows with
        $\sum_i x_i^2$ while the minor allele count only grows with $\sum_i x_i$.

        A gene whose reported information equals $( A - S ) [ 1 - ( A - S ) / R ]$, up to
        rounding error, is excluded too. Its only feasible covariate values are all equal,
        and the sampler cannot move from its starting point there. It still reports a
        finite likelihood, but its draws say nothing about the spread of the covariate
        values. Reverting the Firth correction produces such genes, since it assumes equal
        covariate values.

        Neither bound involves the prior, so this is settled before any sampling. Nothing
        downstream fails for such a gene, which is why it is reported here: the sampler
        still averages over something, and `ScoreRVLRS.log_likelihood_eb` returns a
        finite, smooth, plausible curve.

        Genes on the X chromosome are excluded here as well, by `_exclude_x_chromosome`,
        for a different reason: the EB likelihood is misspecified there rather than
        infeasible. Both exclusions land in the same attribute, since both leave a gene
        out of the EB fits.

        This sets the `eb_feasible` attribute.

        Args:
            verbose (bool): Report how many genes cannot be represented, and how many are
                on the X chromosome.

        Raises:
            RuntimeError: If the contingency counts have not been recovered, since $A$ is
                what the reported information is compared against.
        '''

        if self.sum_stats.A is None:
            raise RuntimeError('Run the sum_stats.fit_contingency_counts() function before checking which genes the EB likelihood can represent')

        A_minus_S = self.sum_stats.A - self.sum_stats.S
        V = self.sum_stats.V

        self._eb_feasibility_checked = True

        V_max = A_minus_S * (1 - A_minus_S / self.sum_stats.R)

        in_range = (A_minus_S > 0) & (A_minus_S < self.sum_stats.R)

        # Up to rounding error, either side of the bound
        on_bound = in_range & jnp.isclose(V, V_max, rtol=1E-8, atol=0.0)

        self.eb_feasible = in_range & (V < V_max) & ~on_bound

        n_on_bound = on_bound.sum().item()
        n_infeasible = (~self.eb_feasible).sum().item() - n_on_bound

        if n_infeasible > 0 and verbose:
            print(
                f'{n_infeasible} of {self.sum_stats.m} genes have summary statistics that no '
                'assignment of covariate values can reproduce. They are recorded in the eb_feasible attribute. '
                'Discard those curves, or substitute log_likelihood_zero for them.'
            )

        if n_on_bound > 0 and verbose:
            print(
                f'{n_on_bound} of {self.sum_stats.m} genes have a Fisher information on the bound, which '
                'only equal covariate values reproduce. They are recorded in the eb_feasible attribute. '
                'Substitute log_likelihood_zero for their curves.'
            )

        self._exclude_x_chromosome(verbose=verbose)

    def _exclude_x_chromosome(self, verbose=True):

        r'''Removes the X chromosome genes from the empirical Bayes fits.

        The EB likelihood gives every carrier of a gene its own covariate value and
        constrains those values to reproduce the reported score and Fisher information,
        both of which are computed from a minor allele count. On the autosomes a carrier
        contributes one or two alleles and the information per allele is the same for
        everyone. On the X chromosome it is not: hemizygous males carry a single allele and
        their liability enters the likelihood with a different weight than a heterozygous
        female's, so the count of alleles is no longer a count of exchangeable Bernoulli
        contributions. The constraint the sampler imposes is then the wrong constraint, and
        the resulting likelihood is misspecified rather than merely noisy.

        Nothing about that depends on the prior or on the data of a given gene, so the X
        chromosome is excluded outright: those genes take no part in `fit_simple_eb` or
        `fit_eb`, and their `ScoreRVLRS.log_likelihood_eb` curves should be discarded in
        favour of `ScoreRVLRS.log_likelihood_zero`, which summarizes the carriers of a gene
        with a single correction and so places no such constraint on them.

        This narrows the `eb_feasible` attribute, initializing it if it is not yet set.

        Args:
            verbose (bool): Report how many genes are excluded.
        '''

        on_x = jnp.array(self.sum_stats.chrom == X_CHROMOSOME)
        n_on_x = on_x.sum().item()

        if n_on_x == 0:
            return

        if self.eb_feasible is None:
            self.eb_feasible = jnp.ones(self.sum_stats.m, dtype=bool)

        if verbose:
            print(
                f'{n_on_x} of {self.sum_stats.m} genes are on the X chromosome, for which the EB '
                'likelihood is misspecified. They are excluded from the EB fit and recorded in '
                'the eb_feasible attribute. Substitute log_likelihood_zero for their curves.'
            )

        self.eb_feasible &= ~on_x

    def fit_simple_eb(self, verbose=True):

        r'''Fits a simple prior on the covariate values of the carriers.

        We assume that the prior distribution is a normal distribution with a mean at the
        logit-transformed prevalence $\mathrm{logit}(\omega)$, and a covariance given by $\sigma^2_\eta$.

        Genes on the X chromosome are excluded, since the EB likelihood is misspecified
        there (see `_exclude_x_chromosome`).

        This sets the `sigma_grid` and `eta_prior_hat` attributes. It also sets
        `eb_feasible`, which records the X chromosome genes and, if the contingency counts
        have been recovered, the genes the EB likelihood cannot represent at all.

        Args:
            verbose (bool): Report how many genes are excluded, and why.

        Raises:
            RuntimeError: If the global parameters have not been estimated.
        '''

        if self.sum_stats.omega_hat is None:
            raise RuntimeError('Run sum_stats.fit_global_params() to estimate the prevalence, or set omega_hat manually')

        if self.sum_stats.sigma2_eta_hat is None:
            raise RuntimeError('Run sum_stats.fit_global_params() to estimate the covariate variance, or set sigma2_eta_hat manually')

        if self.sum_stats.A is not None:
            self._check_eb_feasibility(verbose=verbose)
        else:
            self._exclude_x_chromosome(verbose=verbose)

        self.sigma_grid = jnp.sqrt(self.sum_stats.sigma2_eta_hat).reshape(1)

        self.eta_prior_hat = cov.Parameters(
            jsp.special.logit(self.sum_stats.omega_hat),
            jnp.ones(shape=(1,))
        )

    def fit_eb(
        self, key, batch_size=100, max_epochs=10, options=_DEFAULT_EB_OPTIONS, verbose=True
    ):

        r'''Fits the prior on the covariate values of the carriers.

        We assume a mixture of normal distributions as the prior for the covariate values,
        which is more flexible than our simple approach.

        The prior is fit by stochastic approximation expectation maximization (SAEM),
        implemented in the `covariates` module. The expectation step samples the
        covariate values of a gene's carriers by constrained Hamiltonian Monte Carlo,
        subject to reproducing that gene's score and Fisher information, and reduces
        them to per-gene sufficient statistics. The maximization step pools those
        statistics into a running estimate and updates the prior parameters.

        The sufficient statistics of every gene are computed once before the first
        update. After that, each minibatch refreshes only the genes it contains, and the
        stale statistics of the remaining genes still contribute to the pooled estimate.

        Convergence is declared once the relative changes in $\mu$ and
        $\bm{\upupsilon}$ stay below tolerance for a sustained number of iterations. The
        prior is only saved if that happens, so an unconverged fit leaves
        `eta_prior_hat` unset and `ScoreRVLRS.log_likelihood_eb` unavailable.

        Genes on the X chromosome are dropped because the EB likelihood is misspecified there, 
        as explained in `_exclude_x_chromosome`, and genes whose summary statistics no assignment 
        of covariate values can reproduce are dropped because the sampler would never satisfy its 
        constraints for them. Both are settled before any sampling and recorded in `eb_feasible`, 
        with the reasoning in `_check_eb_feasibility`. Genes marked `False` take no part in this fit, 
        since the prior is shared.

        This sets the `sigma_grid` and `eb_feasible` attributes, and sets `eta_prior_hat`
        on convergence.

        Args:
            key (jax.Array): The key used for sampling the covariate values and for
                shuffling the minibatches.
            batch_size (int): The number of genes per minibatch.
            max_epochs (int): The maximum number of passes over the genes.
            options (covariates.EBOptions): The options for the fit, which configure the
                prior grid, the sampler, the step sizes, and the convergence criterion.
            verbose (bool): Create progress bars, and report which genes are excluded.

        Returns:
            converged (bool): Whether the tolerances were met before the maximum number
                of epochs.
            mu_history (jax.Array): The location $\mu$ at every iteration.
            upsilon_history (jax.Array): The mixture weights $\bm{\upupsilon}$ at every
                iteration, with one row per iteration.

        Raises:
            RuntimeError: If the global parameters have not been estimated, if the
                contingency counts have not been recovered, or if no gene is left to fit
                the prior on.
        '''

        if self.sum_stats.omega_hat is None:
            raise RuntimeError('Run sum_stats.fit_global_params() to estimate the prevalence, or set omega_hat manually')

        if self.sum_stats.sigma2_eta_hat is None:
            raise RuntimeError('Run sum_stats.fit_global_params() to estimate the covariate variance, or set sigma2_eta_hat manually')

        if self.sum_stats.A is None or self.sum_stats.eta_bar_hat is None:
            raise RuntimeError('Run the sum_stats.fit_contingency_counts() function before calling the fit_eb() function')

        self._check_eb_feasibility(verbose=verbose)

        feasible_genes, = jnp.nonzero(self.eb_feasible)
        n_feasible, = feasible_genes.shape

        if n_feasible == 0:
            raise RuntimeError('No gene is one the EB likelihood applies to: every gene is on the X chromosome, or has summary statistics no assignment of covariate values can reproduce')

        if n_feasible < self.sum_stats.m and verbose:
            print(f'Fitting the prior on the remaining {n_feasible} genes.')

        sigma2_grid, upsilon_init = cov._unimodal_upsilon_init(self.sum_stats.sigma2_eta_hat, options)

        # Save the grid of scales for ASH prior
        self.sigma_grid = jnp.sqrt(sigma2_grid)

        # Initial estimate of prior parameters
        # The global parameter fit gives a good guess for the mean and variance
        theta_hat = cov.Parameters(
            jsp.special.logit(self.sum_stats.omega_hat),
            upsilon_init
        )

        # Per-gene sufficient statistics for the EM steps
        # These are indexed by position within the feasible genes, not by gene
        n_components = options.unimodal_upsilon_init_options.n_components
        log_T_1 = jnp.empty((n_feasible, n_components))
        log_T_2 = jnp.empty((n_feasible, n_components))
        sign_T_2 = jnp.empty((n_feasible, n_components))

        log_R_bar = jnp.log(jnp.mean(self.sum_stats.R[feasible_genes]))

        # Estimate sufficient statistics for initial step
        for pos in tqdm(range(n_feasible), disable=(not verbose), desc='Estimating initial sufficient statistics'):

            i = feasible_genes[pos]

            A = self.sum_stats.A[i]
            R = self.sum_stats.R[i]
            S = self.sum_stats.S[i]
            V = self.sum_stats.V[i]

            R_max = (2**jnp.ceil(jnp.log2(R))).astype(int).item()
            mask = jnp.where(jnp.arange(R_max) < R, 1.0, 0.0)

            phi = cov.GeneSumStats(A, R, S, V, mask)
            key, sample_key = jax.random.split(key)
            lT1, lT2, sT2 = cov._get_gene_sufficient_statistics(sample_key, phi, R_max, theta_hat, self.sigma_grid, options)
            log_T_1 = log_T_1.at[pos].set(lT1)
            log_T_2 = log_T_2.at[pos].set(lT2)
            sign_T_2 = sign_T_2.at[pos].set(sT2)

        # Global sufficient statistics for parameters
        log_T_hat_1 = jnp.zeros(n_components)
        log_T_hat_2 = jnp.zeros(n_components)
        sign_T_hat_2 = jnp.ones(n_components)

        # Estimate global sufficient statistics and update parameters using all the data
        theta_hat, log_T_hat_1, log_T_hat_2, sign_T_hat_2 = cov._update_theta_hat(
            0, n_feasible, log_R_bar, self.sigma_grid,
            log_T_1, log_T_2, sign_T_2,
            log_T_hat_1, log_T_hat_2, sign_T_hat_2,
            options
        )

        # Stochastic approximation expectation maximization
        # Minibatch approach to perform EM
        num_batches = jnp.ceil(n_feasible / batch_size).astype(int)
        mu_history = jnp.zeros(max_epochs * num_batches)
        upsilon_history = jnp.zeros((max_epochs * num_batches, n_components))
        converged = False

        with tqdm(total=(max_epochs * num_batches).item(), disable=(not verbose)) as pbar:

            for epoch in range(max_epochs):

                pbar.set_description(f'Epoch {epoch + 1}/{max_epochs}')

                key, batch_key = jax.random.split(key)
                batch_padding = batch_size * num_batches - n_feasible
                batches = jnp.pad(
                    jax.random.permutation(batch_key, jnp.arange(n_feasible)),
                    (0, batch_padding),
                    constant_values=-1
                ).reshape(-1, batch_size)

                for b, batch in enumerate(batches):

                    batch = batch[batch != -1]
                    iteration = num_batches * epoch + b + 1

                    for pos in batch:

                        i = feasible_genes[pos]

                        A = self.sum_stats.A[i]
                        R = self.sum_stats.R[i]
                        S = self.sum_stats.S[i]
                        V = self.sum_stats.V[i]

                        R_max = (2**jnp.ceil(jnp.log2(R))).astype(int).item()
                        mask = jnp.where(jnp.arange(R_max) < R, 1.0, 0.0)

                        phi = cov.GeneSumStats(A, R, S, V, mask)
                        key, sample_key = jax.random.split(key)
                        lT1, lT2, sT2 = cov._get_gene_sufficient_statistics(sample_key, phi, R_max, theta_hat, self.sigma_grid, options)
                        log_T_1 = log_T_1.at[pos].set(lT1)
                        log_T_2 = log_T_2.at[pos].set(lT2)
                        sign_T_2 = sign_T_2.at[pos].set(sT2)

                    theta_hat, log_T_hat_1, log_T_hat_2, sign_T_hat_2 = cov._update_theta_hat(
                        iteration, n_feasible, log_R_bar, self.sigma_grid,
                        log_T_1, log_T_2, sign_T_2,
                        log_T_hat_1, log_T_hat_2, sign_T_hat_2,
                        options
                    )

                    mu_history = mu_history.at[num_batches * epoch + b].set(theta_hat.mu)
                    upsilon_history = upsilon_history.at[num_batches * epoch + b].set(theta_hat.upsilon)

                    converged, rel_mu, rel_upsilon = cov._check_convergence_sustained(
                        iteration, mu_history,
                        upsilon_history, options
                    )
                    pbar.set_postfix(rel_mu=f'{rel_mu:.2e}', rel_upsilon=f'{rel_upsilon:.2e}')

                    if converged:
                        pbar.set_postfix(rel_mu=f'{rel_mu:.2e}', rel_upsilon=f'{rel_upsilon:.2e}', status='converged')
                        pbar.update(pbar.total - pbar.n)
                        break

                    pbar.update()

                if converged:
                    break

        if converged:
            self.eta_prior_hat = theta_hat
        
        return converged, mu_history[:iteration], upsilon_history[:iteration]


class ScoreRVLRS:

    r'''Toolkit to generate APLLs for one or more studies.

    Takes one `ScoreEB` per study and evaluates the gene-level log-likelihood of all of
    them together. The studies are merged on their marker IDs, so a gene reported by
    several studies gets one curve (the sum of the likelihoods of every study that reports
    it).

    Three log-likelihoods are available. `log_likelihood_rss` is the RSS likelihood,
    `log_likelihood_zero` is the zeroth-order APLL, and `log_likelihood_eb` is the EB APLL.

    Every study must have its contingency counts recovered by
    `sum_stats.ScoreSumStats.fit_contingency_counts` and its covariate value prior fit by
    `ScoreEB.fit_eb` or `ScoreEB.fit_simple_eb` before it is passed here. The
    summary statistics are copied here once, on construction.

    Genes are sorted by their inverse-variance-weighted effect size across the studies.
    Every per-study attribute has one row per study, in the order the studies were passed,
    and one column per gene. An entry for a gene that a study does not report is zero, and
    `mask` records which entries are real. The `df` property collects the same information
    into a table with one row per gene, in the same order.

    Attributes:
        ebs (tuple): The `ScoreEB` object of each study, in the order they were passed.
        names (tuple): The name of each study, in the order they were passed. These label
            the per-study columns of `df` when there is more than one study.
        n_studies (int): The number of studies.
        m (int): The number of genes across all of the studies.
        marker (numpy.ndarray): The marker ID of each gene, of length `m`.
        chrom (numpy.ndarray): The chromosome of each gene, of length `m`.
        mask (jax.Array): Whether each study reports each gene, as 0 or 1, of shape
            `(n_studies, m)`.
        beta_hat (jax.Array): The score test effect size estimates, of shape
            `(n_studies, m)`.
        se_hat (jax.Array): The standard error of each study, of shape `(n_studies, m)`.
        V (jax.Array): The Fisher information at the null of each study, of shape
            `(n_studies, m)`.
        S (jax.Array): The score at the null of each study, of shape `(n_studies, m)`.
        R (jax.Array): The number of carriers in each study, of shape `(n_studies, m)`.
        A (jax.Array): The number of carriers who are cases in each study, of shape
            `(n_studies, m)`.
        eta_bar_hat (jax.Array): The mean covariate value of the carriers in each study,
            of shape `(n_studies, m)`.
        beta_hat_ivw (jax.Array): The inverse-variance-weighted log odds ratio across the
            studies, of length `m`.
        se_hat_ivw (jax.Array): The standard error of `beta_hat_ivw`, of length `m`.
        study_eb_feasible (jax.Array): Whether the EB likelihood of each study can
            represent each gene, of shape `(n_studies, m)`. An entry is `False` for a gene
            on the X chromosome, for one whose summary statistics no assignment of
            covariate values can reproduce, and for one the study does not report. See
            `ScoreEB.eb_feasible`.
        eb_feasible (jax.Array): Whether every study that reports a gene can represent it,
            of length `m`. The `log_likelihood_eb` curve, p-values, and interval of a gene
            marked `False` are finite and meaningless. Substitute `log_likelihood_zero`
            for them, or drop them.
    '''

    def __init__(self, *ebs, names=None, verbose=True):

        r'''Merges the studies into one set of genes.

        The EB objects are checked to ensure that they have been prepared correctly and
        are compatible with each other.

        Args:
            *ebs (ScoreEB): The fitted EB object of each study.
            names (list): The name of each study, in the order of `ebs`. Each is converted
                to a string and used as the suffix of that study's columns in `df`, which
                has no suffixes when there is a single study. The
                studies are numbered from 1 when this is not given.
            verbose (bool): Report the genes the EB likelihood of each study cannot
                represent, when they are checked here.

        Raises:
            RuntimeError: If any study is missing its contingency counts or its covariate
                value prior.
            ValueError: If a marker is assigned to different chromosomes by different
                studies, or if `names` does not give one distinct name per study.
        '''


        self.ebs = ebs
        self.n_studies = len(ebs)

        if names is None:
            names = range(1, self.n_studies + 1)
        self.names = tuple(str(name) for name in names)

        if len(self.names) != self.n_studies:
            raise ValueError(
                f'{len(self.names)} names were given for {self.n_studies} studies. Pass one '
                'name per study.'
            )
        if len(set(self.names)) != self.n_studies:
            raise ValueError(
                f'The study names {list(self.names)} are not distinct'
            )

        self.marker = np.unique(np.concatenate([eb.sum_stats.marker for eb in self.ebs]))
        self.chrom = np.full(self.marker.size, '', dtype='<U2')

        for eb in self.ebs:
            if eb.sum_stats.A is None or eb.sum_stats.eta_bar_hat is None:
                raise RuntimeError(
                    'Either A or eta_bar_hat is not set in the summary statistics of one of the studies. '
                    'Run fit_contingency_counts() on the summary statistics of every study before passing them.'
                )
            if eb.sigma_grid is None or eb.eta_prior_hat is None:
                raise RuntimeError(
                    'The covariate value prior has not been fit for one of the studies. Run '
                    'ScoreEB.fit_simple_eb() for a quick analysis, or ScoreEB.fit_eb() for a proper one.'
                )

        # A prior fit before the contingency counts were recovered could not check them
        for eb in self.ebs:
            if not eb._eb_feasibility_checked:
                eb._check_eb_feasibility(verbose=verbose)

        float_attrs = ('beta_hat', 'se_hat', 'eta_bar_hat', 'V', 'S')
        int_attrs = ('R', 'A')
        
        for float_attr in float_attrs:
            setattr(self, float_attr, jnp.full((self.n_studies, self.marker.size), 0.0))
        for int_attr in int_attrs:
            setattr(self, int_attr, jnp.full((self.n_studies, self.marker.size), 0, dtype=int))

        self.mask = jnp.full((self.n_studies, self.marker.size), 0, dtype=int)
        self.study_eb_feasible = jnp.full((self.n_studies, self.marker.size), False)

        for i, eb in enumerate(self.ebs):

            sum_stat_idx = np.searchsorted(self.marker, eb.sum_stats.marker)
            self.mask = self.mask.at[i, sum_stat_idx].set(1)
            self.study_eb_feasible = self.study_eb_feasible.at[i, sum_stat_idx].set(eb.eb_feasible)
            
            seen_chrom = self.chrom[sum_stat_idx]
            conflict = (seen_chrom != '') & (seen_chrom != eb.sum_stats.chrom)
            if conflict.any():
                raise ValueError(
                    f'{conflict.sum()} markers are assigned to different chromosomes across the '
                    f'summary statistics, for example {eb.sum_stats.marker[conflict][0]} on chromosome '
                    f'{seen_chrom[conflict][0]} in one and {eb.sum_stats.chrom[conflict][0]} in another.'
                )
            self.chrom[sum_stat_idx] = eb.sum_stats.chrom
            
            for attr in float_attrs:
                setattr(self, attr, getattr(self, attr).at[i, sum_stat_idx].set(getattr(eb.sum_stats, attr)))

            # The counts can arrive as floats, such as recovered contingency counts, and
            # are rounded rather than truncated onto the integer arrays
            for attr in int_attrs:
                value = jnp.round(jnp.asarray(getattr(eb.sum_stats, attr))).astype(int)
                setattr(self, attr, getattr(self, attr).at[i, sum_stat_idx].set(value))

        # Sort based on combined effect size

        V_meta = jnp.sum(self.V * self.mask, axis=0)
        self.se_hat_ivw = 1 / jnp.sqrt(V_meta)
        self.beta_hat_ivw = jnp.sum(self.S * self.mask, axis=0) / V_meta

        sort_key = np.array(self.beta_hat_ivw.copy())
        sort_idx = np.argsort(sort_key)

        self.marker = self.marker[sort_idx]
        self.chrom = self.chrom[sort_idx]
        self.mask = self.mask[:, sort_idx]
        self.study_eb_feasible = self.study_eb_feasible[:, sort_idx]
        for attr in float_attrs + int_attrs:
            setattr(self, attr, getattr(self, attr)[:, sort_idx])
        self.beta_hat_ivw = self.beta_hat_ivw[sort_idx]
        self.se_hat_ivw = self.se_hat_ivw[sort_idx]

        self.eb_feasible = jnp.all(self.study_eb_feasible | (self.mask == 0), axis=0)

        self.m = len(self.marker)

    def __repr__(self):

        r'''A summary of the studies and genes the likelihood covers.'''

        R = np.asarray(self.R)[np.asarray(self.mask) == 1]

        return (
            f'{type(self).__name__}(n_studies={self.n_studies}, m={self.m}, '
            f'R=[{R.min()}, {R.max()}], n_eb_feasible={int(self.eb_feasible.sum())})'
        )

    @property
    def df(self) -> pd.DataFrame:

        r'''The genes and the summary statistics of every study, one row per gene.

        The rows follow `marker`, and the index runs from 0 to `m - 1`.

        The first columns describe each gene across the studies. They are `marker`,
        `chrom`, `beta_hat_ivw`, `se_hat_ivw`, `z_ivw`, `n_reporting` (the number of
        studies that report the gene), and `eb_feasible`. Each study then contributes
        `beta_hat`, `se_hat`, `S`, `V`, `R`, `A`, `eta_bar_hat`, `z`, and `eb_feasible`,
        suffixed with its name, as in `beta_hat_1`. An entry is missing where the study
        does not report the gene. The counts `R` and `A` are nullable integers, and the
        per-study `eb_feasible` is a nullable boolean.

        With a single study, the columns are `marker`, `chrom`, `beta_hat`, `se_hat`, `S`,
        `V`, `R`, `A`, `eta_bar_hat`, `z`, and `eb_feasible`, without a suffix.
        '''

        mask = np.asarray(self.mask) == 1
        z = self.beta_hat / jnp.where(self.mask == 1, self.se_hat, 1.0)

        columns = {
            'beta_hat': self.beta_hat,
            'se_hat': self.se_hat,
            'S': self.S,
            'V': self.V,
            'R': self.R,
            'A': self.A,
            'eta_bar_hat': self.eta_bar_hat,
            'z': z,
            'eb_feasible': self.study_eb_feasible
        }

        df = pd.DataFrame({'marker': self.marker, 'chrom': self.chrom})

        if self.n_studies == 1:
            for column, values in columns.items():
                df[column] = np.asarray(values[0])
            return df

        df['beta_hat_ivw'] = np.asarray(self.beta_hat_ivw)
        df['se_hat_ivw'] = np.asarray(self.se_hat_ivw)
        df['z_ivw'] = np.asarray(self.beta_hat_ivw / self.se_hat_ivw)
        df['n_reporting'] = np.asarray(self.mask.sum(axis=0))
        df['eb_feasible'] = np.asarray(self.eb_feasible)

        for i, name in enumerate(self.names):
            for column, values in columns.items():
                values = pd.Series(np.asarray(values[i]))
                dtype = {'R': 'Int64', 'A': 'Int64', 'eb_feasible': 'boolean'}.get(column, 'float64')
                df[f'{column}_{name}'] = values.astype(dtype).where(mask[i])

        return df

    def log_likelihood_rss(self, beta_grid, gene_mask=None, inference=False, alpha=0.05):

        r'''The regression with summary statistics (RSS) likelihood.

        The RSS likelihood treats
        the inverse-variance-weighted log odds ratio as normal around the true effect,

        \[
            \ell (\beta) = \log \mathcal{N} \left( \hat{\beta}_\mathrm{IVW} ;
            \beta, \hat{\sigma}_\mathrm{IVW}^2 \right) \,.
        \]

        With a single study this is the normal likelihood of its reported score effect size
        estimate.

        Set `inference` to also test $\beta = 0$ for each gene and to bound $\beta$. The
        p-value is that of the two-sided Wald test of $z = \hat{\beta}_\mathrm{IVW} /
        \hat{\sigma}_\mathrm{IVW}$. The $1 - \alpha$ confidence interval excludes zero 
        exactly when the p-value is below `alpha`.

        With `inference` set, the return value is a tuple rather than an array, so the
        call does not satisfy the `log_f` contract of the `inference` priors. Pass the
        plain method to a prior.

        Args:
            beta_grid (jax.numpy.array): Grid of log odds ratios, of length `q`.
            gene_mask (jax.numpy.array): A boolean array or collection of indices to
                select genes. If `None`, every gene is selected.
            inference (bool): Also return the p-value of the test of $\beta = 0$ and the
                confidence interval of $\beta$ for each selected gene.
            alpha (float): One minus the confidence level of the intervals, so 0.05
                gives 95% intervals. This is only used if `inference` is set.

        Returns:
            log_lik (jax.Array): The log-likelihood, with one row per selected gene and
                `q` columns.
            inference (tuple): Three arrays with one entry per selected gene. These are
                the log p-value and the lower and upper bounds of the confidence interval
                of $\beta$. This is only returned if `inference` is set.
        '''

        if gene_mask is None:
            gene_mask = jnp.arange(self.m)

        beta_hat_ivw = self.beta_hat_ivw[gene_mask]
        se_hat_ivw = self.se_hat_ivw[gene_mask]

        ell = jsp.stats.norm.logpdf(
            beta_hat_ivw[:, None],
            loc=beta_grid[None, :],
            scale=se_hat_ivw[:, None]
        )

        if inference:

            z = beta_hat_ivw / se_hat_ivw
            lpv = jsp.stats.norm.logsf(jnp.abs(z)) + jnp.log(2)
            crit_z = jsp.stats.norm.ppf(1 - alpha / 2)
            beta_lb = beta_hat_ivw - crit_z * se_hat_ivw
            beta_ub = beta_hat_ivw + crit_z * se_hat_ivw

            return ell, (lpv, beta_lb, beta_ub)

        return ell

    def log_likelihood_zero(self, beta_grid, gene_mask=None, inference=False, alpha=0.05):

        r'''The zeroth-order asymptotic profile log-likelihood (APLL).

        The covariate values are summarized by their mean $\hat{\bar{\eta}}$ from
        `sum_stats.ScoreSumStats.fit_contingency_counts`. The log-likelihood of a gene is
        the sum over the studies that report it,

        \[
            \ell (\beta) = \sum_k \left[ A_k \beta - R_k \log \left( 1 + \exp \left(
            \beta + \hat{\bar{\eta}}_k \right) \right) \right] \,.
        \]

        Set `inference` to also test $\beta = 0$ for each gene and to bound $\beta$. The p-value from
        `util.log_p_value` is twice the smaller tail, and the mid-p-value from
        `util.log_mid_p_value` averages one half under the null. The $1 - \alpha$ confidence 
        interval from `util.b_pivot_ci` inverts the doubled-tail test, so it excludes zero 
        exactly when that p-value is below `alpha`. The lower bound is $-\infty$ for a gene with no
        cases among its carriers, and the upper bound is $\infty$ for a gene whose
        carriers are all cases.

        With `inference` set, the return value is a tuple rather than an array, so the
        call does not satisfy the `log_f` contract of the `inference` priors. Pass the
        plain method to a prior.

        Args:
            beta_grid (jax.numpy.array): Grid of log odds ratios, of length `q`.
            gene_mask (jax.numpy.array): A boolean array or collection of indices to
                select genes. If `None`, every gene is selected.
            inference (bool): Also return the p-values of the test of $\beta = 0$ and the
                confidence interval of $\beta$ for each selected gene.
            alpha (float): One minus the confidence level of the intervals, so 0.05
                gives 95% intervals. This is only used if `inference` is set.

        Returns:
            log_lik (jax.Array): The log-likelihood, with one row per selected gene and
                `q` columns.
            inference (tuple): Four arrays with one entry per selected gene. These are
                the log p-value, the log mid-p-value, and the lower and upper bounds of
                the confidence interval of $\beta$. This is only returned if `inference`
                is set.
        '''

        if gene_mask is None:
            gene_mask = jnp.arange(self.m)

        # Retrieve summary statistics
        mask = self.mask[:, gene_mask]
        R = self.R[:, gene_mask]
        eta_bar_hat = self.eta_bar_hat[:, gene_mask]
        A = self.A[:, gene_mask]

        def study_scan(ell, sum_stats):
            mask, A, R, eta_bar_hat = sum_stats
            study_ell = A[:, None] * beta_grid[None, :] - R[:, None] * jax.nn.softplus(beta_grid[None, :] + eta_bar_hat[:, None])
            return ell + mask[:, None] * study_ell, None

        ell, _ = jax.lax.scan(study_scan, jnp.zeros((mask.shape[1], beta_grid.size)), (mask, A, R, eta_bar_hat))

        # Check if p-values were requested
        if inference:

            A_meta = A.sum(axis=0)
            R_meta = R.sum(axis=0)
            eta_bar_hat_meta = jsp.special.logit((R * jsp.special.expit(eta_bar_hat) * mask).sum(axis=0) / R_meta)

            R_max = int(R_meta.max())
            A_support = jnp.arange(R_max + 1)
            
            def p_value_scan_body(_, value):

                A, eta_bar_hat, R = value

                log_pmf = jsp.stats.binom.logpmf(A_support, R, jsp.special.expit(eta_bar_hat))
                lpv = log_p_value(log_pmf, A)
                lpv_mid = log_mid_p_value(log_pmf, A)

                beta_lb, beta_ub = b_pivot_ci(eta_bar_hat, A, R, alpha, R_max=R_max)

                return None, (lpv, lpv_mid, beta_lb, beta_ub)
            
            _, (lpv, lpv_mid, beta_lb, beta_ub) = jax.lax.scan(p_value_scan_body, None, (A_meta, eta_bar_hat_meta, R_meta))
            
            return ell, (lpv, lpv_mid, beta_lb, beta_ub)

        return ell

    def log_likelihood_eb(
        self, key, beta_grid, gene_mask=None, hmc_options=_DEFAULT_HMC_OPTIONS,
        num_chains=1, alpha=0.05, return_diagnostics=False, verbose=True
    ):

        r'''The empirical Bayes (EB) asymptotic profile log-likelihood (APLL).

        We draw a covariate value for each carrier from the fitted
        prior of its study, subject to reproducing that study's score and Fisher
        information for the gene, and average the likelihood over those draws,

        \[
            \ell (\beta) \approx \sum_k \frac{1}{B} \sum_{b=1}^B \left[ A_k \beta -
            \sum_{i=1}^{R_k} \log \left( 1 + \exp \left( \beta + \eta_{k,i}^{(b)} \right)
            \right) \right] \,,
        \]

        where the outer sum runs over the studies that report the gene.

        Genes are processed in strata that share a padded carrier count, so that the
        sampler can be compiled once per stratum. The padded count of a gene is set by the
        study with the most carriers for it.

        Because the covariate values are sampled, the returned curve is stochastic. Two
        calls with different keys will not agree exactly.

        Setting `num_chains` above one runs that many independent chains per gene and
        study, and averages the likelihood over all of them together, which reduces that
        Monte Carlo error and, with `return_diagnostics`, makes between-chain diagnostics
        such as $\hat{R}$ available. The cost is linear in the number of chains.

        Two log p-values for $\beta = 0$ and a confidence interval of $\beta$ are
        returned for each gene on every call. The p-value of a gene is
        the mean over the draws of the doubled-tail p-value of `util.log_p_value`, and the
        mid-p-value is the mean of `util.log_mid_p_value`. The
        $1 - \alpha$ confidence interval from `util.pb_pivot_ci` inverts the tails of the
        PMF averaged over the draws. The lower bound is $-\infty$ for a gene with no cases among its
        carriers, and the upper bound is $\infty$ for a gene whose carriers are all
        cases.

        The draws of every study in a stratum are held until all of the studies have been
        sampled, so the memory of a call grows with the number of studies, the number of
        genes in the largest stratum, `num_chains`, `num_samples`, and the padded carrier
        count. Pass a `gene_mask` to bound it.

        A `covariates.EBSummary` is returned alongside the curve on every call. With several
        studies, its fields have one row per study and one column per selected gene, and
        are NaN where a study does not report a gene. With a single study, they have one
        entry per selected gene.

        Set `return_diagnostics` to inspect the sampler more closely. The draws and the
        mixing statistics computed from them are only retained when it is set. Request them
        for a small `gene_mask` rather than for all genes. With several studies, one
        `covariates.EBDiagnostics` is returned per study, covering only the genes that
        study reports. Gene `k` of those diagnostics is the `k`-th of them, and its
        `gene_mask` entry is that gene's index into `marker`. With a single study, a
        single `covariates.EBDiagnostics` is returned, covering every selected gene in
        the order of the rows of the log-likelihood.

        The curve, the p-values, and the interval returned for a gene marked `False` in
        `eb_feasible` are finite and meaningless. Substitute `log_likelihood_zero` for them
        or drop them. See `ScoreEB.eb_feasible`.

        Args:
            key (jax.Array): The key used to sample the covariate values.
            beta_grid (jax.numpy.array): Grid of log odds ratios, of length `q`.
            gene_mask (jax.numpy.array): A boolean array or collection of indices to
                select genes. If `None`, every gene is selected.
            hmc_options (covariates.HMCOptions): The options for the sampler that draws
                the covariate values.
            num_chains (int): The number of independent chains to run per gene and study.
                The likelihood, the p-values, and the intervals are averaged over every
                chain.
            alpha (float): One minus the confidence level of the intervals, so 0.05
                gives 95% intervals.
            return_diagnostics (bool): Also return the covariate value draws and the
                per-chain sampler diagnostics of each study. This is memory hungry, so it
                is off by default.
            verbose (bool): Create progress bar.

        Returns:
            log_lik (jax.Array): The log-likelihood, with one row per selected gene and
                `q` columns.
            log_p_values (jax.Array): The log p-value of the test of $\beta = 0$ for each
                selected gene, as the mean of the doubled-tail p-value over the draws.
                This is always returned.
            log_mid_p_values (jax.Array): The log mid-p-value of the same test, as the
                mean of the mid-p-value over the draws. This is always returned.
            beta_lb (jax.Array): The lower bound of the confidence interval of $\beta$
                for each selected gene. This is always returned.
            beta_ub (jax.Array): The upper bound of the confidence interval of $\beta$
                for each selected gene. This is always returned.
            summary (covariates.EBSummary): The acceptance probability, the step size,
                and the starting constraint residual of each gene in each study, of shape
                `(n_studies, n_genes)`, or of length `n_genes` with a single study. This
                is always returned.
            diagnostics (tuple or covariates.EBDiagnostics): One
                `covariates.EBDiagnostics` per study, with the draws and the per-chain
                sampler diagnostics of the genes it reports, or a single one with a
                single study. This is only returned if `return_diagnostics` is set.

        Raises:
            ValueError: If `num_chains` is not positive.
        '''

        if num_chains < 1:
            raise ValueError('The number of chains must be positive')

        if gene_mask is None:
            gene_mask = jnp.arange(self.m)

        gene_mask = jnp.asarray(gene_mask)
        if gene_mask.dtype == jnp.bool_:
            gene_mask, = jnp.nonzero(gene_mask)

        options = cov.EBOptions()
        options.hmc_options = hmc_options

        mask = self.mask[:, gene_mask]
        A = self.A[:, gene_mask]
        R = self.R[:, gene_mask]
        S = self.S[:, gene_mask]
        V = self.V[:, gene_mask]

        R_max = (2**jnp.ceil(jnp.log2(R.max(axis=0)))).astype(int)
        n_genes = mask.shape[1]
        R_max_unique = jnp.unique(R_max)

        ell = jnp.empty((n_genes,) + beta_grid.shape)
        lpv = jnp.empty((n_genes,))
        lpv_mid = jnp.empty((n_genes,))
        beta_lb = jnp.empty((n_genes,))
        beta_ub = jnp.empty((n_genes,))

        A_meta = (A * mask).sum(axis=0)
        R_meta = (R * mask).sum(axis=0)

        num_samples = hmc_options.num_samples
        accept_prob = jnp.full((self.n_studies, n_genes, num_chains, num_samples), jnp.nan)
        step_size = jnp.full((self.n_studies, n_genes, num_chains), jnp.nan)
        start_error = jnp.full((self.n_studies, n_genes, num_chains), jnp.nan)

        study_genes = [jnp.nonzero(mask_study == 1)[0] for mask_study in mask]
        eta_samples_strata = [{} for _ in range(self.n_studies)]
        stratum_genes = [{} for _ in range(self.n_studies)]

        for R_max_stratum in tqdm(R_max_unique, disable=(not verbose)):

            batch = jnp.arange(n_genes)[R_max == R_max_stratum]
            (batch_size,) = batch.shape

            ell_batch = jnp.zeros((batch_size, beta_grid.size))

            eta_samples_batch = jnp.zeros((self.n_studies, batch_size, num_chains, num_samples, int(R_max_stratum)))

            for i, (eb, mask_study, A_study, R_study, S_study, V_study) in enumerate(zip(self.ebs, mask, A, R, S, V)):

                in_study, = jnp.nonzero(mask_study[batch] == 1)
                masked_batch = batch[in_study]
                (masked_batch_size,) = masked_batch.shape

                key, stratum_study_key = jax.random.split(key)
                stratum_study_keys = jax.random.split(stratum_study_key, masked_batch_size)

                if masked_batch_size == 0:
                    continue

                carrier_mask = jnp.where(jnp.arange(R_max_stratum)[None, :] < R_study[masked_batch, None], 1.0, 0.0)
                phi = cov.GeneSumStats(A_study[masked_batch], R_study[masked_batch], S_study[masked_batch], V_study[masked_batch], carrier_mask)

                def scan_body(_, x, R_max_stratum=R_max_stratum, eb=eb):
                
                    key, phi = x

                    chain_keys = jax.random.split(key, num_chains)
                    trace = jax.vmap(
                        cov._get_eta_samples, in_axes=(0, None, None, None, None, None)
                    )(
                        chain_keys, phi, R_max_stratum.item(),
                        eb.eta_prior_hat, eb.sigma_grid,
                        options
                    )

                    logaddexp_terms = (jnp.logaddexp(0, beta_grid[:, None, None, None] + trace.eta_samples[None, :, :, :]) * phi.mask[None, None, None, :]).sum(axis=-1)
                    ell = (phi.A * beta_grid[:, None, None] - logaddexp_terms).mean(axis=(-2, -1))

                    return None, (ell, trace)
                
                _, (ell_batch_study, trace_batch) = jax.lax.scan(scan_body, None, (stratum_study_keys, phi))
                ell_batch = ell_batch.at[in_study].add(ell_batch_study)

                accept_prob = accept_prob.at[i, masked_batch].set(trace_batch.accept_prob)
                step_size = step_size.at[i, masked_batch].set(trace_batch.step_size)
                start_error = start_error.at[i, masked_batch].set(trace_batch.start_error)
                eta_samples_batch = eta_samples_batch.at[i, in_study].set(trace_batch.eta_samples)

                if return_diagnostics:
                    eta_samples_strata[i][int(R_max_stratum)] = trace_batch.eta_samples
                    stratum_genes[i][int(R_max_stratum)] = jnp.searchsorted(study_genes[i], masked_batch)

            ell = ell.at[batch].set(ell_batch)

            R_meta_batch = R_meta[batch]
            R_pooled_max = max(int(R_max_stratum), int(2**np.ceil(np.log2(int(R_meta_batch.max())))))
            R_pooled_max = min(R_pooled_max, self.n_studies * int(R_max_stratum))

            carrier = jnp.arange(int(R_max_stratum))[None, None, :] < R[:, batch, None]
            carrier = jnp.moveaxis(carrier, 0, 1).reshape(batch_size, -1)
            order = jnp.argsort(~carrier, axis=-1, stable=True)[:, :R_pooled_max]

            eta_pooled = jnp.moveaxis(eta_samples_batch, 0, -2).reshape(batch_size, num_chains * num_samples, -1)
            eta_pooled = jnp.take_along_axis(eta_pooled, order[:, None, :], axis=-1)
            pooled_mask = jnp.where(jnp.arange(R_pooled_max)[None, :] < R_meta_batch[:, None], 1.0, 0.0)

            def inference_scan_body(_, x):

                eta_pooled, pooled_mask, A, R = x

                log_pmf = jax.vmap(log_poisson_binomial_pmf, in_axes=(0, None))(
                    jsp.special.expit(eta_pooled * pooled_mask[None, :]), R
                )
                lpv_samples = log_p_value(log_pmf, A)
                lpv_mid_samples = log_mid_p_value(log_pmf, A)
                lpv = jsp.special.logsumexp(lpv_samples) - jnp.log(num_samples) - jnp.log(num_chains)
                lpv_mid = jsp.special.logsumexp(lpv_mid_samples) - jnp.log(num_samples) - jnp.log(num_chains)

                beta_lb, beta_ub = pb_pivot_ci(eta_pooled, A, R, alpha)

                return None, (lpv, lpv_mid, beta_lb, beta_ub)

            _, (lpv_batch, lpv_mid_batch, beta_lb_batch, beta_ub_batch) = jax.lax.scan(
                inference_scan_body, None, (eta_pooled, pooled_mask, A_meta[batch], R_meta_batch)
            )

            lpv = lpv.at[batch].set(lpv_batch)
            lpv_mid = lpv_mid.at[batch].set(lpv_mid_batch)
            beta_lb = beta_lb.at[batch].set(beta_lb_batch)
            beta_ub = beta_ub.at[batch].set(beta_ub_batch)

        summary = cov.EBSummary(
            accept_prob.mean(axis=(-2, -1)), step_size.min(axis=-1),
            start_error.max(axis=-1)
        )

        # A single study has no study axis, so it reads like the likelihood of one study
        if self.n_studies == 1:
            summary = cov.EBSummary(*(field[0] for field in summary))

        if not return_diagnostics:
            return ell, lpv, lpv_mid, beta_lb, beta_ub, summary

        diagnostics = tuple(
            cov.EBDiagnostics(
                gene_mask[genes], R[i, genes], R_max[genes], accept_prob[i, genes],
                step_size[i, genes], start_error[i, genes], eta_samples_strata[i],
                stratum_genes[i]
            )
            for i, genes in enumerate(study_genes)
        )

        if self.n_studies == 1:
            diagnostics, = diagnostics

        return ell, lpv, lpv_mid, beta_lb, beta_ub, summary, diagnostics


class ScoreGMM:

    r'''A Gaussian Mixture Model (GMM) for the prevalence and the covariate value variance.

    This is optional. The usual workflow estimates the global parameters with
    `sum_stats.ScoreSumStats.fit_global_params`. Fit the mixture instead only if you suspect the estimates of the
    contingency counts $A$ are poor.

    The mixture treats $A$ as unobserved. Among markers with $R$ carriers, it has one
    normal component for every possible $A$, so it can attribute a marker whose $S$
    disagrees with its $A$ to another component rather than to the variance. It is fit by
    expectation maximization over the score statistics, which is slower than the method of
    moments and sensitive to its starting values.

    With the contingency counts known, the mixture collapses to a single normal per
    marker. `fit` can also fit that simple normal by maximum likelihood, as an alternative
    to the method of moments. See `__nll__` and `fit`.

    The estimates are written onto the `ScoreSumStats` object this was constructed with,
    as `omega_hat` and `sigma2_eta_hat`, and are read from there by `ScoreEB.fit_eb`,
    `ScoreEB.fit_simple_eb`, and `ScoreEB.log_density`.

    Attributes:
        inf_R (int): The maximum MAC used for inference in the GMM. Markers above this
            count are dropped, since the mixture has one component per possible
            contingency count. Markers on the X chromosome are dropped as well, for which
            the mixture is misspecified.
        sum_stats (ScoreSumStats): The summary statistics to fit.
        min_R (int): The minimum MAC across the markers.
        S (jax.numpy.array): The observed statistics used for the inference.
        R (jax.numpy.array): The MAC of markers used for inference.
        A (jax.numpy.array): The contingency counts of the markers used for inference, or
            `None` if the summary statistics carry none. These are only read by the simple
            normal fit, not by the mixture.
    '''

    def __init__(self, sum_stats, inf_R=200, verbose=True):

        r'''Creates a new Gaussian Mixture Model object for inference.

        The markers to fit are selected here, and they are fixed for the lifetime of the
        object. Nothing is estimated until `fit` is called.

        Two kinds of marker are left out. Markers whose MAC exceeds `inf_R` are dropped
        because the mixture has one component per possible contingency count, and markers
        on the X chromosome are dropped because the mixture is misspecified for them. The
        selection is the same as that of `sum_stats.ScoreSumStats.fit_global_params`.

        Args:
            sum_stats (ScoreSumStats): The summary statistics to fit.
            inf_R (int): The maximum MAC used for inference in the GMM.
            verbose (bool): Report how many markers are dropped for being on the X
                chromosome.

        Raises:
            ValueError: If no marker is left to fit the global parameters on.
        '''

        self.sum_stats = sum_stats

        self.min_R = self.sum_stats.R.min().item()
        self.inf_R = inf_R

        inf_mask = self.sum_stats._global_param_mask(inf_R, verbose=verbose)

        if not inf_mask.any():
            raise ValueError(_NO_GLOBAL_PARAM_MARKERS)

        self.A = self.sum_stats.A[inf_mask] if self.sum_stats.A is not None else None
        self.S = self.sum_stats.S[inf_mask]
        self.R = self.sum_stats.R[inf_mask]

    def __repr__(self):

        r'''A summary of the markers selected for global parameter inference.'''

        return (
            f'{type(self).__name__}(m={self.S.shape[0]}, '
            f'R=[{self.min_R}, {self.inf_R}], '
            f'fitted={self.sum_stats.omega_hat is not None})'
        )

    def __nll_omega__(self, theta, log_post_probs):

        r'''Returns the negative log-likelihood to minimize for estimating the prevalence in EM.

        For global parameter inference using EM, estimating $\omega$ and $\sigma^2_\eta$ requires
        maximizing,

        \[
            \hat{\omega} = \argmax_{\omega} - \sum_{\ell = a}^b \sum_{i=1}^{n_\ell}
            \sum_{k=0}^\ell \zeta_{\ell i k} \log \left( \sigma^2_k (\ell) \right) +
            \zeta_{\ell i k} \left( S_{\ell i} - S_k(\ell) \right)^2 \left(
            \frac{1}{\sigma^2_k(\ell)} \right) \,.
        \]

        This function is a differentiable implementation of the negative
        log of this objective, which can be minimized to estimate $\omega$. It is
        parameterized by the logit of $\omega$, which keeps the estimate in $(0, 1)$
        without a bound.

        Args:
            theta (jax.numpy.array): The logit of $\omega$ and $\log \sigma_\eta$.
            log_post_probs (jax.numpy.array): The log of the posterior probabilities of
                assignment (responsibilities).

        Returns:
            nll (jax.Array): The negative log-likelihood, averaged over the markers.
        '''

        omega = jsp.special.expit(theta[0])
        sigma2_eta = jnp.exp(theta[1])**2

        m = len(self.S)

        # Index of the component in the mixture distribution
        k = jnp.arange(0, self.inf_R + 1)[None, :]

        # Number of LoF variants observed
        r = self.R[:, None]

        # Expected log odds ratio matrix
        # Invalid values are masked
        # This is more stable for numerical gradients than using the expected beta hats vmap
        S_k_r = k - omega * r
        S_k_r = jnp.where(jnp.tile(k, r.shape) <= r, S_k_r, self.S[:, None])

        P = r * omega**2 * (1 - omega)**2

        return -jnp.sum(jnp.exp(log_post_probs) * jsp.stats.norm.logpdf(
            self.S[:, None],
            loc=S_k_r,
            scale=jnp.sqrt(sigma2_eta * P)
        )) / m

    def __nll__(self, theta):

        r'''Returns the negative log-likelihood to minimize when the contingency counts are known.

        When the contingency counts are observed, the component each marker belongs to is
        no longer latent, so the mixture collapses to a single Gaussian per marker,

        \[
            m \left( S \,; \omega, \sigma^2_\eta \right) = \prod_{i=1}^m \mathcal{N}
            \left( S_i \,; A_i - \omega R_i , \sigma^2_\eta R_i \omega^2 (1 - \omega)^2
            \right) \,.
        \]

        This is parameterized the same way as `__nll_omega__`, by the logit of $\omega$
        and the log of $\sigma_\eta$, so that both estimates stay in range without a bound.
        `fit` minimizes it when `simple` is set.
        `sum_stats.ScoreSumStats.fit_global_params` matches the moments of this likelihood
        instead.

        Args:
            theta (jax.numpy.array): The logit of $\omega$ and $\log \sigma_\eta$.

        Returns:
            nll (jax.Array): The negative log-likelihood, averaged over the markers.
        '''

        omega = jsp.special.expit(theta[0])
        sigma2_eta = jnp.exp(theta[1])**2

        m = len(self.S)

        g = self.A - self.R * omega
        h = sigma2_eta * self.R * omega**2 * (1 - omega)**2

        return -jnp.sum(jsp.stats.norm.logpdf(self.S, loc=g, scale=jnp.sqrt(h))) / m

    def fit(
        self, init_omega, init_sigma2_eta, max_iter=100, conv_rtol=1E-3, conv_atol=1E-5,
        max_iter_ga=10_000, simple=False, verbose=True
    ):

        r'''Estimates the prevalence and the covariate value variance by maximum likelihood.

        The mixture is fit by default. An Expectation-Maximization algorithm is used. Each iteration
        computes the responsibilities of every mixture component, updates the mixture
        weights of each MAC level in closed form, and then re-estimates the prevalence and
        the variance together by minimizing `__nll_omega__` with an L-BFGS solver.
        Convergence is declared once the prevalence and the variance both stop changing.

        With `simple` set, the simple normal of `__nll__` is fit instead. It needs the
        contingency counts, and both parameters are estimated together by minimizing
        `__nll__` with an L-BFGS solver in one pass.

        The fit is sensitive to its starting values. Set `init_omega` to the prevalence in
        the sample, which is the fraction of cases. Convergence only means that EM stopped
        moving, so check that neither estimate sits exactly at its starting value, which
        happens when the first step was too small.

        The estimates are written to `omega_hat` and `sigma2_eta_hat` on the `ScoreSumStats`
        object, but only if the fit converges. Check the return value before continuing to
        `ScoreEB`.

        Args:
            init_omega (float): The initial value for the prevalence estimate.
            init_sigma2_eta (float): The initial value for the covariate value variance
                estimate.
            max_iter (int): Maximum iterations for EM algorithm. Not used by the simple fit.
            conv_rtol (float): Relative tolerance to check convergence.
            conv_atol (float): Absolute tolerance to check convergence.
            max_iter_ga (int): Max iterations for the L-BFGS solver that estimates the
                prevalence and the variance.
            simple (bool): Fit the simple normal, which uses the contingency counts, rather
                than the mixture.
            verbose (bool): Report which model is being fit.

        Returns:
            converged (bool): Whether EM converged before the maximum iterations, or for the
                simple fit, whether the solver succeeded.

        Raises:
            RuntimeError: If `simple` is set and the summary statistics carry no contingency
                counts.
        '''

        omega_hat = jnp.array(init_omega)
        sigma2_eta_hat = jnp.array(init_sigma2_eta)

        if simple:

            if self.A is None:
                raise RuntimeError(
                    'The simple normal fit needs the contingency counts. Run '
                    'sum_stats.fit_contingency_counts() before building the ScoreGMM, or fit '
                    'the mixture instead.'
                )

            if verbose:
                print(
                    'Fitting the simple normal to estimate the prevalence and variance, which is '
                    'sensitive to markers whose S disagrees with their A.'
                )

            solver = optx.LBFGS(rtol=conv_rtol, atol=conv_atol)
            solver_y0 = jnp.array([jsp.special.logit(omega_hat), jnp.log(jnp.sqrt(sigma2_eta_hat))])
            solution = optx.minimise(
                lambda theta, _: self.__nll__(theta),
                solver=solver, y0=solver_y0, max_steps=max_iter_ga, throw=False
            )

            converged = bool(solution.result == optx.RESULTS.successful)

            if converged:
                self.sum_stats.omega_hat = jsp.special.expit(solution.value[0])
                self.sum_stats.sigma2_eta_hat = jnp.exp(solution.value[1])**2

            return converged

        if verbose:
            print('Fitting the Gaussian mixture model to estimate the prevalence and variance.')

        # Initialize Pi
        # Each row represents the log mixture weights of genes with a specific MAC
        # The initial value for each row is a uniform distribution
        # The distributions are right-padded with negative infinity
        R_vals = jnp.arange(self.min_R, self.inf_R + 1)
        log_Pi_hat = jnp.log(jnp.ones(self.inf_R + 1))[None, :] - jnp.log(R_vals + 1)[:, None]
        log_Pi_hat = jnp.where(jnp.arange(self.inf_R + 1)[None, :] < R_vals[:, None] + 1, log_Pi_hat, -jnp.inf)

        def group_indices_by_R(R):

            sorted_indices = jnp.argsort(R)
            sorted_values = R[sorted_indices]
            row_coords = sorted_values - min_R
            first_occurrence_idx = jnp.searchsorted(sorted_values, sorted_values, side='left')
            col_coords = jnp.arange(len(sorted_values)) - first_occurrence_idx
            n_k = jnp.bincount(R, length=inf_R + 1)[min_R:inf_R + 1]
            padded_indices = jnp.full((inf_R - min_R + 1, n_k.max()), -1, dtype=jnp.int64)
            padded_indices = padded_indices.at[row_coords, col_coords].set(sorted_indices)

            return padded_indices

        inf_R = self.inf_R
        R = self.R
        min_R = self.min_R
        S = self.S
        R_idx = group_indices_by_R(R)

        @jax.jit
        def em_step(value):

            omega_hat, sigma2_eta_hat, log_Pi_hat, delta, iter = value

            omega_hat_old = omega_hat.copy()
            sigma2_eta_hat_old = sigma2_eta_hat.copy()

            # Calculate "responsibilities", or posterior probabilities for each component
            observable_acs = jnp.arange(0, inf_R + 1)
            S_k_r = observable_acs[None, :] - omega_hat * R[:, None]
            S_k_r = jnp.where(observable_acs[None, :] > R[:, None], 0, S_k_r)

            P = R[:, None] * omega_hat**2 * (1 - omega_hat)**2

            weighted_pdf_evals = log_Pi_hat[R - min_R] + jsp.stats.norm.logpdf(
                S[:, None],
                loc=S_k_r,
                scale=jnp.sqrt(sigma2_eta_hat * P)
            )
            log_post_probs = weighted_pdf_evals - jsp.special.logsumexp(weighted_pdf_evals, axis=1)[:, None]

            # Estimate the proportion for each component
            n_k = jnp.bincount(R, length=inf_R + 1)[min_R:inf_R + 1]
            _, log_Pi_hat = jax.lax.scan(
                lambda carry, ac: (None, jsp.special.logsumexp(log_post_probs[R_idx[ac - min_R]], axis=0) - jnp.log(n_k[ac - min_R])),
                None, jnp.arange(min_R, inf_R + 1)
            )

            # Estimate prevalence and variance
            solver = optx.LBFGS(rtol=conv_rtol, atol=conv_atol)
            solver_y0 = jnp.array([jsp.special.logit(omega_hat), jnp.log(jnp.sqrt(sigma2_eta_hat))])
            solution = optx.minimise(
                lambda theta, _: self.__nll_omega__(theta, log_post_probs),
                solver=solver, y0=solver_y0, max_steps=max_iter_ga
            )

            omega_hat = jsp.special.expit(solution.value[0])
            sigma2_eta_hat = jnp.exp(solution.value[1])**2

            # Estimate change in parameters
            delta = jnp.abs(omega_hat_old - omega_hat)
            delta += jnp.abs(sigma2_eta_hat_old - sigma2_eta_hat)

            return omega_hat, sigma2_eta_hat, log_Pi_hat, delta, iter + 1

        def em_step_cond(value):

            _, _, _, delta, iter = value
            cond_1 = ~jnp.isclose(delta, 0.0, atol=conv_atol)
            cond_2 = iter < max_iter
            return cond_1 & cond_2

        omega_hat, sigma2_eta_hat, log_Pi_hat, _, iter = jax.lax.while_loop(
            em_step_cond, em_step, (omega_hat, sigma2_eta_hat, log_Pi_hat, jnp.inf, 0)
        )

        converged = iter < max_iter

        if converged:
            self.sum_stats.omega_hat = omega_hat
            self.sum_stats.sigma2_eta_hat = sigma2_eta_hat

        return converged
