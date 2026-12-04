r'''Empirical Bayes inference of the covariate values, $\eta$.

Each rare variant carrier has a latent covariate value $\eta_i$ that contributes to their
log-odds of being a case. Given only per-gene summary statistics, these values are not
identified individually, but they are constrained by the score and the Fisher
information at the null. This module places a scale mixture of normals prior on the
$\eta_i$, samples them with constrained Hamiltonian Monte Carlo (HMC)[^hmc], and fits the
prior by stochastic approximation expectation maximization (SAEM)[^saem].

Everything here is private except the option dataclasses, which configure the inference,
the named tuples, which carry state between steps, and `EBSummary` and `EBDiagnostics`,
which report on the sampler after the fact.

[^hmc]:
    Leimkuhler B and Reich S. Simulating Hamiltonian Dynamics.
    Cambridge University Press, 2005.
    <https://doi.org/10.1017/CBO9780511614118>

[^saem]:
    Kuhn E *et al.* Properties of the stochastic approximation EM algorithm with mini-batch sampling.
    *Statistics and Computing*. 30(6):1725-1739, 2020.
    <https://doi.org/10.1007/s11222-020-09968-0>
'''

from collections import namedtuple
from dataclasses import dataclass, field
from functools import partial

import arviz_stats as azs
import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
import scipy as sp

IntegratorState = namedtuple(
    'IntegratorState',
    ['eta', 'p', 'U', 'U_grad', 'newton_success']
)
r'''The state of the constrained leapfrog integrator.

Attributes:
    eta (jax.Array): The position, which is the vector of covariate values $\bm{\upeta}$.
    p (jax.Array): The momentum, which lies in the tangent space of the constraints.
    U (jax.Array): The potential energy at `eta`, which is $\infty$ if the last step
        failed.
    U_grad (jax.Array): The gradient of the potential energy at `eta`.
    newton_success (jax.Array): Whether every Newton solve so far has converged. Once
        this is false, the trajectory stops evolving.
'''


GeneSumStats = namedtuple(
    'GeneSumStats',
    ['A', 'R', 'S', 'V', 'mask']
)
r'''Per-gene summary statistics that constrain the covariate values.

The covariate values $\bm{\upeta}$ are not identified individually from summary statistics.
They are instead constrained to reproduce the score and the Fisher information at the
null,

\[
    A - S = \sum_{i=1}^R \sigma ( \eta_i ) \,, \quad V = \sum_{i=1}^R \sigma ( \eta_i ) [ 1 - \sigma ( \eta_i ) ] \,.
\]

Attributes:
    A (jax.Array): The number of carriers of the rare variant that are cases.
    R (jax.Array): The number of carriers of the rare variant, which is the minor allele count.
    S (jax.Array): The score at the null.
    V (jax.Array): The Fisher information at the null, which is the reciprocal of the
        squared standard error.
    mask (jax.Array): An indicator over the padded axis of length `R_max`, which is one
        for the first `R` entries and zero elsewhere.
'''


Parameters = namedtuple(
    'Parameters',
    ['mu', 'upsilon']
)
r'''The parameters of the scale mixture of normals prior on the covariate values.

The prior on each covariate value is

\[
    \eta_i \overset{\mathrm{iid}}{\sim} \sum_{k=1}^K \upsilon_k \, \mathcal{N} ( \mu, \sigma^2_k ) \,,
\]

over a fixed grid of scales $\sigma_k$.

Attributes:
    mu (jax.Array): The shared location $\mu$ of the mixture components.
    upsilon (jax.Array): The mixture weights $\bm{\upupsilon}$, one per grid scale, which sum
        to one.
'''


SamplerTrace = namedtuple(
    'SamplerTrace',
    ['eta_samples', 'accept_prob', 'step_size', 'start_error']
)
r'''What one run of the sampler produced for one gene.

Attributes:
    eta_samples (jax.Array): The samples of the covariate values, of shape
        `(num_samples, R_max)`. Warmup samples are discarded.
    accept_prob (jax.Array): The acceptance probability at each sampling iteration, of
        length `num_samples`.
    step_size (jax.Array): The step size that dual averaging settled on during warmup,
        which is then held fixed for every sampling iteration. A step size that has
        collapsed cannot be recovered from the samples alone, so it is reported here.
    start_error (jax.Array): The squared norm of the constraints at the starting point,
        which is where the run began rather than where it ended. A run that started off
        the constraint surface cannot recover, since the integrator only preserves
        constraints that already hold.
'''


EBSummary = namedtuple(
    'EBSummary',
    ['accept_prob', 'step_size', 'start_error']
)
r'''How the sampler behaved on each gene in each study, reduced to one number each.

Returned by `score.ScoreRVLRS.log_likelihood_eb` alongside the log-likelihood on every
call, including the default one that keeps no draws.

With several studies, every field has one row per study, in the order the studies were
passed to `score.ScoreRVLRS`, and one column per gene, in the same order as the rows of
the log-likelihood that was returned alongside this summary. An entry is NaN where a
study does not report a gene, since that gene was never sampled there. With a single
study, every field has one entry per gene, with no study axis.

Attributes:
    accept_prob (jax.Array): The acceptance probability, averaged over the sampling
        iterations and the chains, of shape `(n_studies, n_genes)`, or of length
        `n_genes` with a single study. A gene far below the target acceptance rate of
        `HMCOptions.target_accept` did not warm up properly.
    step_size (jax.Array): The smallest step size that dual averaging settled on across
        the chains of a gene, of shape `(n_studies, n_genes)`, or of length `n_genes`
        with a single study. The minimum is taken because a single collapsed chain is
        enough to spoil the average over chains that the likelihood is built from.
    start_error (jax.Array): The largest squared norm of the constraints at a chain's
        starting point across the chains of a gene, of shape `(n_studies, n_genes)`, or
        of length `n_genes` with a single study. The maximum is taken for the same
        reason. A chain that began off the constraint surface cannot recover, and its
        step size collapses instead of failing outright, so this is worth checking
        before anything derived from the draws. Compare it against
        `HMCFeasibleStartOptions.tol`.
'''


@jax.tree_util.register_dataclass
@dataclass
class UnimodalUpsilonInitOptions:

    r'''Options for initializing the mixture weights.

    The mixture weights are initialized by fitting a unimodal sequence to the density of
    an inverse gamma scale mixture, which corresponds to a $t$ distribution.

    Attributes:
        n_components (int): The number of mixture components, which is the size of the
            grid of scales.
        scale_factor (int): The half-width of the grid of variances, in log units,
            around the estimated covariate variance.
        t_dof (int): The degrees of freedom of the target $t$ distribution, which must
            exceed two, since a $t$ distribution has no finite variance at or below that
            and there would be nothing for the scale mixture to match.
        max_steps (int): The maximum number of optimization steps.
        tol (float): The convergence tolerance for the optimizer.
    '''

    n_components : int = 10
    scale_factor : int = 2
    t_dof : int = 3
    max_steps : int = 500
    tol : float = 1E-12


@jax.tree_util.register_dataclass
@dataclass
class CheckConvergenceOptions:

    r'''Options for the convergence check on the prior parameters.

    Convergence is declared when the relative change between two consecutive,
    non-overlapping windows of the parameter history is small for several iterations in a
    row.

    Attributes:
        window (int): The number of iterations averaged in each window.
        tol_mu (float): The relative tolerance on the location $\mu$.
        tol_upsilon (float): The relative tolerance on the mixture weights $\bm{\upupsilon}$,
            taken over the largest component-wise change.
        min_consecutive (int): The number of consecutive iterations that must satisfy
            both tolerances.
        rel_jitter (float): A small value added to the denominator of the relative
            differences for numerical stability.
    '''

    window : int = field(default=12, metadata={'static': True})
    tol_mu : float = 1E-3
    tol_upsilon : float = 5E-3
    min_consecutive : int = field(default=3, metadata={'static': True})
    rel_jitter : float = 1E-8


@jax.tree_util.register_dataclass
@dataclass
class EMUpdateOptions:

    r'''Options for the stochastic approximation expectation maximization updates.

    The sufficient statistics are smoothed with a Robbins-Monro step size that is held
    constant for an initial burn-in and then decayed,

    \[
        \gamma_i = \frac{\texttt{step\_size\_scale}}{i^{\texttt{step\_size\_power}}} \,.
    \]

    Attributes:
        init_no_decay_steps (int): The number of initial iterations during which the
            step size is held constant.
        step_size_power (float): The exponent controlling how fast the step size decays.
        step_size_scale (float): The scale of the step size.
    '''

    init_no_decay_steps : int = 100
    step_size_power : float = 1.0
    step_size_scale : float = 1.0


@jax.tree_util.register_dataclass
@dataclass
class HMCInitStepSizeOptions:

    r'''Options for the initial HMC step size search.

    The step size is repeatedly doubled or halved until the change in the Hamiltonian
    after a single leapfrog step crosses $\log 2$, which is used in NUTS[^nuts].

    [^nuts]:
        Hoffman M and Gelman A. The No-U-Turn Sampler: Adaptively Setting Path Lengths in Hamiltonian Monte Carlo.
        *Journal of Machine Learning Research*. 15(47):1593-1623, 2014.
        <http://jmlr.org/papers/v15/hoffman14a.html>

    Attributes:
        init_guess (float): The starting step size.
        max_steps (int): The maximum number of doubling or halving steps.
    '''

    init_guess : float = 0.01
    max_steps : int = 50


@jax.tree_util.register_dataclass
@dataclass
class HMCIntegratorOptions:

    r'''Options for the Newton solve inside the constrained leapfrog integrator.

    Attributes:
        tol (float): The tolerance on the largest absolute constraint violation.
        max_steps (int): The maximum number of Newton steps per leapfrog step.
    '''

    tol : float = 1E-10
    max_steps : int = 30


@jax.tree_util.register_dataclass
@dataclass
class HMCFeasibleStartOptions:

    r'''Options for finding a feasible starting point for HMC.

    A starting point is found by damped Gauss-Newton projection onto the constraint
    surface, with each step capped in length and then shortened by a backtracking line
    search on the squared norm of the constraints.

    Attributes:
        max_steps (int): The maximum number of Gauss-Newton steps.
        n_backtrack_iter (int): The maximum number of backtracking steps per
            Gauss-Newton step.
        backtrack_factor (float): The factor by which the step length shrinks on each
            backtracking step.
        damping (float): The Levenberg damping, as a fraction of the trace of the Gram
            matrix. This keeps the solve conditioned for a gene whose Fisher information
            is close to the largest its carrier count allows, where the two constraint
            gradients become nearly parallel.
        max_step (float): The largest change in any one covariate value that a single
            Gauss-Newton step may make, before the line search. This matters most for a 
            gene whose Fisher information is close to the smallest its score allows.
        tol (float): The tolerance on the squared norm of the constraints.
        init_jitter (float): The standard deviation of the noise added to the starting
            point, which is otherwise constant across rare variant carriers.
        pi_clip (float): The amount of tolerance below which the initial value of pi 
            is clipped.
    '''

    max_steps : int = 100
    n_backtrack_iter : int = 30
    backtrack_factor : float = 0.5
    damping : float = 1E-4
    max_step : float = 2.0
    tol : float = 1E-16
    init_jitter : float = 5E-2
    pi_clip : float = 1E-12


@jax.tree_util.register_dataclass
@dataclass
class HMCOptions:

    r'''Options for sampling the covariate values with constrained HMC.

    The step size is tuned during warmup by dual averaging[^nuts], and the number of leapfrog
    steps is drawn uniformly up to `max_steps` at each iteration.

    [^nuts]:
        Hoffman M and Gelman A. The No-U-Turn Sampler: Adaptively Setting Path Lengths in Hamiltonian Monte Carlo.
        *Journal of Machine Learning Research*. 15(47):1593-1623, 2014.
        <http://jmlr.org/papers/v15/hoffman14a.html>

    Attributes:
        num_warmup (int): The number of warmup iterations, which are discarded.
        num_samples (int): The number of samples retained after warmup.
        max_steps (int): The largest number of leapfrog steps per trajectory.
        target_accept (float): The acceptance probability targeted by dual averaging.
        da_gamma (float): The dual averaging shrinkage parameter.
        da_t_0 (float): The dual averaging iteration offset, which damps early updates.
        da_lambda (float): The dual averaging forgetting rate.
        hmc_init_step_size_options (HMCInitStepSizeOptions): Options for the initial
            step size search.
        hmc_integrator_options (HMCIntegratorOptions): Options for the constrained
            leapfrog integrator.
        hmc_feasible_start_options (HMCFeasibleStartOptions): Options for finding a
            feasible starting point.
    '''

    num_warmup : int = field(default=200, metadata={'static': True})
    num_samples : int = field(default=100, metadata={'static': True})
    max_steps : int = 40
    target_accept : float = 0.8
    da_gamma : float = 0.05
    da_t_0 : float = 10.0
    da_lambda : float = 0.75
    hmc_init_step_size_options : HMCInitStepSizeOptions = field(default_factory=HMCInitStepSizeOptions)
    hmc_integrator_options : HMCIntegratorOptions = field(default_factory=HMCIntegratorOptions)
    hmc_feasible_start_options : HMCFeasibleStartOptions = field(default_factory=HMCFeasibleStartOptions)


@jax.tree_util.register_dataclass
@dataclass
class EBOptions:

    r'''Options for the full empirical Bayes fit of the covariate values.

    Attributes:
        unimodal_upsilon_init_options (UnimodalUpsilonInitOptions): Options for
            initializing the mixture weights.
        check_convergence_options (CheckConvergenceOptions): Options for the convergence
            check on the prior parameters.
        em_update_options (EMUpdateOptions): Options for the expectation maximization
            updates.
        hmc_options (HMCOptions): Options for sampling the covariate values.
    '''

    unimodal_upsilon_init_options : UnimodalUpsilonInitOptions = field(default_factory=UnimodalUpsilonInitOptions)
    check_convergence_options : CheckConvergenceOptions = field(default_factory=CheckConvergenceOptions)
    em_update_options : EMUpdateOptions = field(default_factory=EMUpdateOptions)
    hmc_options : HMCOptions = field(default_factory=HMCOptions)


_DEFAULT_EB_OPTIONS = EBOptions()


class EBDiagnostics:

    r'''Sampler diagnostics of one study from `score.ScoreRVLRS.log_likelihood_eb`.

    Returned only when `score.ScoreRVLRS.log_likelihood_eb` is called with
    `return_diagnostics=True`, as one object per study, or as a single object when there
    is a single study. Each covers only the genes its
    study reports, so that every gene here has draws. Genes are indexed positionally,
    in the order they appear among the rows of the log-likelihood returned alongside
    these diagnostics, and `gene_mask` holds the index of each one into
    `score.ScoreRVLRS.marker`.

    The covariate value draws are the expensive part of these diagnostics, since a gene
    contributes `num_chains` by `num_samples` by `R_max` floats. They are therefore left
    padded to the stratum width `R_max` and grouped by stratum, which is how the sampler
    computes them, rather than trimmed to each gene's true carrier count. Use
    `eta_samples_for_gene` to recover the trimmed draws for one gene. The acceptance
    probabilities and the tuned step sizes are small, so they are held densely with one
    row per gene.

    The attributes below hold what the sampler produced, as the `jax` arrays it produced
    them in. The statistics computed from them are host-side analysis, and are returned as
    `numpy` arrays.

    The mixing is summarized by `rhat` and `ess`, with `converged` folding both into a
    single verdict per gene. Both statistics come from `arviz_stats`[^arviz], in their rank
    normalized split forms[^rhat], which are computed on split chains and so stay
    informative even when `num_chains` is one, though running more chains makes them far
    more sensitive to a sampler that has settled in the wrong place. Note that the score
    and the Fisher information are pinned by the constraints and so are constant across
    draws; they carry no information about mixing, and the coordinates are what have to be
    checked.

    [^arviz]:
        Kumar R *et al.* ArviZ a unified library for exploratory analysis of Bayesian models in Python.
        *Journal of Open Source Software*. 4(33):1143, 2019.
        <https://doi.org/10.21105/joss.01143>

    [^rhat]:
        Vehtari A *et al.* Rank-normalization, Folding, and Localization: An Improved $\hat{R}$ for Assessing Convergence of MCMC.
        *Bayesian Analysis*. 16(2):667-718, 2021.
        <https://doi.org/10.1214/20-BA1221>

    Attributes:
        gene_mask (jax.numpy.array): The genes these diagnostics describe, as indices
            into `score.ScoreRVLRS.marker`, of length `n_genes`.
        R (jax.numpy.array): The true number of carriers of each gene, of length
            `n_genes`.
        R_max (jax.numpy.array): The padded number of carriers of each gene, which is
            the width of its stratum, of length `n_genes`.
        accept_prob (jax.numpy.array): The acceptance probability at each sampling
            iteration, of shape `(n_genes, num_chains, num_samples)`.
        step_size (jax.numpy.array): The step size that dual averaging settled on during
            warmup, of shape `(n_genes, num_chains)`.
        start_error (jax.numpy.array): The squared norm of the constraints at each
            chain's starting point, of shape `(n_genes, num_chains)`. A chain that began
            off the constraint surface cannot recover, and its step size collapses
            instead of failing outright, so this is worth checking before anything
            derived from the draws. Compare it against
            `HMCFeasibleStartOptions.tol`.
        num_chains (int): The number of independent chains run per gene.
        num_samples (int): The number of samples retained per chain.
    '''

    def __init__(self, gene_mask, R, R_max, accept_prob, step_size, start_error, eta_samples, stratum_genes):

        r'''Initializes the diagnostics.

        This is constructed by `score.ScoreRVLRS.log_likelihood_eb` and is not intended
        to be built by hand.

        Args:
            gene_mask (jax.numpy.array): The genes described, as indices into
                `score.ScoreRVLRS.marker`.
            R (jax.numpy.array): The true number of carriers of each gene.
            R_max (jax.numpy.array): The padded number of carriers of each gene.
            accept_prob (jax.numpy.array): The per-iteration acceptance probabilities.
            step_size (jax.numpy.array): The tuned step size of each chain.
            start_error (jax.numpy.array): The constraint residual at each chain's
                starting point.
            eta_samples (dict): The covariate value draws of each stratum, keyed by the
                padded carrier count, each of shape
                `(stratum_size, num_chains, num_samples, R_max)`.
            stratum_genes (dict): The positional gene indices in each stratum, keyed by
                the padded carrier count, in the order they appear in `eta_samples`.
        '''

        self.gene_mask = gene_mask
        self.R = R
        self.R_max = R_max
        self.accept_prob = accept_prob
        self.step_size = step_size
        self.start_error = start_error
        self.eta_samples = eta_samples
        self.stratum_genes = stratum_genes

        self.num_chains = accept_prob.shape[1]
        self.num_samples = accept_prob.shape[2]

        # Positional gene index to its stratum and its row within that stratum, so that
        # a single gene can be pulled out of the padded per-stratum arrays
        self._locate = {}
        for R_max_stratum, genes in stratum_genes.items():
            for row, gene in enumerate(np.asarray(genes)):
                self._locate[gene] = (R_max_stratum, row)

    def __repr__(self):

        r'''A summary of the genes and chains the diagnostics describe.'''

        return (
            f'{type(self).__name__}(n_genes={self.gene_mask.shape[0]}, '
            f'n_strata={len(self.stratum_genes)}, num_chains={self.num_chains}, '
            f'num_samples={self.num_samples})'
        )

    @property
    def n_genes(self) -> int:

        r'''The number of genes described.'''

        return self.R.shape[0]

    @property
    def strata(self) -> list:

        r'''The padded carrier counts of the strata, in ascending order.'''

        return sorted(self.eta_samples)

    def eta_samples_for_gene(self, i):

        r'''Returns the covariate value draws for one gene, trimmed to its carriers.

        Args:
            i (int): The positional index of the gene among those these diagnostics
                describe. Its index into `score.ScoreRVLRS.marker` is `gene_mask[i]`.

        Returns:
            eta_samples (jax.numpy.array): The draws, of shape
                `(num_chains, num_samples, R)`. The padded coordinates, which are drawn
                from the prior but are unconstrained, are dropped.
        '''

        R_max_stratum, row = self._locate[i]
        return self.eta_samples[R_max_stratum][row, :, :, :self.R[i]]

    def rhat_for_gene(self, i):

        r'''Returns the potential scale reduction factor for one gene.

        The rank normalized split statistic of `arviz_stats.rhat`, reported per coordinate.
        Values close to one indicate that the sampler has mixed; a common threshold is
        1.01.

        `arviz_stats` needs two chains to form a between-chain variance, so a single chain is
        split in half here and its halves are passed as two chains. This is what makes
        the statistic available on the default path of one chain per gene, and it is what
        makes it sensitive to a chain that drifts rather than only to chains that
        disagree.

        Args:
            i (int): The positional index of the gene among those these diagnostics
                describe. Its index into `score.ScoreRVLRS.marker` is `gene_mask[i]`.

        Returns:
            rhat (numpy.ndarray): The statistic for each carrier coordinate, of length
                `R`. The padded coordinates are dropped, and a coordinate that never
                moved, or a chain too short to split, gives `nan`.
        '''

        draws = np.asarray(self.eta_samples_for_gene(i))

        if draws.shape[0] == 1:
            num_samples = draws.shape[1]
            half = num_samples // 2
            draws = np.concatenate([draws[:, :half], draws[:, num_samples - half:]], axis=0)

        # A coordinate that never moved has no statistic, and arviz_stats divides by its zero
        # variance rather than refusing it
        with np.errstate(divide='ignore', invalid='ignore'):
            rhat = np.asarray(azs.rhat(draws))

        return rhat

    def ess_for_gene(self, i):

        r'''Returns the bulk effective sample size for one gene.

        The bulk statistic of `arviz_stats.ess`, reported per coordinate.

        Args:
            i (int): The positional index of the gene among those these diagnostics
                describe. Its index into `score.ScoreRVLRS.marker` is `gene_mask[i]`.

        Returns:
            ess (numpy.ndarray): The effective sample size of each carrier coordinate, of
                length `R`. The padded coordinates are dropped, and a coordinate that
                never moved gives `nan`. Compare it against
                `num_chains * num_samples`, which is what independent draws would give.
        '''

        draws = np.asarray(self.eta_samples_for_gene(i))

        with np.errstate(divide='ignore', invalid='ignore'):
            ess = np.asarray(azs.ess(draws))

        # A coordinate that never moved is reported by arviz_stats as worth every draw,
        # rather than as having no statistic at all, so it is refused here. It has to be
        # caught on the raw draws, since the collapse is exact
        flat = draws.reshape(-1, draws.shape[-1])
        static = flat.max(axis=0) == flat.min(axis=0)

        return np.where(static, np.nan, ess)

    def rhat(self):

        r'''Returns the worst potential scale reduction factor of each gene.

        Reduces `rhat_for_gene` over the coordinates of a gene by taking the maximum,
        since a gene has mixed only once every one of its coordinates has. Coordinates
        with no statistic are ignored, and a gene where none of them have one gives `nan`.

        Returns:
            rhat (numpy.ndarray): The largest statistic of each gene, of length
                `n_genes`. A gene whose chains froze at different points gives `inf`,
                which is a verdict rather than a missing value, and which no threshold in
                `converged` passes.
        '''

        worst = []

        for i in range(self.n_genes):

            # Reducing over only the coordinates that have a statistic, and reporting
            # nothing for a gene where none of them do. An infinite statistic is kept,
            # since it says the chains disagree on a coordinate that none of them moved
            values = self.rhat_for_gene(i)
            values = values[~np.isnan(values)]

            worst.append(values.max() if values.size > 0 else np.nan)

        return np.asarray(worst)

    def ess(self):

        r'''Returns the worst bulk effective sample size of each gene.

        Reduces `ess_for_gene` over the coordinates of a gene by taking the minimum,
        which is the coordinate that the draws are least informative about. Coordinates
        that never moved are ignored, and a gene whose coordinates all sat still gives
        `nan`.

        Returns:
            ess (numpy.ndarray): The smallest effective sample size of each gene, of
                length `n_genes`.
        '''

        worst = []

        for i in range(self.n_genes):

            values = self.ess_for_gene(i)
            values = values[~np.isnan(values)]

            worst.append(values.min() if values.size > 0 else np.nan)

        return np.asarray(worst)

    def converged(self, max_rhat=1.01, min_ess=100.0):

        r'''Returns whether the sampler mixed on each gene.

        A gene passes when every coordinate is below the threshold on the potential scale
        reduction factor and above the threshold on the effective sample size. A gene
        whose statistics are undefined or infinite never passes, however permissive the
        thresholds, since in both cases its chains did not explore.

        Args:
            max_rhat (float): The largest acceptable potential scale reduction factor.
            min_ess (float): The smallest acceptable effective sample size.

        Returns:
            converged (numpy.ndarray): Whether each gene passed, of length `n_genes`.
                A gene that failed should be resampled with a longer warmup or more
                samples rather than trusted.
        '''

        rhat = self.rhat()
        ess = self.ess()

        passed = (rhat <= max_rhat) & (ess >= min_ess)

        return passed & np.isfinite(rhat) & np.isfinite(ess)

    def mean_accept_prob(self):

        r'''Returns the mean acceptance probability of each chain.

        Returns:
            mean_accept_prob (jax.numpy.array): The mean over sampling iterations, of
                shape `(n_genes, num_chains)`. A gene far below the target acceptance
                rate of `HMCOptions.target_accept` did not warm up properly.
        '''

        return self.accept_prob.mean(axis=-1)

@jax.jit
def _constraints(eta, phi):

    r'''Returns the constraint violations for a vector of covariate values.

    The covariate values must reproduce the score and the Fisher information at the
    null. The constraints are

    \[
        \mathbf{g} ( \mathbf{q} ) = \begin{bmatrix}
            \mathbf{1}^\top \bm{\upsigma} ( \mathbf{q} ) - A + S \\
            \bm{\upsigma} ( \mathbf{q} )^\top [ \mathbf{1} - \bm{\upsigma} ( \mathbf{q} ) ] - V
        \end{bmatrix} \,, \quad \mathbf{g} ( \mathbf{q} ) = \mathbf{0} \,.
    \]

    Args:
        eta (jax.Array): The vector of covariate values ($\mathbf{q}$), of length `R_max`.
        phi (GeneSumStats): The summary statistics for the gene.

    Returns:
        g (jax.Array): The two constraint violations, which are zero on the constraint
            surface.
    '''

    pi = jsp.special.expit(eta) * phi.mask
    return jnp.array([
        jnp.sum(pi) - (phi.A - phi.S),
        jnp.sum(pi * (1 - pi)) - phi.V
    ])


@jax.jit
def _constraints_vjp(eta, v, phi):

    r'''Returns a vector-Jacobian product of the constraints.

    Computes $\mathbf{G} (\mathbf{q})^\top \mathbf{v}$, where $\mathbf{G}$ is the Jacobian of 
    the constraints. This maps a vector of constraint-space coefficients onto the space 
    of covariate values, and is used to project momenta and to apply Lagrange multipliers.

    Args:
        eta (jax.Array): The vector of covariate values ($\mathbf{q}$) at which the Jacobian 
            is taken.
        v (jax.Array): The constraint-space vector ($\mathbf{v}$), with one entry per constraint.
        phi (GeneSumStats): The summary statistics for the gene.

    Returns:
        result (jax.Array): The product $\mathbf{G}(\mathbf{q})^\top \mathbf{v}$, of length `R_max`.
    '''

    _, vjp_fn = jax.vjp(partial(_constraints, phi=phi), eta)
    result, = vjp_fn(v)
    return result


@jax.jit
def _constraints_jvp(eta, v, phi):

    r'''Returns a Jacobian-vector product of the constraints.

    Computes $\mathbf{G} (\mathbf{q}) \mathbf{v}$, where $\mathbf{G}$ is the Jacobian of the 
    constraints. This maps a vector in the space of covariate values onto constraint space.

    Args:
        eta (jax.Array): The vector of covariate values ($\mathbf{q}$) at which the Jacobian 
            is taken.
        v (jax.Array): The vector to push forward ($\mathbf{v}$), of length `R_max`.
        phi (GeneSumStats): The summary statistics for the gene.

    Returns:
        result (jax.Array): The product $\mathbf{G}(\mathbf{q}) \mathbf{v}$, with one entry 
            per constraint.
    '''

    _, result = jax.jvp(partial(_constraints, phi=phi), (eta,), (v,))
    return result


@jax.jit
def _constraints_jac_gram(eta_l, eta_r, phi, n_constraints=2):

    r'''Returns the Gram matrix of the constraint Jacobians at two points.

    Computes $\mathbf{G}(\mathbf{q}_l) \mathbf{G}(\mathbf{q}_r)^\top$, the small square 
    matrix that appears in the Newton solves and momentum projections.

    Args:
        eta_l (jax.Array): The covariate values for the left Jacobian ($\mathbf{q}_l$).
        eta_r (jax.Array): The covariate values for the right Jacobian ($\mathbf{q}_r$).
        phi (GeneSumStats): The summary statistics for the gene.
        n_constraints (int): The number of constraints.

    Returns:
        cols (jax.Array): The Gram matrix, of shape `(n_constraints, n_constraints)`.
    '''

    def col(i):
        e_i = jnp.zeros(n_constraints).at[i].set(1.0)
        row_i = _constraints_vjp(eta_r, e_i, phi)
        return _constraints_jvp(eta_l, row_i, phi)

    cols = jnp.stack([col(i) for i in range(n_constraints)], axis=1)
    return cols


@jax.jit
def _potential(eta, theta, sigma_grid, phi):

    r'''Returns the potential energy of a vector of covariate values.

    The potential energy is the negative log density of the covariate values under the
    scale mixture of normals prior,

    \[
        U(\mathbf{q}) = - \sum_{i=1}^{R} \log \sum_{k=1}^K \upsilon_k \, \mathcal{N}
        (q_i ; \mu, \sigma_k^2) + \frac{1}{2} \log \det \left[ \mathbf{G} ( \mathbf{q} )
        \mathbf{G} ( \mathbf{q} )^\top \right] \,,
    \]

    where $\mathbf{G}$ is the Jacobian of the constraints.

    Args:
        eta (jax.Array): The vector of covariate values, of length `R_max`.
        theta (Parameters): The parameters of the prior.
        sigma_grid (jax.Array): The grid of mixture scales $\{ \sigma_k \}_{k=1}^K$.
        phi (GeneSumStats): The summary statistics for the gene.

    Returns:
        U (jax.Array): The potential energy, as a scalar.
    '''

    log_prob_components = jsp.stats.norm.logpdf(eta[:, None], loc=theta.mu, scale=sigma_grid[None, :])
    log_prob_components += jnp.log(theta.upsilon)[None, :]
    neg_log_prob = -jsp.special.logsumexp(log_prob_components, axis=-1).sum()
    _, log_det_gram = jnp.linalg.slogdet(_constraints_jac_gram(eta, eta, phi))
    return neg_log_prob + 0.5 * log_det_gram


_potential_grad = jax.grad(_potential)
r'''The gradient of the potential energy with respect to the covariate values.'''


@jax.jit
def _hamiltonian(eta, p, theta, sigma_grid, phi):

    r'''Returns the Hamiltonian of a position and momentum.

    The Hamiltonian is the sum of the potential and kinetic energies, using an identity
    mass matrix,

    \[
        H(\mathbf{q}, \mathbf{p}) = \frac{1}{2} \mathbf{p}^\top \mathbf{p} + U(\mathbf{q}) \,.
    \]

    Args:
        eta (jax.Array): The position ($\mathbf{q}$), which is the vector of covariate values.
        p (jax.Array): The momentum ($\mathbf{p}$), of length `R_max`.
        theta (Parameters): The parameters of the prior.
        sigma_grid (jax.Array): The grid of mixture scales $\{ \sigma_k \}_{k=1}^K$.
        phi (GeneSumStats): The summary statistics for the gene.

    Returns:
        H (jax.Array): The Hamiltonian, as a scalar.
    '''

    return _potential(eta, theta, sigma_grid, phi) + 0.5 * jnp.sum(p**2)


@partial(jax.jit, static_argnames='R_max')
def _get_feasible_start(
    key, phi, R_max, options
):

    r'''Returns a starting point that satisfies the constraints.

    HMC must begin on the constraint surface, since the integrator can only preserve
    constraints that already hold. Starting from a constant vector implied by the mean
    carrier probability, plus a small amount of noise, this projects onto the surface by
    damped Gauss-Newton.

    Each step solves

    \[
        \left[ \mathbf{J} \mathbf{J}^\top + \lambda \, \mathrm{Tr} \left( \mathbf{J}
        \mathbf{J}^\top \right) \mathbf{I} \right] \bm{\upmu} = - \mathbf{g}
        ( \bm{\upeta} ) \,, \quad \bm{\upeta} \leftarrow \bm{\upeta} + t \,
        \mathbf{J}^\top \bm{\upmu} \,,
    \]

    where $\mathbf{J}$ is the Jacobian of the constraints and $t$ comes from a
    backtracking line search on the squared norm. The step is first scaled down, if
    needed, so that no covariate value moves by more than `max_step`. That matters because
    a gene whose Fisher information is close to $R \bar{p} ( 1 - \bar{p} )$, the largest
    its carrier count allows, has a nearly degenerate constraint Jacobian, on which
    steepest descent stalls far from the surface. The Levenberg damping is what keeps
    the solve conditioned there. The cap on the step is what stops the first steps from
    saturating the carrier probabilities at zero or one, which a gene whose Fisher
    information is close to the smallest its score allows is prone to. The line search
    is what stops a step from increasing the residual.

    The residual is returned rather than checked, because a starting point that is off
    the surface does not fail loudly. The step size search collapses instead, and the
    chain then freezes in place while still reporting a finite likelihood.

    Args:
        key (jax.Array): The key used to jitter the starting point.
        phi (GeneSumStats): The summary statistics for the gene.
        R_max (int): The padded number of carriers, which must be static.
        options (EBOptions): The options for the fit.

    Returns:
        eta (jax.Array): The starting point, of length `R_max`.
        n_iter (jax.Array): The number of Gauss-Newton steps taken.
        error (jax.Array): The squared norm of the constraints at `eta`. This is below
            `tol` when the search converged, and the starting point is only feasible if
            it is.
    '''

    f_opt = options.hmc_options.hmc_feasible_start_options

    mean_pi = jnp.clip((phi.A - phi.S) / phi.R, f_opt.pi_clip, 1 - f_opt.pi_clip)
    eta_0 = jsp.special.logit(mean_pi) + f_opt.init_jitter * jax.random.normal(key, shape=R_max)

    def loss(eta):
        return jnp.sum(_constraints(eta, phi)**2)

    def stopping_condition(state):
        eta, i = state
        return jnp.logical_and(loss(eta) > f_opt.tol, i < f_opt.max_steps)

    def gauss_newton_step(state):

        eta, i = state
        loss_val = loss(eta)

        g = _constraints(eta, phi)
        gram = _constraints_jac_gram(eta, eta, phi)
        gram += f_opt.damping * jnp.trace(gram) * jnp.eye(gram.shape[0])

        step = _constraints_vjp(eta, jnp.linalg.solve(gram, -g), phi)
        step *= jnp.minimum(1.0, f_opt.max_step / jnp.max(jnp.abs(step)))

        def backtrack_stopping_condition(state):
            t, j = state
            return jnp.logical_and(loss(eta + t * step) >= loss_val, j < f_opt.n_backtrack_iter)

        def backtrack_body(state):
            t, j = state
            return (t * f_opt.backtrack_factor, j + 1)

        t, _ = jax.lax.while_loop(backtrack_stopping_condition, backtrack_body, (1.0, 0))

        return (eta + t * step, i + 1)

    eta, n_iter = jax.lax.while_loop(stopping_condition, gauss_newton_step, (eta_0, 0))

    return eta, n_iter, loss(eta)


@jax.jit
def _integrator(state, dt, phi, theta, sigma_grid, options, n_constraints=2):

    r'''Returns the state after one constrained leapfrog step.

    Takes a single constrained step, which is leapfrog with the constraints enforced at both
    the position and the momentum update. The position half-step requires solving for
    the Lagrange multipliers that keep the new position on the constraint surface, which
    is done by Newton iteration; the momentum half-step projects the momentum back into
    the tangent space, which is a single linear solve.

    If the Newton solve fails to converge, the step is rejected and the state is left
    unchanged with infinite potential energy, so the trajectory will be rejected by the
    Metropolis correction.

    Args:
        state (IntegratorState): The current state of the integrator.
        dt (jax.Array): The step size.
        phi (GeneSumStats): The summary statistics for the gene.
        theta (Parameters): The parameters of the prior.
        sigma_grid (jax.Array): The grid of mixture scales $\{ \sigma_k \}_{k=1}^K$.
        options (EBOptions): The options for the fit.
        n_constraints (int): The number of constraints.

    Returns:
        state (IntegratorState): The state after the step, which is the previous state
            if the Newton solve failed.
    '''

    f_opt = options.hmc_options.hmc_integrator_options

    eta_n, p_n, _, U_grad, newton_success = state

    ### Constrained Leapfrog Step 1

    # Returns the current estimating equations value, p_bar_n, and eta_np1
    def newton_state(lmb):

        p_bar_n = p_n - (dt / 2) * _constraints_vjp(eta_n, lmb, phi)

        eta_np1 = eta_n + dt * p_bar_n
        eta_np1 -= (dt**2 / 2) * U_grad

        g_eta_np1 = _constraints(eta_np1, phi)

        return g_eta_np1, p_bar_n, eta_np1

    # Checks if the estimating equations are close to zero
    def stopping_condition(carry):

        _, g_eta_np1, _, _, i = carry
        return jnp.logical_and(jnp.max(jnp.abs(g_eta_np1)) > f_opt.tol, i < f_opt.max_steps)

    # Takes one newton step and updates the state
    def newton_step(carry):

        lmb, g_eta_np1, p_bar_n, eta_np1, i = carry

        J = -(dt**2 / 2) * _constraints_jac_gram(eta_np1, eta_n, phi)
        delta_lmb = jnp.linalg.solve(J, -g_eta_np1)
        lmb += delta_lmb

        g_eta_np1, p_bar_n, eta_np1 = newton_state(lmb)
        return (lmb, g_eta_np1, p_bar_n, eta_np1, i + 1)
        
    lmb_0 = jnp.zeros(n_constraints)
    g_eta_np1, p_bar_n, eta_np1 = newton_state(lmb_0)
    _, g_eta_np1, p_bar_n, eta_np1, _ = jax.lax.while_loop(
        stopping_condition, newton_step, (lmb_0, g_eta_np1, p_bar_n, eta_np1, 0)
    )
    newton_success &= jnp.max(jnp.abs(g_eta_np1)) <= f_opt.tol

    ### Constrained Leapfrog Step 2

    U_grad_np1 = _potential_grad(eta_np1, theta, sigma_grid, phi)
    p_bar_np1 = p_bar_n - (dt / 2) * U_grad
    p_bar_np1 -= (dt / 2) * U_grad_np1

    lin_lhs = (dt / 2) * _constraints_jac_gram(eta_np1, eta_np1, phi)
    lin_rhs = _constraints_jvp(eta_np1, p_bar_np1, phi)
    lmb_np1 = jnp.linalg.solve(lin_lhs, lin_rhs)

    p_np1 = p_bar_np1 - (dt / 2) * _constraints_vjp(eta_np1, lmb_np1, phi)

    ### Evolve system

    eta_out = jnp.where(newton_success, eta_np1, eta_n)
    p_out = jnp.where(newton_success, p_np1, p_n)
    U_out = jnp.where(newton_success, _potential(eta_np1, theta, sigma_grid, phi), jnp.inf)
    U_grad_out = jnp.where(newton_success, U_grad_np1, U_grad)

    return IntegratorState(eta_out, p_out, U_out, U_grad_out, newton_success)


@jax.jit
def _integrator_trajectory(state, dt, phi, theta, sigma_grid, steps, options):

    r'''Returns the state after a trajectory of constrained leapfrog steps.

    Args:
        state (IntegratorState): The initial state of the integrator.
        dt (jax.Array): The step size.
        phi (GeneSumStats): The summary statistics for the gene.
        theta (Parameters): The parameters of the prior.
        sigma_grid (jax.Array): The grid of mixture scales $\{ \sigma_k \}_{k=1}^K$.
        steps (jax.Array): The number of leapfrog steps to take.
        options (EBOptions): The options for the fit.

    Returns:
        state (IntegratorState): The state at the end of the trajectory.
    '''

    def integrator_step(_, state):
        return _integrator(state, dt, phi, theta, sigma_grid, options)

    state = jax.lax.fori_loop(0, steps, integrator_step, state)
    return state


@partial(jax.jit, static_argnames='R_max')
def _sample_tangent_momentum(key, eta, phi, R_max):

    r'''Returns a momentum drawn from the tangent space of the constraints.

    A standard normal momentum is drawn and then projected onto the tangent space of the
    constraint surface at `eta`, so that the trajectory it generates stays on the
    surface.

    Args:
        key (jax.Array): The key used to draw the momentum.
        eta (jax.Array): The position at which the tangent space is taken.
        phi (GeneSumStats): The summary statistics for the gene.
        R_max (int): The padded number of carriers, which must be static.

    Returns:
        p (jax.Array): The projected momentum, of length `R_max`.
    '''

    p = jax.random.normal(key, shape=R_max)
    lmb = jnp.linalg.solve(
        _constraints_jac_gram(eta, eta, phi),
        _constraints_jvp(eta, p, phi)
    )
    return p - _constraints_vjp(eta, lmb, phi)


@partial(jax.jit, static_argnames='R_max')
def _hmc_step(key, eta, phi, R_max, theta, sigma_grid, dt, steps, options):

    r'''Returns the state after one constrained HMC iteration.

    Draws a tangent momentum, runs a trajectory, and applies the Metropolis correction.
    A trajectory whose Newton solves failed, or whose change in energy is NaN, is
    rejected outright with an acceptance probability of zero.

    Args:
        key (jax.Array): The key used for the momentum and the acceptance step.
        eta (jax.Array): The current vector of covariate values.
        phi (GeneSumStats): The summary statistics for the gene.
        R_max (int): The padded number of carriers, which must be static.
        theta (Parameters): The parameters of the prior.
        sigma_grid (jax.Array): The grid of mixture scales $\{ \sigma_k \}_{k=1}^K$.
        dt (jax.Array): The step size.
        steps (jax.Array): The number of leapfrog steps in the trajectory.
        options (EBOptions): The options for the fit.

    Returns:
        eta_out (jax.Array): The covariate values after the iteration, which are the
            current values if the proposal was rejected.
        accept (jax.Array): Whether the proposal was accepted.
        accept_prob (jax.Array): The acceptance probability, which is used to tune the
            step size during warmup.
    '''

    momentum_key, accept_key = jax.random.split(key)
    p = _sample_tangent_momentum(momentum_key, eta, phi, R_max)

    U = _potential(eta, theta, sigma_grid, phi)
    U_grad = _potential_grad(eta, theta, sigma_grid, phi)
    state_0 = IntegratorState(eta, p, U, U_grad, True)
    H_0 = _hamiltonian(state_0.eta, state_0.p, theta, sigma_grid, phi)

    state_1 = _integrator_trajectory(state_0, dt, phi, theta, sigma_grid, steps, options)
    H_1 = _hamiltonian(state_1.eta, state_1.p, theta, sigma_grid, phi)

    log_accept_ratio = H_0 - H_1
    valid = state_1.newton_success & ~jnp.isnan(log_accept_ratio)
    log_accept_ratio = jnp.where(valid, log_accept_ratio, -jnp.inf)
    log_accept_prob = jnp.minimum(0.0, log_accept_ratio)

    log_u = jnp.log(jax.random.uniform(accept_key))
    accept = log_u < log_accept_prob
    eta_out = jnp.where(accept, state_1.eta, eta)

    return eta_out, accept, jnp.exp(log_accept_prob)


@partial(jax.jit, static_argnames='R_max')
def _init_step_size(key, eta, phi, R_max, theta, sigma_grid, options):

    r'''Returns a reasonable initial step size for HMC.

    Starting from an initial guess, the step size is repeatedly doubled or halved until
    the change in the Hamiltonian over a single leapfrog step crosses $\log 2$. This
    gives dual averaging a sensible place to start.

    Args:
        key (jax.Array): The key used to draw the momentum.
        eta (jax.Array): The position at which the step size is calibrated.
        phi (GeneSumStats): The summary statistics for the gene.
        R_max (int): The padded number of carriers, which must be static.
        theta (Parameters): The parameters of the prior.
        sigma_grid (jax.Array): The grid of mixture scales $\{ \sigma_k \}_{k=1}^K$.
        options (EBOptions): The options for the fit.

    Returns:
        step_size (jax.Array): The initial step size.
    '''

    f_opt = options.hmc_options.hmc_init_step_size_options

    step_size = f_opt.init_guess

    p = _sample_tangent_momentum(key, eta, phi, R_max)
    state_0 = IntegratorState(eta, p, _potential(eta, theta, sigma_grid, phi), _potential_grad(eta, theta, sigma_grid, phi), True)
    H_0 = _hamiltonian(state_0.eta, state_0.p, theta, sigma_grid, phi)

    state_1 = _integrator(state_0, step_size, phi, theta, sigma_grid, options)
    H_1 = jnp.where(state_1.newton_success, _hamiltonian(state_1.eta, state_1.p, theta, sigma_grid, phi), jnp.inf)

    delta_H = H_1 - H_0

    a = 2.0 * jnp.where(delta_H < jnp.log(2), 1.0, 0.0) - 1

    def stopping_condition(value):

        _, _, a, delta_H, _, i = value
        return jnp.logical_and(-a * delta_H > -a * jnp.log(2), i < f_opt.max_steps)

    def step_size_update(value):

        state_0, H_0, a, delta_H, step_size, i = value
        step_size = step_size * 2**a
        state_1 = _integrator(state_0, step_size, phi, theta, sigma_grid, options)
        H_1 = jnp.where(state_1.newton_success, _hamiltonian(state_1.eta, state_1.p, theta, sigma_grid, phi), jnp.inf)
        delta_H = H_1 - H_0
        return (state_0, H_0, a, delta_H, step_size, i + 1)

    _, _, _, _, step_size, _ = jax.lax.while_loop(
        stopping_condition, step_size_update,
        (state_0, H_0, a, delta_H, step_size, 0)
    )

    return step_size


@partial(jax.jit, static_argnames=('R_max'))
def _get_eta_samples(
    key, phi, R_max, theta, sigma_grid,
    options
):

    r'''Returns samples of the covariate values for a gene.

    Runs constrained HMC from a feasible starting point. During warmup the step size is
    tuned by dual averaging toward the target acceptance rate, and the averaged step
    size is then held fixed for the sampling phase. The number of leapfrog steps is drawn
    uniformly at each iteration to avoid periodic trajectories.

    Args:
        key (jax.Array): The key used for initialization, warmup, and sampling.
        phi (GeneSumStats): The summary statistics for the gene.
        R_max (int): The padded number of carriers, which must be static.
        theta (Parameters): The parameters of the prior.
        sigma_grid (jax.Array): The grid of mixture scales $\{ \sigma_k \}_{k=1}^K$.
        options (EBOptions): The options for the fit.

    Returns:
        trace (SamplerTrace): The draws and the diagnostics of the run.
    '''

    f_opt = options.hmc_options

    key, init_key, step_size_key, warmup_key, sample_key = jax.random.split(key, 5)

    eta_0, _, start_error = _get_feasible_start(init_key, phi, R_max, options)
    step_size_0 = _init_step_size(step_size_key, eta_0, phi, R_max, theta, sigma_grid, options)
    da_mu = jnp.log(10 * step_size_0)

    def warmup_body(i, carry):

        key, eta, step_size, da_log_step_size, da_log_step_size_bar, da_H_bar = carry
        key, steps_key, hmc_key = jax.random.split(key, 3)

        steps = jax.random.randint(steps_key, (), minval=0, maxval=f_opt.max_steps + 1)
        eta, _, accept_prob = _hmc_step(hmc_key, eta, phi, R_max, theta, sigma_grid, step_size, steps, options)

        da_m = i + 1
        da_eta = 1 / (da_m + f_opt.da_t_0)
        da_H_bar = (1 - da_eta) * da_H_bar + da_eta * (f_opt.target_accept - accept_prob)
        da_log_step_size = da_mu - (jnp.sqrt(da_m) / f_opt.da_gamma) * da_H_bar
        m_lambda = da_m**(-f_opt.da_lambda)
        da_log_step_size_bar = m_lambda * da_log_step_size + (1 - m_lambda) * da_log_step_size_bar

        step_size = jnp.exp(da_log_step_size)

        return (key, eta, step_size, da_log_step_size, da_log_step_size_bar, da_H_bar)

    warmup_init = (warmup_key, eta_0, step_size_0, jnp.log(step_size_0), jnp.log(1.0), 0.0)
    _, eta, _, _, da_log_step_size_bar, _ = jax.lax.fori_loop(
        0, f_opt.num_warmup, warmup_body, warmup_init
    )

    step_size = jnp.exp(da_log_step_size_bar)

    def sample_body(carry, _):

        key, eta = carry
        key, steps_key, hmc_key = jax.random.split(key, 3)

        steps = jax.random.randint(steps_key, (), minval=0, maxval=f_opt.max_steps + 1)
        eta, _, accept_prob = _hmc_step(hmc_key, eta, phi, R_max, theta, sigma_grid, step_size, steps, options)

        return ((key, eta), (eta, accept_prob))

    (_, _), (eta_samples, accept_prob) = jax.lax.scan(sample_body, (sample_key, eta), None, length=f_opt.num_samples)

    return SamplerTrace(eta_samples, accept_prob, step_size, start_error)


@partial(jax.jit, static_argnames=('R_max'))
def _get_gene_sufficient_statistics(key, phi, R_max, theta_hat, sigma_grid, options):

    r'''Returns the expected sufficient statistics for one gene.

    Performs the expectation step for a single gene. Given samples of the covariate
    values, this averages the posterior mixture responsibilities $\zeta_{jk}^{(i,b)}$ over
    samples and carriers, giving the two statistics needed to update the prior parameters,

    \[
        \begin{align}
            T_{1k}^{(i,b)} &= \sum_{j=1}^{R_i} \zeta_{jk}^{(i,b)} \,, \quad k = 1, ..., K \\
            T_{2k}^{(i,b)} &= \sum_{j=1}^{R_i} \zeta_{jk}^{(i,b)} \eta_j^{(i,b)} \,, \quad k = 1, ..., K
        \end{align}
    \]

    Because $T_{2k}^{(i,b)}$ can be negative, it is returned in log-magnitude and sign form.

    Args:
        key (jax.Array): The key used to sample the covariate values.
        phi (GeneSumStats): The summary statistics for the gene.
        R_max (int): The padded number of carriers, which must be static.
        theta_hat (Parameters): The current estimate of the prior parameters.
        sigma_grid (jax.Array): The grid of mixture scales $\{ \sigma_k \}_{k=1}^K$.
        options (EBOptions): The options for the fit.

    Returns:
        log_T_1 (jax.Array): The log of the first sufficient statistic, one entry per
            mixture component.
        log_T_2 (jax.Array): The log absolute value of the second sufficient statistic,
            one entry per mixture component.
        sign_T_2 (jax.Array): The sign of the second sufficient statistic, one entry per
            mixture component.
    '''

    f_opt = options.hmc_options

    eta_samples = _get_eta_samples(
        key, phi, R_max, theta_hat, sigma_grid,
        options
    ).eta_samples

    mix_log_probs = jsp.stats.norm.logpdf(
        eta_samples[:, :, None],
        loc=theta_hat.mu,
        scale=sigma_grid[None, None, :]
    )
    mix_log_probs += jnp.log(theta_hat.upsilon)[None, None, :]

    log_zeta_hat = mix_log_probs - jsp.special.logsumexp(mix_log_probs, axis=-1)[:, :, None]
    log_zeta_hat = jnp.where(phi.mask[None, :, None] > 0, log_zeta_hat, -jnp.inf)

    log_T_1 = jsp.special.logsumexp(log_zeta_hat, axis=(0, 1)) - jnp.log(f_opt.num_samples)

    log_eta_samples = jnp.log(jnp.abs(eta_samples))
    sign_eta_samples = jnp.sign(eta_samples)

    log_T_2, sign_T_2 = jsp.special.logsumexp(
        log_zeta_hat + log_eta_samples[:, :, None],
        b=sign_eta_samples[:, :, None],
        axis=(0, 1), return_sign=True
    )
    log_T_2 -= jnp.log(f_opt.num_samples)

    return log_T_1, log_T_2, sign_T_2


@jax.jit
def _update_theta_hat(
    iter, n_genes, log_R_bar, sigma_grid,
    log_T_1, log_T_2, sign_T_2,
    log_T_hat_1, log_T_hat_2, sign_T_hat_2,
    options
):

    r'''Returns updated prior parameters from the per-gene sufficient statistics.

    Performs the maximization step. The per-gene sufficient statistics are pooled across
    genes, smoothed against the running estimates with a Robbins-Monro step size, and
    then used to solve for the location and the mixture weights in closed form. The
    smoothing is what makes this stochastic approximation expectation maximization rather
    than plain expectation maximization, and it is necessary because the expectation step
    is a Monte Carlo estimate over a minibatch.

    Args:
        iter (jax.Array): The current iteration, counted from one.
        n_genes (jax.Array): The number of genes contributing to the statistics.
        log_R_bar (jax.Array): The log of the mean number of carriers per gene.
        sigma_grid (jax.Array): The grid of mixture scales $\{ \sigma_k \}_{k=1}^K$.
        log_T_1 (jax.Array): The log of the first per-gene sufficient statistic, of
            shape `(n_genes, n_components)`.
        log_T_2 (jax.Array): The log absolute value of the second per-gene sufficient
            statistic, of shape `(n_genes, n_components)`.
        sign_T_2 (jax.Array): The sign of the second per-gene sufficient statistic, of
            shape `(n_genes, n_components)`.
        log_T_hat_1 (jax.Array): The running estimate of the pooled first statistic.
        log_T_hat_2 (jax.Array): The running estimate of the log absolute value of the
            pooled second statistic.
        sign_T_hat_2 (jax.Array): The sign of the running pooled second statistic.
        options (EBOptions): The options for the fit.

    Returns:
        theta_hat (Parameters): The updated parameters of the prior.
        log_T_hat_1 (jax.Array): The smoothed pooled first statistic.
        log_T_hat_2 (jax.Array): The log absolute value of the smoothed pooled second
            statistic.
        sign_T_hat_2 (jax.Array): The sign of the smoothed pooled second statistic.
    '''

    f_opt = options.em_update_options

    # New sufficient statistics across all genes
    log_T_hat_1_new = jsp.special.logsumexp(log_T_1, axis=0) - jnp.log(n_genes)
    log_T_hat_2_new, sign_T_hat_2_new = jsp.special.logsumexp(log_T_2, b=sign_T_2, axis=0, return_sign=True)
    log_T_hat_2_new -= jnp.log(n_genes)

    # Robbins-Monro smoothing of sufficient statistics
    decay_iter = jnp.maximum(iter - f_opt.init_no_decay_steps + 1, 1)
    gamma = jnp.where(
        iter <= f_opt.init_no_decay_steps,
        f_opt.step_size_scale,
        f_opt.step_size_scale / decay_iter**f_opt.step_size_power
    )

    log_T_hat_1 = jnp.logaddexp(jnp.log(1 - gamma) + log_T_hat_1, jnp.log(gamma) + log_T_hat_1_new)
    log_T_hat_2, sign_T_hat_2 = jsp.special.logsumexp(
        jnp.vstack([
            jnp.log(1 - gamma) + log_T_hat_2,
            jnp.log(gamma) + log_T_hat_2_new
        ]),
        b=jnp.vstack([
            sign_T_hat_2,
            sign_T_hat_2_new
        ]),
        axis=0, return_sign=True
    )

    # Estimate new parameters
    log_upsilon = log_T_hat_1 - log_R_bar

    log_mu_hat_part_1, mu_hat_sign = jsp.special.logsumexp(
        log_T_hat_2 - 2 * jnp.log(sigma_grid),
        b=sign_T_hat_2, return_sign=True
    )
    log_mu_hat_part_2 = jsp.special.logsumexp(log_T_hat_1 - 2 * jnp.log(sigma_grid))
    log_mu_hat = log_mu_hat_part_1 - log_mu_hat_part_2

    mu_hat = mu_hat_sign * jnp.exp(log_mu_hat)
    upsilon_hat = jnp.exp(log_upsilon)

    return Parameters(mu_hat, upsilon_hat), log_T_hat_1, log_T_hat_2, sign_T_hat_2


@jax.jit
def _check_convergence_sustained(
    iter, mu_history,
    upsilon_history, options
):

    r'''Returns whether the prior parameters have converged.

    Because the expectation step is stochastic, the parameter trace is noisy and a
    single-iteration criterion would fire early. Instead, this compares the means of two
    consecutive, non-overlapping windows of the trace and requires the relative change to
    stay below tolerance for several iterations in a row.

    Args:
        iter (jax.Array): The current iteration, counted from one.
        mu_history (jax.Array): The history of the location $\mu$, indexed by iteration.
        upsilon_history (jax.Array): The history of the mixture weights $\bm{\upupsilon}$, of
            shape `(n_iterations, n_components)`.
        options (EBOptions): The options for the fit.

    Returns:
        converged (jax.Array): Whether the tolerances were met for the required number
            of consecutive iterations. This is false until enough iterations have
            accumulated to fill both windows.
        rel_mu (jax.Array): The relative change in $\mu$ between the two most recent
            windows, which is `nan` before enough iterations have accumulated.
        rel_upsilon (jax.Array): The largest component-wise relative change in
            $\bm{\upupsilon}$ between the two most recent windows, which is `nan` before enough
            iterations have accumulated.
    '''

    f_opt = options.check_convergence_options

    iters_needed = 2 * f_opt.window + (f_opt.min_consecutive - 1)

    def windowed_rel_diffs(end_idx):

        # Compare two consecutive, non-overlapping windows
        recent_mu = jax.lax.dynamic_slice_in_dim(mu_history, end_idx - f_opt.window, f_opt.window).mean()
        prior_mu = jax.lax.dynamic_slice_in_dim(mu_history, end_idx - 2 * f_opt.window, f_opt.window).mean()
        rel_mu = jnp.abs(recent_mu - prior_mu) / (jnp.abs(recent_mu) + f_opt.rel_jitter)

        # Compare two consecutive, non-overlapping windows
        recent_upsilon = jax.lax.dynamic_slice_in_dim(upsilon_history, end_idx - f_opt.window, f_opt.window).mean(axis=0)
        prior_upsilon = jax.lax.dynamic_slice_in_dim(upsilon_history, end_idx - 2 * f_opt.window, f_opt.window).mean(axis=0)
        rel_upsilon = jnp.max(jnp.abs(recent_upsilon - prior_upsilon) / (jnp.abs(recent_upsilon) + f_opt.rel_jitter))

        return rel_mu, rel_upsilon

    def windowed_check(offset, converged):
        rel_mu, rel_upsilon = windowed_rel_diffs(iter - offset)
        return jnp.logical_and(
            converged,
            jnp.logical_and(rel_mu < f_opt.tol_mu, rel_upsilon < f_opt.tol_upsilon)
        )

    converged = jax.lax.fori_loop(0, f_opt.min_consecutive, windowed_check, True)
    rel_mu, rel_upsilon = windowed_rel_diffs(iter)

    converged = jnp.logical_and(converged, iter >= iters_needed)
    rel_mu = jnp.where(iter < iters_needed, jnp.nan, rel_mu)
    rel_upsilon = jnp.where(iter < iters_needed, jnp.nan, rel_upsilon)

    return converged, rel_mu, rel_upsilon


def _unimodal_upsilon_init_subproblem(
    sigma2_grid, ig_density, 
    sigma2_eta_hat, peak,
    options
):

    r'''Returns the best unimodal weights with the mode at a given component.

    Fits mixture weights to a target density by least squares, subject to the weights
    lying on the simplex, reproducing a target variance, and being unimodal with the mode
    at `peak`. Unimodality is imposed as a set of linear inequalities that force the
    weights to increase up to `peak` and decrease after it, which keeps the problem
    convex for a fixed mode.

    Args:
        sigma2_grid (numpy.array): The grid of mixture variances $\{ \sigma^2_k \}_{k=1}^K$.
        ig_density (numpy.array): The target density over the grid, normalized to sum to
            one.
        sigma2_eta_hat (float): The target variance of the mixture.
        peak (int): The index of the grid point at which the mode is placed.
        options (EBOptions): The options for the fit.

    Returns:
        result (scipy.optimize.OptimizeResult): The result of the constrained
            optimization. Check `result.success` before using `result.x`, since the
            problem is infeasible for some choices of `peak`.
    '''

    f_opt = options.unimodal_upsilon_init_options

    def objective(upsilon):
        return np.sum((upsilon - ig_density)**2)
 
    def grad(upsilon):
        return 2 * (upsilon - ig_density)
 
    # Equality constraints
    # Target variance and simplex constraints
    A_eq = np.vstack([sigma2_grid, np.ones(f_opt.n_components)])
    lb_eq = np.array([sigma2_eta_hat, 1.0])
    ub_eq = np.array([sigma2_eta_hat, 1.0])
    eq_constraint = sp.optimize.LinearConstraint(A_eq, lb_eq, ub_eq)

    # Inequality constraints
    # Ordering to preserve unimodality
    A_ineq = np.zeros((f_opt.n_components - 1, f_opt.n_components))
    np.fill_diagonal(A_ineq, 1)
    np.fill_diagonal(np.rot90(np.rot90(A_ineq)), -1)
    lb_ineq = np.zeros(f_opt.n_components - 1)
    lb_ineq[:peak] = -np.inf
    ub_ineq = np.zeros(f_opt.n_components - 1)
    ub_ineq[peak:] = np.inf
    ineq_constraint = sp.optimize.LinearConstraint(A_ineq, lb_ineq, ub_ineq)

    constraints = [eq_constraint, ineq_constraint]
    
    # Non-negative bound on probabilities
    bounds = [(0, None)] * f_opt.n_components
 
    result = sp.optimize.minimize(
        objective, ig_density, jac=grad, method='SLSQP',
        bounds=bounds, constraints=constraints,
        options={'maxiter': f_opt.max_steps, 'ftol': f_opt.tol}
    )
    return result


def _unimodal_upsilon_init(sigma2_eta_hat, options=_DEFAULT_EB_OPTIONS):

    r'''Returns an initial grid of scales and mixture weights.

    The mixture weights are initialized so that the prior resembles a $t$ distribution
    with the estimated covariate variance. This uses the result that an inverse gamma
    scale mixture of normals is a $t$ distribution, so the inverse gamma density
    evaluated on the grid of variances is a natural target. The target is then
    approximated by a unimodal set of weights on the simplex, solving one subproblem per
    candidate mode and keeping the best.

    Args:
        sigma2_eta_hat (float): The estimated variance of the covariate contribution.
        options (EBOptions): The options for the fit.

    Returns:
        sigma2_grid (jax.Array): The grid of mixture variances $\{ \sigma^2_k \}_{k=1}^K$,
            equidistant on a log scale around `sigma2_eta_hat`.
        upsilon (jax.Array): The initial mixture weights. If no subproblem was feasible,
            this falls back to the inverse gamma density itself, which satisfies the
            simplex constraint but not the target variance.

    Raises:
        ValueError: If the target $t$ distribution has two or fewer degrees of freedom,
            and so no variance for the mixture to match.
    '''

    f_opt = options.unimodal_upsilon_init_options

    # A t distribution has finite variance only above two degrees of freedom
    if f_opt.t_dof <= 2:
        raise ValueError('The degrees of freedom of the target t distribution must exceed two')

    # Solve a simple convex optimization problem to create a unimodal initialization for upsilon
    # Use the theory of scale mixtures of normals
    
    # Variances that are equidistant on a log grid
    sigma2_grid = np.exp(np.linspace(
        np.log(sigma2_eta_hat) - f_opt.scale_factor,
        np.log(sigma2_eta_hat) + f_opt.scale_factor,
        f_opt.n_components
    ))

    # We will use the result that a inverse gamma scale mixture of normals -> T distribution
    # Assume a T distribution with t_dof degrees of freedom
    # We want the T distribution to have sigma2_eta_hat variance
    ig_alpha = f_opt.t_dof / 2
    ig_beta = sigma2_eta_hat * (ig_alpha - 1)

    # We are evaluating the inverse gamma is on the log scale, so we multiply by the Jacobian
    ig_density = sp.stats.invgamma.pdf(sigma2_grid, a=ig_alpha, scale=ig_beta) * sigma2_grid
    ig_density = ig_density / ig_density.sum()
 
    best_result = None

    for peak in range(f_opt.n_components):

        result = _unimodal_upsilon_init_subproblem(sigma2_grid, ig_density, sigma2_eta_hat, peak, options)
        if result.success and (best_result is None or result.fun < best_result.fun):
            best_result = result
 
    if best_result is None:
        return jnp.array(sigma2_grid), jnp.array(ig_density)
 
    return jnp.array(sigma2_grid), jnp.array(best_result.x)
