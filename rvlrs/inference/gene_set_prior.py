r'''Empirical Bayes inference with a gene set model for the prior of the effect sizes.

Provides the `GeneSetPrior` class, which fits a normal prior with its own mean and its
own standard deviation for each gene set. The fitted prior of a set is the distribution
of effect sizes among its members, so each set reads as a mean effect and a spread around
it, with standard errors and a test. Unlike `LinearPrior`, which shares one standard
deviation across all genes, a set here can widen or narrow the prior of its members as
well as shift it.

The design matrix is therefore an indicator matrix rather than a general one. Each row is
one likelihood curve, each column is one gene set, and each entry records whether a curve
belongs to that set. The indicators must partition the curves, with one entry of one per
row, and the coefficients of the set a curve belongs to are its prior mean and prior
standard deviation. The genes need not be partitioned. A gene in several sets is passed
as several copies of its curve, one per set. The parameters of one set enter only the
log evidence of its own curves, so the copies in other sets leave its fit unchanged, and
fitting many sets together gives the same estimates as fitting each one on its own. The
contributions to the standard deviation are fit as their logs, so each one is positive.

Both sets of coefficients are fit by maximizing the log evidence, which is obtained by 
numerically integrating the likelihood against the prior over the real line. The posterior 
is then obtained by direct integration against the fitted prior, and since it places no 
mass at zero there is no local false discovery rate to report.

Each gene set is also tested against the null that its members carry no effect at all.
The statistic is a likelihood ratio, and it is reported alongside the fitted prior together
with its p-value.

The prior can be placed on either the log-odds scale or the latent liability scale. On the
latent scale, the prior is evaluated at the transformed effect sizes and corrected by the
log inverse Jacobian of the transform, so the integration still happens over the log-odds
grid on which the likelihood is defined.
'''

import warnings
from dataclasses import replace
from functools import partial

import jax
import jax.numpy as jnp
import jax.scipy as jsp
import optax
import pandas as pd
from tqdm import tqdm

from ..integrator import SinhTrapezoidInfIntegrator
from ..util import (
    latent_beta,
    log_cumsum,
    posterior_frame,
    posterior_summaries
)
from .diagnostics import SGDDiagnostics


class GeneSetPrior:

    r'''A normal prior that varies across gene sets, fit by maximizing the log evidence.

    Fits the prior distribution for

    \[
        \begin{align*}
            \hat{\beta}_i \mid \beta_i &\sim \mathcal{P}_{\hat{\beta} \mid \beta} \\
            \beta_i &\sim \mathcal{N} ( \mathbf{x}_i^\top \bm{\upkappa},
                ( \mathbf{x}_i^\top \bm{\uptau} )^2 ) \,,
        \end{align*}
    \]

    where $f_{\hat{\beta} \mid \beta} (\cdot)$ is the PDF of the observations and
    $\mathbf{x}_i \in \{ 0, 1 \}^p$ records which of the $p$ gene sets curve $i$ belongs
    to. The indicators must partition the curves, so $\mathbf{x}_i$ is one-hot and the
    mean and the standard deviation of a curve are those of its own set. In contrast to
    `LinearPrior`, which varies only the mean, a gene set here can also widen or narrow the
    prior of its members. Recovering `NormalPrior` amounts to using a single column of
    ones, which puts every curve in one set.

    Each index $i$ is a curve rather than a gene, and the $m$ of the prior is the number
    of curves. Overlapping gene sets are handled by repeating the curve of a shared gene
    once for each set it belongs to, so the curves are partitioned even though the genes
    are not. The log evidence is a sum over curves, and the parameters $\upkappa_j$ and
    $\uptau_j$ enter only the terms of the curves in set $j$. The fit, the standard errors
    and the test of one set are therefore those of a fit to that set alone, whichever
    other sets share its genes.

    The entries of $\bm{\uptau}$ are bounded below by `tau_floor`, so that every gene has a
    standard deviation of at least that floor.

    The null hypothesis that a set carries no width of its own is $\uptau_j = 0$, which lies 
    on the boundary of the parameter space. A set with no signal is therefore expected to land
    on the floor. This is a boundary estimate and not a failure, and `fit` reports which sets 
    it happened to on `tau_floored` rather than refusing to converge. The floor is enforced by 
    projecting $\log \uptau_j$ onto it after each step.

    A set resting on the floor has no two-sided inference to report. The check and the inversion 
    are therefore restricted to the contributions that are free to move. The means remain free 
    throughout. Only when every contribution reaches the floor is the prior a point mass with 
    nothing identified, and then `fit` reports that it did not converge.

    Each set also carries a likelihood ratio statistic against the null that its members
    have no effect at all, which `fit` stores on `squared_effect_lrt` and
    `squared_effect_log_p` turns into a p-value. The null for set $j$ is $\upkappa_j =
    \uptau_j = 0$, which makes the prior of its members a point mass at zero, and the
    alternative is the prior that was fit to the set. The statistic is

    \[
        \Lambda_j = 2 \sum_{i \,:\, x_{ij} = 1} \left(
            \log \int_{\mathbb{R}} f_{\hat{\beta} \mid \beta} ( \hat{\beta}_i \mid \beta_i ) \,
            f_{\beta} ( \beta_i \,; \hat{\upkappa}_j, \hat{\uptau}_j^2 ) \, d \beta_i
            - \log f_{\hat{\beta} \mid \beta} ( \hat{\beta}_i \mid 0 )
        \right) \,,
    \]

    where the sum runs over the curves of the set alone, so each statistic is read on its
    own. Sets that share genes share their curves, though, so their statistics are
    correlated and should not be treated as independent tests. A set resting
    on `tau_floor` has a prior that is a point mass at $\hat{\upkappa}_j$, and the integral
    collapses to the likelihood at that mean, which is what is used for it in place of the
    integral.

    Two parameters are tested at once and one of them is bounded below by zero, so the null
    distribution is not $\chi_2^2$ but the equal mixture $\frac{1}{2} \chi_1^2 + \frac{1}{2}
    \chi_2^2$[^selfliang].

    [^selfliang]:
        Self SG and Liang K. Asymptotic Properties of Maximum Likelihood Estimators and
        Likelihood Ratio Tests under Nonstandard Conditions.
        *Journal of the American Statistical Association*. 82(398):605-610, 1987.
        <https://doi.org/10.1080/01621459.1987.10478472>

    The log-likelihood is

    \[
        \ell (\beta \mid \hat{\beta}) = \log f_{\hat{\beta} \mid \beta} (\hat{\beta} \mid \beta) \,,
    \]

    which must be provided for numerical integration. The prior parameters are fit as

    \[
        \hat{\bm{\upkappa}}, \hat{\bm{\uptau}} =
        \argmax_{\bm{\upkappa}, \bm{\uptau}} \prod_{i=1}^n
        \int_{\mathbb{R}} f_{\hat{\beta} \mid \beta} ( \hat{\beta}_i \mid \beta_i ) \,
        f_{\beta} ( \beta_i \,; \mathbf{x}_i^\top \bm{\upkappa},
        ( \mathbf{x}_i^\top \bm{\uptau} )^2 ) \, d\beta_i \,.
    \]

    The integral has no closed form for a general likelihood, so it is evaluated
    numerically in log space over the real line. Call `fit` before `posterior_inference`,
    since the latter uses the fitted parameters, and pass the same indicator matrix to
    both.

    The contributions are indexed by the columns of the indicator matrix that was passed to
    `fit`. Each pair of entries is the mean and the standard deviation of the prior of the
    members of one gene set, and the prior for a curve is the pair belonging to its set. A
    prior fit with `latent_omega` describes liabilities rather than log odds ratios.

    Attributes:
        m (int): The number of likelihood curves, which is the number of genes when the
            sets are disjoint and the number of memberships when they overlap.
        omega (float): The prevalence of the trait, or `None` if the prior is placed on
            the log-odds scale.
        integrator (SinhTrapezoidInfIntegrator): The integrator for estimating the log evidence.
        tau_floor (float): The smallest standard deviation any gene set may contribute,
            which defaults to a multiple of the grid spacing of the integrator near the
            origin.
        theta_hat (jax.Array): The fitted parameters $(\hat{\bm{\upkappa}}, \log
            \hat{\bm{\uptau}})$, of length `2m`, on the scale the optimizer works with,
            which is `None` until a converged `fit`.
        inv_obs_info (jax.Array): The inverse observed information at `theta_hat`, whose
            diagonal holds the variances of its entries, which is `None` until a converged
            `fit`. The rows and columns of contributions resting on `tau_floor` are NaN,
            since the information is singular in those directions.
        tau_floored (jax.Array): Whether each contribution to the standard deviation
            reached `tau_floor`, of length `p`, which is `None` until a converged `fit`. A
            contribution of zero is the null for a set, so a `True` here is a boundary
            estimate rather than a failure, and the width of that set carries no two-sided
            inference. Read its `tau_hat` as an upper bound at the resolution of the
            quadrature, and raise `int_points` if the bound needs to be tighter.
        squared_effect_lrt (jax.Array): The likelihood ratio statistic of each gene set
            against the null that its members carry no effect, of length `p`, which is
            `None` until a converged `fit`. Read it through `squared_effect_log_p` rather
            than against $\chi_2^2$, since one of the two parameters it tests is bounded
            below by zero.
        post_means (jax.Array): The posterior mean of each curve, of length `m`, which is
            `None` until `posterior_inference`.
        ci_lb (jax.Array): The lower bound of the credible interval of each curve, of length
            `m`, which is `None` until `posterior_inference`.
        ci_ub (jax.Array): The upper bound of the credible interval of each curve, of length
            `m`, which is `None` until `posterior_inference`.
        lfdr (jax.Array): Always `None`, since the posterior of this prior is continuous
            and places no mass at zero. Present so that every prior reports the same
            summaries.
        lfsr (jax.Array): The local false sign rate of each curve, of length `m`, which is
            `None` until `posterior_inference`.
        posterior_info (pandas.DataFrame): The posterior summaries of every curve. See the
            property of the same name.
    '''

    def __init__(self, m, latent_omega=None, int_points=1000, tau_floor=None, floor_scale=3.0, **kwargs):

        r'''Initialize a gene set prior for fitting.

        The prior can be fit to either the log odds ratio scale (default) or the latent
        scale. To fit to the latent scale, the prevalence of the trait must be provided
        using the `latent_omega` argument.

        The floor on the standard deviation contributions defaults to a multiple of the
        resolution of the quadrature rather than to a fixed number. The grid of the
        integrator is $\sinh (u)$ for $u$ equally spaced on $[-T, T]$, so near the origin
        the spacing in $\beta$ is the spacing in $u$, which is $2T / (N - 1)$. A prior
        narrower than one grid cell falls between the nodes, so its log evidence is not
        resolved at all, and `floor_scale` is how many cells wide the narrowest resolvable
        prior is taken to be.

        Args:
            m (int): The number of likelihood curves, one per row of the indicator matrix.
            latent_omega (float): Prevalence to fit the distribution to the latent scale rather than the log odds scale.
            int_points (int): The number of integration points, which is the exact size
                of the grid. Together with the half-width `T` of the integrator, this sets
                the narrowest prior the quadrature can resolve, which is the grid spacing
                near the origin. See the vignette on diagnosing a prior fit.
            tau_floor (float): The smallest standard deviation any gene set may contribute.
                Defaults to `floor_scale` times the grid spacing of the integrator near
                the origin. Pass a value to override that.
            floor_scale (float): The number of grid cells wide the default `tau_floor` is.
                Ignored if `tau_floor` is given.
            kwargs (dict): Keyword arguments for the integrator.
        '''

        self.m = m
        self.omega = latent_omega
        self.integrator = SinhTrapezoidInfIntegrator(int_points, **kwargs)

        self.tau_floor = tau_floor
        if self.tau_floor is None:
            self.tau_floor = floor_scale * self.integrator.delta_x

        self.theta_hat = None
        self.inv_obs_info = None
        self.tau_floored = None
        self.squared_effect_lrt = None

        self.post_means = None
        self.ci_lb = None
        self.ci_ub = None
        self.lfdr = None
        self.lfsr = None

    def __repr__(self):

        r'''A summary of the prior, its fitted parameters, and its posterior state.'''

        if self.theta_hat is None:
            fit = 'fitted=False'
        else:
            fit = f'p={self.kappa_hat.shape[0]}'

        inferred = f'inferred={self.post_means is not None}'

        return f'{type(self).__name__}(m={self.m}, latent_omega={self.omega}, {fit}, {inferred})'

    def validate_indicators(self, X):

        r'''Checks that a matrix is a gene set indicator matrix this prior can use.

        Called by `fit` on the matrix it is given. Each row is one likelihood curve, and
        the prior mean and the prior standard deviation of a curve are both read off the
        one set it belongs to. A matrix that is not an indicator matrix has no reading in
        terms of gene sets. A row with no entry of one leaves a curve with a prior standard
        deviation of zero, and a row with several leaves it with contributions from several
        sets. The indicators must therefore partition the curves, with exactly one entry of
        one per row.

        The genes need not be partitioned. To put a gene in several sets, repeat its curve
        once per set, with one row for each copy.

        Args:
            X (jax.numpy.array): The gene set indicator matrix, of shape `(m, p)`.

        Raises:
            ValueError: If `X` is not a two-dimensional matrix with `m` rows, if any of its
                entries is neither zero nor one, if any curve belongs to no set, or if any
                curve belongs to more than one set.
        '''

        X = jnp.asarray(X)

        if X.ndim != 2:
            raise ValueError(
                f'The gene set indicator matrix must be two-dimensional, but has {X.ndim} dimensions'
            )

        if X.shape[0] != self.m:
            raise ValueError(
                f'The gene set indicator matrix must have one row per curve, but has '
                f'{X.shape[0]} rows for {self.m} curves'
            )

        if X.shape[1] == 0:
            raise ValueError('The gene set indicator matrix must have at least one gene set')

        if not jnp.all((X == 0) | (X == 1)):
            raise ValueError(
                'Every entry of the gene set indicator matrix must be either zero or one, '
                'since each column is the membership of one gene set'
            )

        memberships = jnp.sum(X, axis=1)

        empty_curves = memberships == 0
        if jnp.any(empty_curves):
            raise ValueError(
                f'Every curve must belong to at least one gene set, but {int(jnp.sum(empty_curves))} '
                f'of {self.m} belong to none. Drop the curves of genes in no set of interest, '
                f'or add a column for them'
            )

        shared_curves = memberships > 1
        if jnp.any(shared_curves):
            raise ValueError(
                f'Each curve must belong to exactly one gene set, so the rows of the sets are '
                f'disjoint, but {int(jnp.sum(shared_curves))} of {self.m} curves belong to more '
                f'than one. To put a gene in several sets, repeat its curve once per set, with '
                f'one row for each copy'
            )

    def fit(
        self, log_f, X, batch_size=100, max_epochs=2000, transition_steps=1000, decay_rate=0.9, lr=1E-2,
        init_kappa=None, init_tau=0.1, conv_tol=0.1, floor_atol=1E-6, check_every=25, seed=42,
        diagnostics=False, verbose=True
    ):

        r'''Fits the prior to the log-likelihood curves of the gene sets.

        The indicator matrix must be $m \times p$, with one row per curve in the same order
        as the likelihoods, and one column per gene set. Every entry must be either zero
        or one, and the indicators must partition the curves, so every curve belongs to
        exactly one set. Overlapping gene sets are passed by repeating the curve of a
        shared gene once per set it belongs to, which `log_f` can do by mapping each row
        to the index of its gene. Genes in no set of interest can be left out. A matrix
        that does not conform is rejected by `validate_indicators` with a `ValueError`,
        before any fitting happens.

        The negative log evidence is minimized by stochastic gradient descent over
        minibatches of genes, using `optax.adamw` with an exponentially decaying learning
        rate. The per-set contributions to the standard deviation are optimized as their
        logs, so each stays positive and so does the sum over the sets a gene belongs to,
        and each log is projected onto `tau_floor` after every step so that a set with no
        signal comes to rest on the floor instead of drifting towards it forever.

        Convergence is judged by the Newton decrement[^boyd], which is the gradient of the
        negative log evidence over all genes measured in units of the standard errors of
        the estimate. This says how far the fit is from the optimum in the units it
        reports its own uncertainty in, so the default tolerance means the remaining
        distance is a tenth of that uncertainty. Measuring it costs a pass over every
        gene, so it is only measured every `check_every` epochs. Nothing is stored unless
        the fit converges, since the parameters are only meaningful at a stationary point.
        On convergence, the estimates are stored on the `theta_hat` attribute, which the
        `kappa_hat` and `tau_hat` properties read.

        The decrement is measured only over the contributions that are free to move. A
        width resting on `tau_floor` has a vanishing gradient and a vanishing information,
        so leaving it in would make the joint Hessian singular and stop any set from ever
        converging. Which widths landed on the floor is reported on `tau_floored`, and a
        `RuntimeWarning` names them, since a set with no signal of its own is expected to
        land there. A fit in which every width reached the floor describes a prior that is
        a point mass, identifies nothing, and is reported as not converged.

        The inverse of the observed information the last check evaluated is stored on the
        `inv_obs_info` attribute, and the `kappa_se` and `tau_se` properties read the
        standard errors off its diagonal. Only the free block is inverted, and the rows and
        columns of the pinned widths are left as NaN, so `tau_se` and `squared_effect_se`
        are NaN for a set on the floor rather than the zero the delta method would give
        there. The standard errors of the free standard deviation contributions are mapped
        back from the log scale by the delta method. A point where the information of the
        free block is not positive definite is not a minimum, and the fit reports that it
        did not converge rather than reporting standard errors from it.

        A likelihood ratio statistic for every set is stored on convergence as well, on the
        `squared_effect_lrt` attribute, which `squared_effect_log_p` reads as a log
        p-value. It tests the null that the members of a set carry no effect at all, and
        costs one further pass over every gene. A set resting on `tau_floor` is tested
        against the likelihood at its own mean rather than against an integrated prior,
        since a pinned width leaves its fitted prior a point mass there. The class
        docstring gives the statistic and its null distribution in full.

        Setting `diagnostics` adds a second return value describing what the optimizer did
        at every iteration, which is one minibatch rather than one epoch. It is returned
        whether or not the fit converged. Its parameter history is on the scale the
        optimizer works with. The first $p$ columns are $\bm{\upkappa}$ and the last $p$
        columns are $\log \bm{\uptau}$.

        [^boyd]:
            Boyd, SP and Vandenberghe, L. Convex Optimization.
            Cambridge University Press, 2004.
            <https://web.stanford.edu/~boyd/cvxbook/>

        Args:
            log_f (lambda): The log-likelihood function. Must accept a `gene_mask` argument.
            X (jax.numpy.array): The gene set indicator matrix, of shape `(m, p)`.
            batch_size (int): The batch size for stochastic gradient descent.
            max_epochs (int): The maximum number of gradient descent epochs.
            transition_steps (int): The number of steps to scale the decay.
            decay_rate (float): The decay rate for an exponential decay schedule.
            lr (float): The learning rate.
            init_kappa (jax.numpy.array): The initial value for $\bm{\upkappa}$, of length
                `p`. Defaults to zeros.
            init_tau (float): The initial value for every entry of $\bm{\uptau}$, which
                must be greater than `tau_floor`, since the optimizer starts inside the
                feasible region rather than on its boundary.
            conv_tol (float): The largest Newton decrement, in standard errors, that counts
                as converged.
            floor_atol (float): How close to the floor, on the log scale the optimizer
                works with, a contribution must be to count as resting on it. Widen it if
                a contribution is being treated as free while sitting against the floor.
            check_every (int): The number of epochs between convergence checks.
            seed (int): The seed for stochastic gradient descent.
            diagnostics (bool): Also return the per-iteration diagnostics of the descent.
            verbose (bool): Create progress bar.

        Returns:
            converged (bool): Whether the fit converged before `max_epochs` epochs.
            sgd_diagnostics (SGDDiagnostics): What the descent did at each iteration, which
                is only returned if `diagnostics` is set.

        Raises:
            ValueError: If `init_tau` is not greater than `tau_floor`, or if `X` is not a
                gene set indicator matrix.

        Warns:
            RuntimeWarning: If any contribution to the standard deviation reached
                `tau_floor`, if any gene belongs only to such sets, or if every
                contribution reached it.
        '''

        if init_tau <= self.tau_floor:
            raise ValueError(
                f'The initial standard deviation must be greater than the floor '
                f'{self.tau_floor:.4g}, but is {init_tau}. Lower tau_floor if the floor '
                f'is the value that should move'
            )

        self.validate_indicators(X)
        X = jnp.asarray(X)

        # Create a mask for the batches
        steps_per_epoch = (self.m + batch_size - 1) // batch_size
        num_samples = steps_per_epoch * batch_size
        samples_to_add = num_samples - self.m
        batch_masks = (jnp.arange(num_samples) < self.m).astype(int).reshape(steps_per_epoch, batch_size)
        indices = jnp.pad(jnp.arange(self.m), (0, samples_to_add), mode='wrap').reshape(steps_per_epoch, batch_size)

        # Number of coefficients to fit
        p = X.shape[1]

        # Floor for gene sets with signal
        log_tau_floor = jnp.log(self.tau_floor)

        # Log evidence evaluated over the grid (not integrated)
        def log_evidence(beta_grid, theta, batch_indices):
        
            kappa, tau = theta[:p], jnp.exp(theta[p:])

            if self.omega is None:

                log_prior = jsp.stats.norm.logpdf(
                    beta_grid[None, :],
                    loc=(X @ kappa)[batch_indices, None],
                    scale=(X @ tau)[batch_indices, None]
                )
            
            else:

                beta_grid_latent, log_inv_jac = latent_beta(beta_grid, self.omega)
                log_prior = jsp.stats.norm.logpdf(
                    beta_grid_latent[None, :],
                    loc=(X @ kappa)[batch_indices, None],
                    scale=(X @ tau)[batch_indices, None]
                )
                log_prior += log_inv_jac
            
            log_likelihood = log_f(beta_grid, gene_mask=batch_indices)
            return log_likelihood + log_prior

        # Negative log evidence of batch
        def nle_batch(theta, batch_indices, batch_mask):

            log_evidence_partial = partial(log_evidence, theta=theta, batch_indices=batch_indices)
            nle = -self.integrator.integrate(log_evidence_partial)
            return (nle * batch_mask).sum()

        nle_batch_value_and_grad = jax.value_and_grad(nle_batch, argnums=0)
        nle_batch_hessian = jax.hessian(nle_batch, argnums=0)

        # Observed information at parameter value
        @jax.jit
        def observed_information(theta):

            def information_step(carry, batch_data):

                gradient, hessian = carry
                batch_indices, batch_mask = batch_data
                _, batch_gradient = nle_batch_value_and_grad(theta, batch_indices, batch_mask)

                gradient += batch_gradient
                hessian += nle_batch_hessian(theta, batch_indices, batch_mask)

                return (gradient, hessian), None

            n_params, = theta.shape
            carry = (jnp.zeros(n_params), jnp.zeros((n_params, n_params)))
            (gradient, hessian), _ = jax.lax.scan(information_step, carry, (indices, batch_masks))

            return gradient, hessian

        def active_mask(theta):

            free_tau = theta[p:] > log_tau_floor + floor_atol
            return jnp.hstack([jnp.ones(p, dtype=bool), free_tau])

        def newton_decrement(gradient, hessian, active):

            gradient, hessian = gradient[active], hessian[active, :][:, active]

            factor = jnp.linalg.cholesky(hessian)
            return jnp.linalg.norm(jsp.linalg.solve_triangular(factor, gradient, lower=True))

        # Optimization
        lr_schedule = optax.schedules.exponential_decay(
            init_value=lr, transition_steps=transition_steps, decay_rate=decay_rate
        )

        optimizer = optax.adamw(lr_schedule)
        if init_kappa is None:
            theta = jnp.hstack([
                jnp.zeros(p),
                jnp.log(init_tau) * jnp.ones(p)
            ])
        else:
            theta = jnp.hstack([
                init_kappa,
                jnp.log(init_tau) * jnp.ones(p)
            ])
        opt_state = optimizer.init(theta)

        key = jax.random.PRNGKey(seed)
        converged = False
        hessian = None

        decrement_history = []
        decrement_epochs = []

        step = jnp.zeros((), dtype=int)

        n_params, = theta.shape
        diagnostics_history = [SGDDiagnostics(params=jnp.empty((0, n_params)))]

        # Training step for one batch
        def train_step(carry, batch_data):

            batch_indices, batch_mask = batch_data
            theta, opt_state, step = carry
            loss, gradient = nle_batch_value_and_grad(theta, batch_indices, batch_mask)

            updates, opt_state = optimizer.update(gradient, opt_state, theta)
            theta_new = optax.apply_updates(theta, updates)

            # Clip gene sets with small variance to the floor
            theta_new = theta_new.at[p:].set(jnp.maximum(theta_new[p:], log_tau_floor))

            step_diagnostics = SGDDiagnostics(
                loss=loss,
                val_loss=None,
                grad_norm=jnp.linalg.norm(gradient),
                params=theta,
                param_norm=jnp.linalg.norm(theta),
                step_norm=jnp.linalg.norm(updates),
                learning_rate=lr_schedule(step)
            )

            return (theta_new, opt_state, step + 1), step_diagnostics
        
        # Training for one epoch
        @jax.jit
        def train_epoch(theta, opt_state, step, permuted_indices):

            batches = permuted_indices.reshape((steps_per_epoch, batch_size))
            carry = (theta, opt_state, step)
            carry, epoch_diagnostics = jax.lax.scan(train_step, carry, (batches, batch_masks))
            theta, opt_state, step = carry

            return theta, opt_state, step, epoch_diagnostics

        for epoch in (pbar := tqdm(range(max_epochs), disable=(not verbose))):

            key, sample_key = jax.random.split(key)
            permuted_indices = jax.random.permutation(sample_key, jnp.arange(self.m))
            permuted_indices = jnp.pad(permuted_indices, (0, samples_to_add), mode='wrap')

            theta_new, opt_state, step, epoch_diagnostics = train_epoch(
                theta, opt_state, step, permuted_indices
            )

            loss = jnp.sum(epoch_diagnostics.loss)
            loss.block_until_ready()
            pbar.set_description(f'Epoch {epoch + 1} of {max_epochs} | Negative Log Evidence: {loss:.4f}')

            if diagnostics:
                diagnostics_history.append(epoch_diagnostics)

            theta = theta_new

            if (epoch + 1) % check_every == 0:

                gradient, hessian = observed_information(theta)

                active = active_mask(theta)
                decrement = newton_decrement(gradient, hessian, active)

                decrement_history.append(decrement)
                decrement_epochs.append(epoch + 1)

                pbar.set_postfix(decrement=f'{decrement:.3g}')

                if jnp.isfinite(decrement) and (decrement < conv_tol):
                    converged = True
                    pbar.close()
                    break

        sgd_diagnostics = jax.tree.map(
            lambda *epochs: jnp.concatenate(epochs), *diagnostics_history
        )

        # Decrements are not stored per minibatch, and have to be added separately
        sgd_diagnostics = replace(
            sgd_diagnostics,
            decrement=jnp.asarray(decrement_history),
            decrement_epoch=jnp.asarray(decrement_epochs, dtype=int)
        )

        if not converged:
            return (False, sgd_diagnostics) if diagnostics else False

        floored = ~(active_mask(theta)[p:])

        if jnp.all(floored):

            warnings.warn(
                f'Every standard deviation contribution reached the floor '
                f'{self.tau_floor:.4g}, so the prior has collapsed to a point mass and '
                f'nothing is identified. The curves carry no signal at this noise level, '
                f'or the likelihoods are far narrower than the integration grid',
                RuntimeWarning
            )

            return (False, sgd_diagnostics) if diagnostics else False

        if jnp.any(floored):

            columns = [int(index) for index in jnp.flatnonzero(floored)]

            warnings.warn(
                f'The standard deviation contributions of gene sets {columns} reached the '
                f'floor {self.tau_floor:.4g}. A contribution of zero is the null for a '
                f'set, so this is a boundary estimate rather than a failure, and their '
                f'standard errors are reported as NaN because nothing two-sided is '
                f'identified there. See the tau_floored attribute',
                RuntimeWarning
            )

        inv_active = jnp.linalg.inv(hessian[active, :][:, active])

        active_indices = jnp.flatnonzero(active)
        inv_obs_info = jnp.full((2 * p, 2 * p), jnp.nan)
        inv_obs_info = inv_obs_info.at[active_indices[:, None], active_indices[None, :]].set(inv_active)

        self.theta_hat = theta
        self.inv_obs_info = inv_obs_info
        self.tau_floored = floored

        # Estimate LRT statistics
        def lrt(carry, batch_data):

            ll_0, ll = carry

            kappa = theta[:p]
            batch_indices, batch_mask = batch_data

            log_likelihood_0 = log_f(jnp.array([0.0]), gene_mask=batch_indices)
            ll_0 += (X[batch_indices, :] * log_likelihood_0 * batch_mask[:, None]).sum(axis=0)

            log_likelihood_spike = log_f(kappa, gene_mask=batch_indices)
            log_likelihood_spike = X[batch_indices, :] * log_likelihood_spike * batch_mask[:, None]

            log_evidence_partial = partial(log_evidence, theta=theta, batch_indices=batch_indices)
            log_likelihood = X[batch_indices, :] * self.integrator.integrate(log_evidence_partial)[:, None] * batch_mask[:, None]

            ll += jnp.where(active_mask(theta)[p:], log_likelihood, log_likelihood_spike).sum(axis=0)
            return (ll_0, ll), None

        (ll_0, ll), _ = jax.lax.scan(
            lrt, (jnp.zeros(p), jnp.zeros(p)), (indices, batch_masks)
        )
        self.squared_effect_lrt = -2 * (ll_0 - ll)

        return (True, sgd_diagnostics) if diagnostics else True

    @property
    def kappa_hat(self) -> jax.Array:

        r'''The fitted contributions $\hat{\bm{\upkappa}}$ of each gene set to the prior mean, of length `p`, or `None` until a converged `fit`.'''

        if self.theta_hat is None:
            return None

        p = self.theta_hat.shape[0] // 2
        return self.theta_hat[:p]

    @property
    def tau_hat(self) -> jax.Array:

        r'''The fitted contributions $\hat{\bm{\uptau}}$ of each gene set to the prior standard deviation, of length `p`, or `None` until a converged `fit`. Each is at least `tau_floor`, and `tau_floored` says which reached it.'''

        if self.theta_hat is None:
            return None

        p = self.theta_hat.shape[0] // 2
        return jnp.exp(self.theta_hat[p:])

    @property
    def mean_effect(self) -> jax.Array:

        r'''The expected contribution $\hat{\upkappa}_j$ of each gene set, of length `p`, or `None` until a converged `fit`.

        This is the first uncentered moment of the contribution of a set, which without a
        point mass at zero is the mean itself. Unlike `squared_effect` it keeps its sign,
        so it separates a set that raises the effect sizes of its members from one that
        lowers them.
        '''

        if self.theta_hat is None:
            return None

        return self.kappa_hat

    @property
    def squared_effect(self) -> jax.Array:

        r'''The expected squared contribution $\hat{\upkappa}_j^2 + \hat{\uptau}_j^2$ of each gene set, of length `p`, or `None` until a converged `fit`.

        This is the second uncentered moment of the contribution of a set, which combines
        its mean and its standard deviation into one non-negative number. A set scores
        highly because it shifts the effect sizes of its members away from zero or because
        it widens their prior, so this ranks sets by how much effect size they carry rather
        than by direction alone.
        '''

        if self.theta_hat is None:
            return None

        return self.kappa_hat**2 + self.tau_hat**2

    @property
    def kappa_se(self) -> jax.Array:

        r'''The standard errors of $\hat{\bm{\upkappa}}$, of length `p`, or `None` until a converged `fit`.'''

        if self.inv_obs_info is None:
            return None

        p = self.inv_obs_info.shape[0] // 2
        return jnp.sqrt(jnp.diag(self.inv_obs_info)[:p])

    @property
    def tau_se(self) -> jax.Array:

        r'''The standard errors of $\hat{\bm{\uptau}}$, of length `p`, mapped back from the log scale by the delta method, or `None` until a converged `fit`.

        NaN for a set whose width reached `tau_floor`, where the delta method degenerates
        and nothing two-sided is identified. See `tau_floored`.
        '''

        if self.inv_obs_info is None:
            return None

        p = self.inv_obs_info.shape[0] // 2
        return jnp.sqrt(self.tau_hat**2 * jnp.diag(self.inv_obs_info)[p:])

    @property
    def mean_effect_se(self) -> jax.Array:

        r'''The standard errors of `mean_effect`, of length `p`, which are `kappa_se` since the mean effect is the mean itself, or `None` until a converged `fit`.'''

        return self.kappa_se

    @property
    def squared_effect_se(self) -> jax.Array:

        r'''The standard errors of `squared_effect`, of length `p`, or `None` until a converged `fit`.

        The delta method is applied to $g ( \upkappa_j, \uptau_j ) = \upkappa_j^2 +
        \uptau_j^2$ using the $2 \times 2$ block of the inverse observed information that
        belongs to set $j$, so the correlation between the mean and the standard deviation
        of a set is accounted for. Since the standard deviations are fit on the log scale,
        the gradient is taken with respect to $\upkappa_j$ and $\log \uptau_j$, giving $2
        \upkappa_j$ and $2 \uptau_j^2$.

        NaN for a set whose width reached `tau_floor`, since the width enters this moment
        and its block of the inverse observed information is not defined there. See
        `tau_floored`.
        '''

        if self.inv_obs_info is None:
            return None

        p = self.inv_obs_info.shape[0] // 2

        # Create blocks of paired mean/variances
        inv_obs_info_blocks = jnp.einsum('aibi->iab', self.inv_obs_info.reshape(2, p, 2, p))

        # Gradient of the transformation
        grad_g = jnp.vstack((
            2 * self.kappa_hat,
            2 * self.tau_hat**2
        )).T.reshape(p, 2, 1)
        
        return jnp.sqrt(jnp.einsum('ijk->ikj', grad_g) @ inv_obs_info_blocks @ grad_g).flatten()

    @property
    def squared_effect_log_p(self) -> jax.Array:

        r'''The log p-value of the likelihood ratio test of each gene set, of length `p`, or `None` until a converged `fit`.

        Reads `squared_effect_lrt` against the equal mixture $\frac{1}{2} \chi_1^2 +
        \frac{1}{2} \chi_2^2$, which is the null distribution of a test of two parameters
        one of which is bounded below by zero. The class docstring gives the statistic and
        the null it tests.

        The p-value is returned on the log scale. A chi-squared survival
        function is evaluated as the logarithm of a probability, so it returns negative
        infinity once that probability underflows, which happens at a statistic of a few
        thousand and would discard exactly the sets carrying the most signal. The tail on
        two degrees of freedom is $\exp ( - \Lambda_j / 2 )$ and the tail on one is $2 ( 1 -
        \Phi ( \sqrt{\Lambda_j} ) )$, so their logarithms are $- \Lambda_j / 2$ and $\log 2
        + \log \Phi ( - \sqrt{\Lambda_j} )$. The latter reads the normal CDF in log space,
        which stays accurate far into the tail, so the p-value is finite for any statistic.
        '''

        if self.squared_effect_lrt is None:
            return None

        statistic = jnp.maximum(self.squared_effect_lrt, 0.0)

        # Special case using two tails of the normal distribution for the chi-square distribution with one degree of freedom
        log_sf_1 = jnp.log(2.0) + jsp.stats.norm.logcdf(-jnp.sqrt(statistic))

        # Special case for chi-square distribution with two degrees of freedom
        log_sf_2 = -statistic / 2

        return jnp.logaddexp(jnp.log(0.5) + log_sf_1, jnp.log(0.5) + log_sf_2)

    def squared_effect_ci(self, ci_coverage=0.95):

        r'''Returns a confidence interval for `squared_effect`, of length `p` each, which is `None, None` until a converged `fit`.

        The interval is built on the log of the squared effect and mapped back by
        exponentiating, rather than built on the squared effect itself. A squared effect is
        non-negative, so a symmetric interval around it can reach below zero, while the
        exponential of an interval cannot. The map is monotone, so the coverage carries
        over unchanged, and the estimate is the geometric rather than the arithmetic
        midpoint of the bounds it is given.

        The standard error on the log scale is the delta method applied to $\log g$ for the
        same $g ( \upkappa_j, \uptau_j ) = \upkappa_j^2 + \uptau_j^2$ that `squared_effect`
        reports. Its gradient is that of $g$ divided by $g$, so the standard error is
        `squared_effect_se` divided by `squared_effect`.

        The bounds are positive but are not held above $\uptau_{\min}^2$, which is the
        smallest squared effect a set can attain when its width rests on `tau_floor`.

        Args:
            ci_coverage (float): The coverage of the interval, in $(0, 1)$.

        Returns:
            ci_lb (jax.Array): The lower bound for each gene set, of length `p`, or NaN for
                a set whose width reached `tau_floor`. `None` until a converged `fit`.
            ci_ub (jax.Array): The upper bound for each gene set, of length `p`, or NaN for
                a set whose width reached `tau_floor`. `None` until a converged `fit`.
        '''

        if self.inv_obs_info is None:
            return None, None

        log_squared_effect_se = self.squared_effect_se / self.squared_effect

        z_crit = jsp.stats.norm.ppf((1 + ci_coverage) / 2)

        return (
            self.squared_effect * jnp.exp(-z_crit * log_squared_effect_se),
            self.squared_effect * jnp.exp(z_crit * log_squared_effect_se)
        )
    
    def posterior_inference(self, log_f, X, batch_size=100, ci_coverage=0.95, ci_low=-5, ci_high=5, ci_points=1001):

        r'''Posterior inference after fitting the model.

        After fitting the prior, we estimate the posterior by direct integration.
        Specifically, we first evaluate the evidence of each gene,

        \[
            f_{\hat{\beta}} ( \hat{\beta}_i ) = \int_{\mathbb{R}} f_{\hat{\beta} \mid \beta} ( \hat{\beta}_i \mid \beta_i ) \, f_{\beta} ( \beta_i \,; \mathbf{x}_i^\top \hat{\bm{\upkappa}}, ( \mathbf{x}_i^\top \hat{\bm{\uptau}} )^2 ) \, d\beta_i \,,
        \]

        where the prior mean and the prior standard deviation are the fitted contributions
        of the set that gene belongs to. Dividing by it, the posterior density is

        \[
            f_{\beta \mid \hat{\beta}} ( \beta_i \mid \hat{\beta}_i ) = \frac{ f_{\hat{\beta} \mid \beta} ( \hat{\beta}_i \mid \beta_i ) \, f_{\beta} ( \beta_i \,; \mathbf{x}_i^\top \hat{\bm{\upkappa}}, ( \mathbf{x}_i^\top \hat{\bm{\uptau}} )^2 ) }{ f_{\hat{\beta}} ( \hat{\beta}_i ) } \,.
        \]

        Using the posterior density, we estimate the posterior mean as

        \[
            \mathbb{E} [ \beta_i \mid \hat{\beta}_i ] = \int_{\mathbb{R}} \beta_i \, f_{\beta \mid \hat{\beta}} ( \beta_i \mid \hat{\beta}_i ) \, d\beta_i \,.
        \]

        The posterior mean is integrated over the quadrature grid of the integrator, which
        spans the whole real line. The credible intervals and the sign densities instead
        use a separate, equidistant, bounded grid, since they are read off an empirical
        cumulative density function that requires ordered, evenly spaced points. The
        posterior is normalized over that grid, so mass outside `(ci_low, ci_high)` is
        redistributed and the bounds should be wide enough to cover the posterior of every
        gene.

        A gene whose set reached `tau_floor` has a prior at the floor, so its posterior is
        very nearly a point mass at its predicted mean. Its credible interval collapses
        onto that point and its local false sign rate is decided by the side of zero the
        point falls on, so neither is calibrated. The `tau_floored` attribute says which
        contributions those are, and the genes affected are the rows of the indicator
        matrix that select them.

        The posterior is computed for each curve. A gene whose curve was repeated for
        several overlapping sets therefore gets one posterior per set, each under the prior
        of that set.

        The summaries are stored on the prior rather than returned. The `post_means`,
        `ci_lb`, `ci_ub`, and `lfsr` attributes each hold one entry per curve, and the
        `posterior_info` property collects them into a data frame alongside s-values. The
        local false sign rate is the smaller of the posterior mass on the non-positive and
        the non-negative reals. The posterior is continuous, so it places no mass at zero
        and `lfdr` is left unset rather than reported as zero.

        Args:
            log_f (lambda): The log-likelihood function. Must accept a `gene_mask` argument.
            X (jax.numpy.array): The gene set indicator matrix, of shape `(m, p)`. This
                must be the same indicator matrix that was passed to `fit`.
            batch_size (int): The batch size.
            ci_coverage (float): The coverage probability for the credible intervals.
            ci_low (float): The lower bound to use for quantiles of the posterior.
            ci_high (float): The upper bound to use for quantiles of the posterior.
            ci_points (int): The number of points used to estimate the posterior for the credible intervals.

        Raises:
            RuntimeError: If the prior has no `theta_hat`, which is the case until a
                converged `fit`.
        '''

        if self.theta_hat is None:
            raise RuntimeError('The prior must be fit with fit before posterior inference')

        kappa_hat, tau_hat = self.kappa_hat, self.tau_hat

        # Create a mask for the batches
        steps_per_epoch = (self.m + batch_size - 1) // batch_size
        num_samples = steps_per_epoch * batch_size
        samples_to_add = num_samples - self.m
        indices = jnp.pad(jnp.arange(self.m), (0, samples_to_add), mode='wrap').reshape(steps_per_epoch, batch_size)

        @jax.jit
        def process_batch(batch_indices):

            def log_prior(beta_grid):

                if self.omega is None:

                    log_prior = jsp.stats.norm.logpdf(
                        beta_grid[None, :],
                        loc=(X @ kappa_hat)[batch_indices, None],
                        scale=(X @ tau_hat)[batch_indices, None]
                    )

                else:

                    beta_grid_latent, log_inv_jac = latent_beta(beta_grid, self.omega)
                    log_prior = jsp.stats.norm.logpdf(
                        beta_grid_latent[None, :],
                        loc=(X @ kappa_hat)[batch_indices, None],
                        scale=(X @ tau_hat)[batch_indices, None]
                    )
                    log_prior += log_inv_jac

                return log_prior

            log_f_batch = partial(log_f, gene_mask=batch_indices)

            ll = self.integrator.evaluate_on_grid(log_f_batch)
            ll_max = ll.max(axis=-1)[:, None]
            ll -= ll_max
            lpr = self.integrator.evaluate_on_grid(log_prior)
            lj = ll + lpr

            # Estimate log evidence
            le = self.integrator.integrate(log_f_evals=lj)

            # Estimate posterior density evaluation points for integration
            lp = lj - le[:, None]

            # Estimate posterior means
            def post_mean_integrand(beta_grid):

                signs = jnp.sign(beta_grid[None, :])
                abs_int = jnp.log(jnp.abs(beta_grid[None, :])) + lp
                return abs_int, signs

            lpm_abs, lpm_sign = self.integrator.integrate_signed(post_mean_integrand)
            post_means = lpm_sign * jnp.exp(lpm_abs)

            # Estimate posterior evaluations at a fine grid
            ci_grid = jnp.linspace(ci_low, ci_high, ci_points)
            ll = log_f_batch(ci_grid)
            ll -= ll_max
            lpr = log_prior(ci_grid)

            lj = ll + lpr
            lp = lj - le[:, None]

            # Use fine grid to estimate the eCDF of the posterior densities
            ci_grid_delta = ci_grid[-1] - ci_grid[-2]
            scaled_lp = lp + jnp.log(ci_grid_delta)
            scaled_lp -= jsp.special.logsumexp(scaled_lp, axis=-1)[:, None]  # Ensure that the eCDF is between 0 and 1
            log_ecdf = jax.vmap(log_cumsum)(scaled_lp)

            # Compute credible intervals and the local false sign rate
            ci_lb, ci_ub, _, lfsr = posterior_summaries(log_ecdf, ci_grid, ci_grid_delta, ci_coverage)

            return post_means, ci_lb, ci_ub, lfsr
        
        def process(_, batch_indices):
            return 0.0, process_batch(batch_indices)
        _, (post_means, ci_lb, ci_ub, lfsr) = jax.lax.scan(process, 0.0, indices)

        self.post_means = post_means.flatten()[:self.m]
        self.ci_lb = ci_lb.flatten()[:self.m]
        self.ci_ub = ci_ub.flatten()[:self.m]
        self.lfdr = None
        self.lfsr = lfsr.flatten()[:self.m]

    @property
    def posterior_info(self) -> pd.DataFrame:

        r'''The posterior summaries of every curve, or `None` until `posterior_inference`.

        One row per curve, in the order of the rows of the indicator matrix, with the
        columns `beta_pm`, `beta_ci_lb`, `beta_ci_ub`, `beta_lfsr`, and `beta_s`. The
        s-value of a gene is the cumulative mean of the local false sign rates up to and
        including it, so it estimates the false sign rate of the set of genes ranked at
        least as highly. There are no `beta_lfdr` or `beta_q` columns, since the posterior
        of this prior places no mass at zero.
        '''

        if self.post_means is None:
            return None

        return posterior_frame(
            self.post_means, self.ci_lb, self.ci_ub, self.lfdr, self.lfsr
        )
