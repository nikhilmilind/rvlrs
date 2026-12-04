r'''Empirical Bayes inference with a linear model for the prior mean of the effect sizes.

Provides the `LinearPrior` class, which fits a normal prior whose mean is a linear function
of marker-level covariates, and then performs posterior inference for each marker. Unlike
`NormalPrior`, which shares one mean across all markers, this lets each marker be shrunk
toward its own predicted effect size, so covariates such as constraint scores or variant
annotations can inform the prior.

The regression coefficients and the prior standard deviation are fit by maximizing the log
evidence, which is obtained by numerically integrating the likelihood against the prior
over the real line. The posterior is then obtained by direct integration against the fitted
prior.

The prior can be placed on either the log-odds scale or the latent liability scale. On the
latent scale, the prior is evaluated at the transformed effect sizes and corrected by the
log inverse Jacobian of the transform, so the integration still happens over the log-odds
grid on which the likelihood is defined.
'''

from dataclasses import replace
from functools import partial

import jax
import jax.numpy as jnp
import jax.scipy as jsp
import optax
import pandas as pd
from tqdm import tqdm

from ..integrator import SinhTrapezoidInfIntegrator
from ..util import latent_beta, log_cumsum, posterior_frame, posterior_summaries
from .diagnostics import SGDDiagnostics


class LinearPrior:

    r'''A normal prior with a linear model for the mean, fit by maximizing the log evidence.

    Fits the prior distribution for

    \[
        \begin{align*}
            \hat{\beta}_i \mid \beta_i &\sim \mathcal{P}_{\hat{\beta} \mid \beta} \\
            \beta_i &\sim \mathcal{N} ( \mathbf{x}_i^\top \bm{\upkappa}, \sigma^2 ) \,,
        \end{align*}
    \]

    where $f_{\hat{\beta} \mid \beta} (\cdot)$ is the PDF of the observations, and
    $\mathbf{x}_i$ is the vector of $p$ covariates for marker $i$.
    In contrast to `NormalPrior`, the prior mean varies across markers through the linear
    predictor $\mathbf{x}_i^\top \bm{\upkappa}$, so each marker is shrunk toward its own
    predicted effect size. The prior standard deviation $\sigma$ is shared. Recovering
    `NormalPrior` amounts to using an intercept-only design matrix.

    The log-likelihood is

    \[
        \ell (\beta \mid \hat{\beta}) = \log f_{\hat{\beta} \mid \beta} (\hat{\beta} \mid \beta) \,,
    \]

    which must be provided for numerical integration. The prior parameters are fit as

    \[
        \hat{\bm{\upkappa}}, \hat{\sigma}^2 = \argmax_{\bm{\upkappa}, \sigma^2} \prod_{i=1}^n
        \int_{\mathbb{R}} f_{\hat{\beta} \mid \beta} ( \hat{\beta}_i \mid \beta_i ) \,
        f_{\beta} ( \beta_i \,; \mathbf{x}_i^\top \bm{\upkappa}, \sigma^2 ) \, d\beta_i \,.
    \]

    The integral has no closed form for a general likelihood, so it is evaluated
    numerically in log space over the real line. Call `fit` before `posterior_inference`,
    since the latter uses the fitted parameters, and pass the same design matrix to both.

    The coefficients are indexed by the columns of the design matrix that was passed to
    `fit`. A prior fit with `latent_omega` predicts liabilities rather than log odds ratios.

    Attributes:
        m (int): The number of markers.
        omega (float): The prevalence of the trait, or `None` if the prior is placed on
            the log-odds scale.
        integrator (SinhTrapezoidInfIntegrator): The integrator for estimating the log evidence.
        theta_hat (jax.Array): The fitted parameters $(\hat{\bm{\upkappa}}, \log \hat{\sigma})$,
            of length `p + 1`, on the scale the optimizer works with, which is `None` until
            a converged `fit`.
        inv_obs_info (jax.Array): The inverse observed information at `theta_hat`, whose
            diagonal holds the variances of its entries, which is `None` until a converged
            `fit`.
        post_means (jax.Array): The posterior mean of each marker, of length `m`, which is
            `None` until `posterior_inference`.
        ci_lb (jax.Array): The lower bound of the credible interval of each marker, of length
            `m`, which is `None` until `posterior_inference`.
        ci_ub (jax.Array): The upper bound of the credible interval of each marker, of length
            `m`, which is `None` until `posterior_inference`.
        lfdr (None): Always `None`, since this prior has no null component and its posterior
            therefore carries no mass at zero.
        lfsr (jax.Array): The local false sign rate of each marker, of length `m`, which is
            `None` until `posterior_inference`.
        posterior_info (pandas.DataFrame): The posterior summaries of every marker. See the
            property of the same name.
    '''

    def __init__(self, m, latent_omega=None, int_points=1000, **kwargs):

        r'''Initialize a linear prior for fitting.

        The prior can be fit to either the log odds ratio scale (default) or the latent
        scale. To fit to the latent scale, the prevalence of the trait must be provided
        using the `latent_omega` argument.

        Args:
            m (int): The number of markers.
            latent_omega (float): Prevalence to fit the distribution to the latent scale rather than the log odds scale.
            int_points (int): The number of integration points, which is the exact size
                of the grid. Together with the half-width `T` of the integrator, this sets
                the narrowest prior the quadrature can resolve, which is the grid spacing
                near the origin. See the vignette on diagnosing a prior fit.
            kwargs (dict): Keyword arguments for the integrator.
        '''

        self.m = m
        self.omega = latent_omega
        self.integrator = SinhTrapezoidInfIntegrator(int_points, **kwargs)

        self.theta_hat = None
        self.inv_obs_info = None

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
            fit = f'p={self.kappa_hat.shape[0]}, sigma_hat={self.sigma_hat:.4g}'

        inferred = f'inferred={self.post_means is not None}'

        return f'{type(self).__name__}(m={self.m}, latent_omega={self.omega}, {fit}, {inferred})'

    def fit(
        self, log_f, X, batch_size=100, max_epochs=2000, transition_steps=1000, decay_rate=0.9, lr=1E-2,
        init_kappa=None, init_sigma=0.1, conv_tol=0.1, check_every=25, seed=42,
        diagnostics=False, verbose=True
    ):

        r'''Fits the prior to the log-likelihood curves for individual markers.

        The design matrix must be $m \times p$, with one row per marker in the same order
        as the likelihoods, and one column per covariate. It should include an intercept
        column if the prior mean is not to be forced through the origin.

        The negative log evidence is minimized by stochastic gradient descent over
        minibatches of markers, using `optax.adamw` with an exponentially decaying
        learning rate. The standard deviation is optimized on the log scale, so it stays
        positive.

        Convergence is judged by the Newton decrement[^boyd], which is the gradient of the
        negative log evidence over all markers measured in units of the standard errors of
        the estimate. This says how far the fit is from the
        optimum in the units it reports its own uncertainty in, so the default tolerance
        means the remaining distance is a tenth of that uncertainty. Measuring it costs a
        pass over every marker, so it is only measured every `check_every` epochs. Nothing
        is stored unless the fit converges, since the parameters are only meaningful at a
        stationary point. On convergence, the estimates are stored on the `theta_hat`
        attribute, which the `kappa_hat` and `sigma_hat` properties read.

        The inverse of the observed information the last check evaluated is stored on the
        `inv_obs_info` attribute, and the `kappa_se` and `sigma_se` properties read the
        standard errors off its diagonal. The standard error of the standard deviation is
        mapped back from the log scale by the delta method. A point where that information
        is not positive definite is not a minimum, and the fit reports that it did not
        converge rather than reporting standard errors from it.

        Setting `diagnostics` adds a second return value describing what the optimizer did
        at every iteration, which is one minibatch rather than one epoch. It is returned
        whether or not the fit converged. Its parameter history is on the scale the
        optimizer works with. The first $p$ columns are $\bm{\upkappa}$ and the last column
        is $\log \sigma$.

        [^boyd]:
            Boyd, SP and Vandenberghe, L. Convex Optimization.
            Cambridge University Press, 2004.
            <https://web.stanford.edu/~boyd/cvxbook/>

        Args:
            log_f (lambda): The log-likelihood function. Must accept a `gene_mask` argument.
            X (jax.numpy.array): The design matrix, of shape `(m, p)`.
            batch_size (int): The batch size for stochastic gradient descent.
            max_epochs (int): The maximum number of gradient descent epochs.
            transition_steps (int): The number of steps to scale the decay.
            decay_rate (float): The decay rate for an exponential decay schedule.
            lr (float): The learning rate.
            init_kappa (jax.numpy.array): The initial value for $\bm{\upkappa}$, of length
                `p`. Defaults to zeros.
            init_sigma (float): The initial value for $\sigma$.
            conv_tol (float): The largest Newton decrement, in standard errors, that counts
                as converged.
            check_every (int): The number of epochs between convergence checks.
            seed (int): The seed for stochastic gradient descent.
            diagnostics (bool): Also return the per-iteration diagnostics of the descent.
            verbose (bool): Create progress bar.

        Returns:
            converged (bool): Whether the fit converged before `max_epochs` epochs.
            sgd_diagnostics (SGDDiagnostics): What the descent did at each iteration, which
                is only returned if `diagnostics` is set.
        '''

        # Create a mask for the batches
        steps_per_epoch = (self.m + batch_size - 1) // batch_size
        num_samples = steps_per_epoch * batch_size
        samples_to_add = num_samples - self.m
        batch_masks = (jnp.arange(num_samples) < self.m).astype(int).reshape(steps_per_epoch, batch_size)
        indices = jnp.pad(jnp.arange(self.m), (0, samples_to_add), mode='wrap').reshape(steps_per_epoch, batch_size)

        # Number of coefficients to fit
        p = X.shape[1]

        # Negative log evidence of batch
        def nle_batch(theta, batch_indices, batch_mask):

            def log_evidence(beta_grid):

                kappa, sigma = theta[:p], jnp.exp(theta[-1])

                if self.omega is None:

                    log_prior = jsp.stats.norm.logpdf(beta_grid[None, :], loc=(X @ kappa)[batch_indices, None], scale=sigma)
                
                else:

                    beta_grid_latent, log_inv_jac = latent_beta(beta_grid, self.omega)
                    log_prior = jsp.stats.norm.logpdf(beta_grid_latent[None, :], loc=(X @ kappa)[batch_indices, None], scale=sigma)
                    log_prior += log_inv_jac
                
                log_likelihood = log_f(beta_grid, gene_mask=batch_indices)
                return log_likelihood + log_prior
            
            nle = -self.integrator.integrate(log_evidence)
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

        def newton_decrement(gradient, hessian):

            factor = jnp.linalg.cholesky(hessian)
            return jnp.linalg.norm(jsp.linalg.solve_triangular(factor, gradient, lower=True))

        # Optimization
        lr_schedule = optax.schedules.exponential_decay(
            init_value=lr, transition_steps=transition_steps, decay_rate=decay_rate
        )

        optimizer = optax.adamw(lr_schedule)
        if init_kappa is None:
            theta = jnp.hstack((jnp.zeros(p), jnp.log(init_sigma)))
        else:
            theta = jnp.hstack((init_kappa, jnp.log(init_sigma)))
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
                decrement = newton_decrement(gradient, hessian)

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

        # The last value of hessian passed the convergence check and can be used for standard errors
        self.theta_hat = theta
        self.inv_obs_info = jnp.linalg.inv(hessian)

        return (True, sgd_diagnostics) if diagnostics else True

    @property
    def kappa_hat(self) -> jax.Array:

        r'''The fitted coefficients $\hat{\bm{\upkappa}}$ of the prior mean, of length `p`, or `None` until a converged `fit`.'''

        if self.theta_hat is None:
            return None

        return self.theta_hat[:-1]

    @property
    def sigma_hat(self) -> jax.Array:

        r'''The fitted standard deviation $\hat{\sigma}$ of the prior, which is shared across markers, or `None` until a converged `fit`.'''

        if self.theta_hat is None:
            return None

        return jnp.exp(self.theta_hat[-1])

    @property
    def kappa_se(self) -> jax.Array:

        r'''The standard errors of $\hat{\bm{\upkappa}}$, of length `p`, or `None` until a converged `fit`.'''

        if self.inv_obs_info is None:
            return None

        return jnp.sqrt(jnp.diag(self.inv_obs_info)[:-1])

    @property
    def sigma_se(self) -> float:

        r'''The standard error of $\hat{\sigma}$, mapped back from the log scale by the delta method, or `None` until a converged `fit`.'''

        if self.inv_obs_info is None:
            return None

        return jnp.sqrt(self.sigma_hat**2 * jnp.diag(self.inv_obs_info)[-1]).item()

    def posterior_inference(self, log_f, X, batch_size=100, ci_coverage=0.95, ci_low=-5, ci_high=5, ci_points=1001):

        r'''Posterior inference after fitting the model.

        After fitting the prior, we estimate the posterior by direct integration.
        Specifically, we first evaluate the evidence

        \[
            f_{\hat{\beta}} ( \hat{\beta}_i ) = \int_{\mathbb{R}} f_{\hat{\beta} \mid \beta} ( \hat{\beta}_i \mid \beta_i ) \, f_{\beta} ( \beta_i \,; \mathbf{x}_i^\top \hat{\bm{\upkappa}}, \hat{\sigma}^2 ) \, d\beta_i
        \]

        for each gene, where the prior mean is the fitted linear predictor for that gene.
        Then, we evaluate the posterior density as

        \[
            f_{\beta \mid \hat{\beta}} ( \beta_i \mid \hat{\beta}_i ) = \frac{ f_{\hat{\beta} \mid \beta} ( \hat{\beta}_i \mid \beta_i ) \, f_{\beta} ( \beta_i \,; \mathbf{x}_i^\top \hat{\bm{\upkappa}}, \hat{\sigma}^2 ) }{f_{\hat{\beta}} ( \hat{\beta}_i )} \,.
        \]

        Using the posterior density, we estimate the posterior mean as

        \[
            \mathbb{E} [ \beta_i \mid \hat{\beta}_i ] = \int_{\mathbb{R}} \beta_i \, f_{\beta \mid \hat{\beta}} ( \beta_i \mid \hat{\beta}_i ) \, d\beta_i \,.
        \]

        The posterior mean is integrated over the quadrature grid of the integrator, which
        spans the whole real line. The credible intervals and the sign densities instead
        use a separate, equidistant, bounded grid, since they are read off an empirical
        cumulative density function that requires ordered, evenly spaced points. Posterior
        mass outside `(ci_low, ci_high)` is therefore discarded, so the bounds should be
        wide enough to cover the posterior of every marker.

        The summaries are stored on the prior rather than returned. The `post_means`,
        `ci_lb`, `ci_ub`, and `lfsr` attributes each hold one entry per marker, and the
        `posterior_info` property collects them into a data frame alongside s-values. The
        local false sign rate is the smaller of the posterior mass on the non-positive and
        the non-negative reals. This prior has no null component, so `lfdr` is `None`.

        Args:
            log_f (lambda): The log-likelihood function. Must accept a `gene_mask` argument.
            X (jax.numpy.array): The design matrix, of shape `(m, p)`. This must be the
                same design matrix that was passed to `fit`.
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

        kappa_hat, sigma_hat = self.kappa_hat, self.sigma_hat

        # Create a mask for the batches
        steps_per_epoch = (self.m + batch_size - 1) // batch_size
        num_samples = steps_per_epoch * batch_size
        samples_to_add = num_samples - self.m
        indices = jnp.pad(jnp.arange(self.m), (0, samples_to_add), mode='wrap').reshape(steps_per_epoch, batch_size)

        @jax.jit
        def process_batch(batch_indices):

            def log_prior(beta_grid):

                if self.omega is None:

                    log_prior = jsp.stats.norm.logpdf(beta_grid[None, :], loc=(X @ kappa_hat)[batch_indices, None], scale=sigma_hat)

                else:

                    beta_grid_latent, log_inv_jac = latent_beta(beta_grid, self.omega)
                    log_prior = jsp.stats.norm.logpdf(beta_grid_latent[None, :], loc=(X @ kappa_hat)[batch_indices, None], scale=sigma_hat)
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

        r'''The posterior summaries of every marker, or `None` until `posterior_inference`.

        One row per marker, in the order the markers were given to the likelihood, with the
        columns `beta_pm`, `beta_ci_lb`, `beta_ci_ub`, `beta_lfsr`, and `beta_s`. The
        s-value of a marker is the cumulative mean of the local false sign rates up to and
        including it, so it estimates the error rate of the set of markers with a local false
        sign rate at least as small. This prior has no null component, so there are no
        `beta_lfdr` and `beta_q` columns.
        '''

        if self.post_means is None:
            return None

        return posterior_frame(
            self.post_means, self.ci_lb, self.ci_ub, self.lfdr, self.lfsr
        )
