r'''Empirical Bayes inference with a spike-and-slab normal prior on the effect sizes.

Provides the `SpikeAndSlabNormalPrior` class, which fits a two-component prior to
per-marker log-likelihood curves and then performs posterior inference for each marker.
The prior places an atom at zero and a normal slab elsewhere, so a marker can be assigned
posterior probability of having no effect at all.

The prior is fit by maximizing the log evidence, which is the mixture of the likelihood at
zero and the likelihood integrated against the slab. The posterior is then obtained by
computing the responsibility of each component for each marker and integrating against the
slab.

The prior can be placed on either the log-odds scale or the latent liability scale. On the
latent scale, the slab is evaluated at the transformed effect sizes and corrected by the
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
from ..util import (
    latent_beta,
    log_cumsum,
    log_responsibilities,
    posterior_frame,
    posterior_summaries,
)
from .diagnostics import SGDDiagnostics


class SpikeAndSlabNormalPrior:

    r'''A spike-and-slab normal prior on the effect sizes, fit by maximizing the log evidence.

    Fits the prior distribution for

    \[
        \begin{align*}
            \hat{\beta} \mid \beta &\sim \mathcal{P}_{\hat{\beta} \mid \beta} \\
            \beta &\sim \pi_0 \delta(\cdot ) + (1 - \pi_0) \mathcal{N} (\mu, \sigma^2) \,,
        \end{align*}
    \]

    where $f_{\hat{\beta} \mid \beta} (\cdot)$ is the PDF of the observations. An
    alternative but equivalent hierarchical model is

    \[
        \begin{align*}
            \hat{\beta} \mid \beta &\sim \mathcal{P}_{\hat{\beta} \mid \beta} \\
            \beta \mid Z = 0 &\sim \delta (\cdot) \\
            \beta \mid Z = 1 &\sim \mathcal{N}(\mu, \sigma^2) \\
            Z &\sim \mathrm{Bernoulli} (1 - \pi_0) \,.
        \end{align*}
    \]
    
    The log-likelihood is

    \[
        \ell (\beta \mid \hat{\beta}) = \log f_{\hat{\beta} \mid \beta} (\hat{\beta} \mid \beta) \,,
    \]

    which must be provided for numerical integration. The prior parameters are fit as

    \[
        \hat{\mu}, \hat{\sigma}^2, \hat{\pi}_0 = \argmax_{\mu, \sigma^2, \pi_0} \prod_{i=1}^n \pi_0 f_{\hat{\beta} \mid \beta} ( \hat{\beta}_i \mid 0 ) +
        (1 - \pi_0) \int_{\mathbb{R}} f_{\hat{\beta} \mid \beta} ( \hat{\beta}_i \mid \beta_i )
        f_{\beta} ( \beta_i \,; \mu, \sigma^2 ) \, d\beta_i \,.
    \]

    The spike contributes the likelihood evaluated at zero, which needs no integration. The
    slab has no closed form for a general likelihood, so it is evaluated numerically in log
    space over the real line. Call `fit` before `posterior_inference`, since the latter uses
    the fitted parameters.

    The slab parameters describe the non-null markers only, so they are not the mean and
    the standard deviation of the effect sizes overall. A prior fit with `latent_omega`
    describes liabilities rather than log odds ratios.

    Attributes:
        m (int): The number of markers.
        omega (float): The prevalence of the trait, or `None` if the prior is placed on
            the log-odds scale.
        integrator (SinhTrapezoidInfIntegrator): The integrator for estimating the log evidence.
        theta_hat (jax.Array): The fitted parameters
            $(\hat{\mu}, \log \hat{\sigma}, \mathrm{logit} \, \hat{\pi}_0)$, on the scale
            the optimizer works with, which is `None` until a converged `fit`.
        inv_obs_info (jax.Array): The inverse observed information at `theta_hat`, whose
            diagonal holds the variances of its entries, which is `None` until a converged
            `fit`.
        post_means (jax.Array): The posterior mean of each marker, of length `m`, which is
            `None` until `posterior_inference`.
        ci_lb (jax.Array): The lower bound of the credible interval of each marker, of length
            `m`, which is `None` until `posterior_inference`.
        ci_ub (jax.Array): The upper bound of the credible interval of each marker, of length
            `m`, which is `None` until `posterior_inference`.
        lfdr (jax.Array): The local false discovery rate of each marker, which is the posterior
            mass on the null component, of length `m`, and `None` until
            `posterior_inference`.
        lfsr (jax.Array): The local false sign rate of each marker, of length `m`, which is
            `None` until `posterior_inference`.
        posterior_info (pandas.DataFrame): The posterior summaries of every marker. See the
            property of the same name.
    '''

    def __init__(self, m, latent_omega=None, int_points=1000, **kwargs):

        r'''Initialize a spike-and-slab normal prior for fitting.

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
            fit = (
                f'mu_hat={self.mu_hat:.4g}, '
                f'sigma_hat={self.sigma_hat:.4g}, '
                f'pi_0_hat={self.pi_0_hat:.4g}'
            )

        inferred = f'inferred={self.post_means is not None}'

        return f'{type(self).__name__}(m={self.m}, latent_omega={self.omega}, {fit}, {inferred})'

    def fit(
        self, log_f, batch_size=100, max_epochs=2000, transition_steps=1000, decay_rate=0.9, lr=1E-2,
        init_mu=0.0, init_sigma=0.1, init_pi_0=0.5, conv_tol=0.1, check_every=25, seed=42,
        diagnostics=False, verbose=True
    ):

        r'''Fits the prior to the log-likelihood curves for individual markers.

        The negative log evidence is minimized by stochastic gradient descent over
        minibatches of markers, using `optax.adamw` with an exponentially decaying
        learning rate. The standard deviation is optimized on the log scale and the spike
        weight on the logit scale, so both stay in range.

        Convergence is judged by the Newton decrement[^boyd], which is the gradient of the
        negative log evidence over all markers measured in units of the standard errors of
        the estimate. This says how far the fit is from the
        optimum in the units it reports its own uncertainty in, so the default tolerance
        means the remaining distance is a tenth of that uncertainty. Measuring it costs a
        pass over every marker, so it is only measured every `check_every` epochs. Nothing
        is stored unless the fit converges, since the parameters are only meaningful at a
        stationary point. On convergence, the estimates are stored on the `theta_hat`
        attribute, which the `mu_hat`, `sigma_hat`, and `pi_0_hat` properties read.

        The inverse of the observed information the last check evaluated is stored on the
        `inv_obs_info` attribute, and the `mu_se`, `sigma_se`, and `pi_0_se` properties
        read the standard errors off its diagonal. The standard errors of the standard
        deviation and the spike weight are mapped back from their unconstrained scales by
        the delta method. A point where that information is not positive definite is not a
        minimum, and the fit reports that it did not converge rather than reporting
        standard errors from it.

        Setting `diagnostics` adds a second return value describing what the optimizer did
        at every iteration, which is one minibatch rather than one epoch. It is returned
        whether or not the fit converged. Its parameter history is on the scale the
        optimizer works with ($\mu$, $\log \sigma$, and
        $\mathrm{logit} \, \pi_0$).

        [^boyd]:
            Boyd, SP and Vandenberghe, L. Convex Optimization.
            Cambridge University Press, 2004.
            <https://web.stanford.edu/~boyd/cvxbook/>

        Args:
            log_f (lambda): The log-likelihood function. Must accept a `gene_mask` argument.
            batch_size (int): The batch size for stochastic gradient descent.
            max_epochs (int): The maximum number of gradient descent epochs.
            transition_steps (int): The number of steps to scale the decay.
            decay_rate (float): The decay rate for an exponential decay schedule.
            lr (float): The learning rate.
            init_mu (float): The initial value for $\mu$.
            init_sigma (float): The initial value for $\sigma$.
            init_pi_0 (float): The initial value for $\pi_0 \in (0, 1)$.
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

        # Negative log evidence of batch
        def nle_batch(theta, batch_indices, batch_mask):

            def log_evidence_slab(beta_grid):

                mu, sigma = theta[0], jnp.exp(theta[1])
                log_pi_1 = -jax.nn.softplus(theta[2])

                if self.omega is None:

                    log_prior_slab = jsp.stats.norm.logpdf(beta_grid, loc=mu, scale=sigma)

                else:

                    beta_grid_latent, log_inv_jac = latent_beta(beta_grid, self.omega)
                    log_prior_slab = jsp.stats.norm.logpdf(beta_grid_latent, loc=mu, scale=sigma)
                    log_prior_slab += log_inv_jac

                log_likelihood = log_f(beta_grid, gene_mask=batch_indices)
                return log_pi_1 + log_likelihood + log_prior_slab
            
            log_pi_0 = theta[2] - jax.nn.softplus(theta[2])
            log_likelihood_0 = log_f(jnp.array([0.0]), gene_mask=batch_indices)
            comp_0 = (log_pi_0 + log_likelihood_0).squeeze(axis=-1)

            comp_1 = self.integrator.integrate(log_evidence_slab)

            nle = -jsp.special.logsumexp(jnp.vstack([comp_0, comp_1]), axis=0)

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
        theta = jnp.array([init_mu, jnp.log(init_sigma), jsp.special.logit(init_pi_0)])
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
    def mu_hat(self) -> jax.Array:

        r'''The fitted mean $\hat{\mu}$ of the slab, or `None` until a converged `fit`.'''

        if self.theta_hat is None:
            return None

        return self.theta_hat[0]

    @property
    def sigma_hat(self) -> jax.Array:

        r'''The fitted standard deviation $\hat{\sigma}$ of the slab, or `None` until a converged `fit`.'''

        if self.theta_hat is None:
            return None

        return jnp.exp(self.theta_hat[1])

    @property
    def pi_0_hat(self) -> jax.Array:

        r'''The fitted weight $\hat{\pi}_0$ of the spike, which is the prior probability that a marker has no effect, or `None` until a converged `fit`.'''

        if self.theta_hat is None:
            return None

        return jsp.special.expit(self.theta_hat[2])

    @property
    def mu_se(self) -> float:

        r'''The standard error of $\hat{\mu}$, or `None` until a converged `fit`.'''

        if self.inv_obs_info is None:
            return None

        return jnp.sqrt(jnp.diag(self.inv_obs_info)[0]).item()

    @property
    def sigma_se(self) -> float:

        r'''The standard error of $\hat{\sigma}$, mapped back from the log scale by the delta method, or `None` until a converged `fit`.'''

        if self.inv_obs_info is None:
            return None

        return jnp.sqrt(self.sigma_hat**2 * jnp.diag(self.inv_obs_info)[1]).item()

    @property
    def pi_0_se(self) -> float:

        r'''The standard error of $\hat{\pi}_0$, mapped back from the logit scale by the delta method, or `None` until a converged `fit`.'''

        if self.inv_obs_info is None:
            return None

        pi_0_hat = self.pi_0_hat
        return jnp.sqrt((pi_0_hat * (1 - pi_0_hat))**2 * jnp.diag(self.inv_obs_info)[2]).item()
    
    def posterior_inference(self, log_f, use_pi_0_hat=False, batch_size=100, ci_coverage=0.95, ci_low=-5, ci_high=5, ci_points=1001):

        r'''Posterior inference after fitting the model.

        After fitting the prior, we estimate the posterior by direct integration.
        Specifically, we first evaluate the conditional evidence

        \[
            \begin{align*}
                f_{\hat{\beta} \mid Z} ( \hat{\beta}_i \mid Z = 0 ) &= f_{\hat{\beta} \mid \beta} ( \hat{\beta}_i \mid 0 ) \\
                f_{\hat{\beta} \mid Z} ( \hat{\beta}_i \mid Z = 1 ) &= \int_{\mathbb{R}} f_{\hat{\beta} \mid \beta} ( \hat{\beta}_i \mid \beta_i )
                f_{\beta} ( \beta_i \,; \mu, \sigma^2 ) \, d\beta_i
            \end{align*}
        \]

        for each marker. Next, we estimate the posterior *responsibilities* for each marker,
        which are the probabilities of the gene coming from a specific component given
        the observed value. That is,

        \[
            \begin{align*}
                \tilde{\pi}_{ik} &= \mathbb{P} ( Z_i = k \mid \hat{\beta}_i ) \\
                &= \frac{ \pi_k \, f_{\hat{\beta} \mid Z} ( \hat{\beta}_i \mid Z_i = k ) }{ \pi_0 \,
                f_{\hat{\beta} \mid Z} ( \hat{\beta}_i \mid Z_i = 0 ) + \pi_1 \, f_{\hat{\beta} \mid Z} ( \hat{\beta}_i \mid Z_i = 1 ) } \,.
            \end{align*}
        \]

        Then, we evaluate the posterior density as

        \[
            \begin{align*}
                f_{\beta \mid \hat{\beta}} ( \beta_i \mid \hat{\beta}_i ) &= \tilde{\pi}_{i0} \, f_{\beta \mid \hat{\beta}, Z} ( \beta_i \mid \hat{\beta}_i, Z = 0 ) + 
                \tilde{\pi}_{i1} \, f_{\beta \mid \hat{\beta}, Z} ( \beta_i \mid \hat{\beta}_i, Z = 1 ) \\
                &= \tilde{\pi}_{i0} \, \delta(\beta_i) + 
                \frac{\tilde{\pi}_{i1} \, f_{\hat{\beta} \mid \beta} ( \hat{\beta}_i \mid \beta_i ) \, f_{\beta} ( \beta_i \,; \mu, \sigma^2 )}{ f_{\hat{\beta} \mid Z} ( \hat{\beta}_i \mid Z = 1 ) } \,.
            \end{align*}
        \]

        Using the posterior density, we estimate the posterior mean as

        \[
            \begin{align*}
                \mathbb{E} [ \beta_i \mid \hat{\beta}_i ] &= \int_{\mathbb{R}} \beta_i \,
                f_{\beta \mid \hat{\beta}} ( \beta_i \mid \hat{\beta}_i ) \, d\beta_i \\
                &= \frac{\tilde{\pi}_{i1}}{f_{\hat{\beta} \mid Z} ( \hat{\beta}_i \mid Z = 1 )} \int_{\mathbb{R}} \beta_i \,
                f_{\hat{\beta} \mid \beta} ( \hat{\beta}_i \mid \beta_i ) \, f_{\beta} ( \beta_i \,; \mu, \sigma^2 ) \, d\beta_i \,.
            \end{align*}
        \]

        The spike contributes no mass to the posterior mean, so only the slab is
        integrated, over the quadrature grid of the integrator. The credible intervals and
        the sign densities instead use a separate, equidistant, bounded grid, since they
        are read off an empirical cumulative density function that requires ordered,
        evenly spaced points. The slab is normalized over that grid and the atom is then
        added to every grid point at or above zero. Slab mass outside `(ci_low, ci_high)`
        is therefore redistributed, so the bounds should be wide enough to cover the
        posterior of every marker.

        The summaries are stored on the prior rather than returned. The `post_means`,
        `ci_lb`, `ci_ub`, `lfdr`, and `lfsr` attributes each hold one entry per marker, and
        the `posterior_info` property collects them into a data frame alongside q-values
        and s-values. The local false discovery rate is the posterior mass on the null
        component, and the local false sign rate is the smaller of the posterior mass on
        the non-positive and the non-negative reals, each of which includes the atom at zero.

        By default, the null component is weighted by $\pi_0 = 1$ instead of the fitted
        $\hat{\pi}_0$ when the responsibilities are formed. The reweighting applies to the
        numerator only, so the marginal in the denominator is still the fitted one, and the
        mass left over after bounding the null responsibility is split across the non-null
        components in proportion to their fitted responsibilities. This bounds the null
        responsibility from above, which makes the local false discovery and sign rates
        conservative, and it pulls the posterior mean towards zero and widens the credible
        intervals by the same reweighting. Set `use_pi_0_hat` to weight the null component
        by $\hat{\pi}_0$ instead, which recovers the posterior of the fitted prior.

        Args:
            log_f (lambda): The log-likelihood function. Must accept a `gene_mask` argument.
            use_pi_0_hat (bool): Whether to weight the null component by the fitted
                $\hat{\pi}_0$ rather than the conservative $\pi_0 = 1$.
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

        mu_hat, sigma_hat = self.mu_hat, self.sigma_hat
        pi_0_hat = self.pi_0_hat

        # Create a mask for the batches
        steps_per_epoch = (self.m + batch_size - 1) // batch_size
        num_samples = steps_per_epoch * batch_size
        samples_to_add = num_samples - self.m
        indices = jnp.pad(jnp.arange(self.m), (0, samples_to_add), mode='wrap').reshape(steps_per_epoch, batch_size)

        # Create grid to estimate confidence intervals
        ci_grid = jnp.linspace(ci_low, ci_high, ci_points)
        pos_idx = jnp.searchsorted(ci_grid, 0.0, side='left')

        @jax.jit
        def process_batch(batch_indices):

            def log_prior(beta_grid):

                if self.omega is None:

                    log_prior = jsp.stats.norm.logpdf(beta_grid, loc=mu_hat, scale=sigma_hat)

                else:

                    beta_grid_latent, log_inv_jac = latent_beta(beta_grid, self.omega)
                    log_prior = jsp.stats.norm.logpdf(beta_grid_latent, loc=mu_hat, scale=sigma_hat)
                    log_prior += log_inv_jac

                return log_prior

            log_f_batch = partial(log_f, gene_mask=batch_indices)

            # Estimate log evidence of slab
            ll = self.integrator.evaluate_on_grid(log_f_batch)
            ll_max = ll.max(axis=-1)[:, None]
            ll -= ll_max
            lpr_slab = self.integrator.evaluate_on_grid(log_prior)
            lj_slab = ll + lpr_slab
            le_slab = self.integrator.integrate(log_f_evals=lj_slab)

            # Estimate log-likelihood at spike
            ll_0 = log_f_batch(jnp.array([0.0]))
            ll_0 -= ll_max

            # Log conditional evidence
            log_g = jnp.hstack((ll_0, le_slab[:, None]))
            pi_hat = jnp.log(jnp.array([pi_0_hat, 1 - pi_0_hat]))

            # Posterior responsibilities
            log_pi_tilde = log_responsibilities(log_g, pi_hat, use_pi_0_hat=use_pi_0_hat)

            # Estimate posterior means
            def post_mean_integrand(beta_grid):
                
                signs = jnp.sign(beta_grid[None, :])
                abs_int = jnp.log(jnp.abs(beta_grid[None, :])) + ll + lpr_slab
                return abs_int, signs
            
            lpm_slab_abs, lpm_slab_sign = self.integrator.integrate_signed(post_mean_integrand)
            post_means_slab = lpm_slab_sign * jnp.exp(lpm_slab_abs)
            
            pm_comps = jnp.hstack((jnp.zeros(ll.shape[0])[:, None], post_means_slab[:, None]))
            
            lpm_abs, lpm_sign = jsp.special.logsumexp(a=log_pi_tilde - log_g, b=pm_comps, axis=-1, return_sign=True)
            post_means = lpm_sign * jnp.exp(lpm_abs)

            # Estimate posterior evaluations at a fine grid
            ll = log_f_batch(ci_grid)
            ll -= ll_max
            lpr_slab = log_prior(ci_grid)
            lj_slab = ll + lpr_slab
            lp_slab = lj_slab + log_pi_tilde[:, None, 1] - log_g[:, None, 1]

            # Use fine grid to estimate credible intervals
            ci_grid_delta = ci_grid[-1] - ci_grid[-2]
            scaled_lp = lp_slab + jnp.log(ci_grid_delta)
            scaled_lp -= jsp.special.logsumexp(scaled_lp, axis=-1)[:, None]  # Ensure that the eCDF is between 0 and 1
            scaled_lp += log_pi_tilde[:, None, 1]  # Ensure that the eCDF is between 0 and pi_tilde_1
            log_ecdf = jax.vmap(log_cumsum)(scaled_lp)

            # Add spike component to eCDF
            log_ecdf = log_ecdf.at[:, pos_idx:].set(jnp.logaddexp(log_ecdf[:, pos_idx:], log_pi_tilde[:, None, 0]))

            # Compute credible intervals and the local false discovery and sign rates
            ci_lb, ci_ub, lfdr, lfsr = posterior_summaries(log_ecdf, ci_grid, ci_grid_delta, ci_coverage)

            return post_means, ci_lb, ci_ub, lfdr, lfsr

        def process(_, batch_indices):
            return 0.0, process_batch(batch_indices)
        _, (post_means, ci_lb, ci_ub, lfdr, lfsr) = jax.lax.scan(process, 0.0, indices)

        self.post_means = post_means.flatten()[:self.m]
        self.ci_lb = ci_lb.flatten()[:self.m]
        self.ci_ub = ci_ub.flatten()[:self.m]
        self.lfdr = lfdr.flatten()[:self.m]
        self.lfsr = lfsr.flatten()[:self.m]

    @property
    def posterior_info(self) -> pd.DataFrame:

        r'''The posterior summaries of every marker, or `None` until `posterior_inference`.

        One row per marker, in the order the markers were given to the likelihood, with the
        columns `beta_pm`, `beta_ci_lb`, `beta_ci_ub`, `beta_lfdr`, `beta_lfsr`, `beta_q`,
        and `beta_s`. The q-value and the s-value of a marker are the cumulative means of the
        local false discovery rates and of the local false sign rates up to and including
        it, so each one estimates the error rate of the set of markers ranked at least as
        highly by the corresponding rate.
        '''

        if self.post_means is None:
            return None

        return posterior_frame(
            self.post_means, self.ci_lb, self.ci_ub, self.lfdr, self.lfsr
        )
