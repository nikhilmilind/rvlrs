r'''Empirical Bayes inference with a signed adaptive shrinkage prior on the effect sizes.

Provides the `ASHHalfNormalPrior` class, which fits an adaptive shrinkage (ASH) prior[^ash] to
per-marker log-likelihood curves and then performs posterior inference for each marker. The
prior is a point mass at zero plus a mixture of half-normal densities over a fixed grid of
scales, with each scale appearing twice, once supported on the positive reals and once on
the negative reals. Unlike `ASHPrior`, whose normal components are symmetric, this lets the
fitted prior be asymmetric about zero, so a preponderance of effects in one direction can be
learned from the data.

Because the component densities are fixed, the log evidence is linear in the mixture
weights, so fitting is a convex problem over the simplex rather than a gradient descent on
unconstrained parameters. The component integrals are evaluated once, up front, and the
weights are then optimized with the Cauchy-Simplex algorithm. The posterior is obtained by
computing the responsibility of each component for each marker and integrating against the
components.

The prior can be placed on either the log-odds scale or the latent liability scale. On the
latent scale, the components are evaluated at the transformed effect sizes and corrected by
the log inverse Jacobian of the transform, so the integration still happens over the
log-odds grid on which the likelihood is defined. The transform maps zero to zero and is
monotone, so the side of the prior a grid point falls on is the same on either scale.

[^ash]:
    Stephens M. False discovery rates: a new deal. *Biostatistics*. 18(2):275-294, 2017.
    <https://doi.org/10.1093/biostatistics/kxw041>
'''

from functools import partial

import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
import pandas as pd

from ..integrator import SinhTrapezoidInfIntegrator
from ..util import (
    latent_beta,
    log_cumsum,
    log_responsibilities,
    posterior_frame,
    posterior_summaries,
)
from .diagnostics import SimplexDiagnostics

_DEFAULT_SCALES = np.array([0.1, 0.5, 1.0])



class ASHHalfNormalPrior:

    r'''A signed adaptive shrinkage prior on the effect sizes, fit by convex optimization.

    The half-normal distributions are

    \[
        \begin{align*}
            \mathcal{HN}_\oplus \left( x \,; \sigma^2 \right) &= \sqrt{\frac{2}{\pi\sigma^2}} \exp \left( -\frac{x^2}{2\sigma^2} \right) \mathbb{I} [x > 0] \\
            \mathcal{HN}_\ominus \left( x \,; \sigma^2 \right) &= \sqrt{\frac{2}{\pi\sigma^2}} \exp \left( -\frac{x^2}{2\sigma^2} \right) \mathbb{I} [x < 0] \,.
        \end{align*}
    \]

    Fits the prior distribution for 

    \[
        \begin{align*}
            \hat{\beta} \mid \beta &\sim \mathcal{P}_{\hat{\beta} \mid \beta} \\
            \beta &\sim \pi_0 \, \delta(\cdot) + \sum_{k=1}^K \pi_k \, \mathcal{HN}_{d_k} (\sigma^2_k) \,,
        \end{align*}
    \]

    where $f_{\hat{\beta} \mid \beta} (\cdot)$ is the PDF of the observations. The Dirac
    measure $\delta(\cdot)$ represents a point mass at zero.
    The adaptive shrinkage (ASH) prior is composed of a point mass and a mixture of half-normal
    densities with varying scales $\lbrace \sigma^2_k \rbrace_{k=0}^K$ and supports $d_k \in 
    \lbrace \oplus, \ominus \rbrace$. We set $\sigma^2_0 = 0$.

    An alternative but equivalent hierarchical model is

    \[
        \begin{align*}
            \hat{\beta} \mid \beta &\sim \mathcal{P}_{\hat{\beta} \mid \beta} \\
            \beta \mid Z &\sim \mathcal{HN}_{d_Z} ( \sigma^2_Z ) \\
            Z &\sim \mathrm{Categorical} (\bm{\uppi}) \,.
        \end{align*}
    \]
    
    The log-likelihood is

    \[
        \ell (\beta \mid \hat{\beta}) = \log f_{\hat{\beta} \mid \beta} (\hat{\beta} \mid \beta) \,,
    \]

    which must be provided for numerical integration.
    
    Fitting the mixture weights can be posed as a convex optimization problem. First,
    we estimate the integrals

    \[
        g_k (\hat{\beta}_i) = f_{\hat{\beta} \mid Z} ( \hat{\beta}_i \mid Z = k ) =
        \int_{\mathbb{R}} f_{\hat{\beta} \mid \beta} ( \hat{\beta}_i \mid \beta_i ) \,
        \mathcal{HN}_{d_k} ( \beta_i \,; \sigma^2_k ) \, d\beta_i
    \]

    for the grid of scales $\lbrace \sigma^2_k \rbrace_{k=0}^K$. Then, the mixture
    weights can be estimated by solving

    \[
        \begin{align*}
            \maximize_{\bm{\uppi}} &\quad \sum_{i=1}^n \log \left[ \pi_0 \, f_{\hat{\beta} \mid \beta} ( \hat{\beta}_i \mid 0 )
            + \sum_{k=1}^K \pi_k \, g_k (\hat{\beta}_i) \right] \\
            \subjectto &\quad \mathbf{1}^\top \bm{\uppi} = 1 \,, \quad \bm{\uppi} \succeq \mathbf{0} \,,
        \end{align*}
    \]
    
    which we solve using the Cauchy-Simplex algorithm[^cauchy-simplex].

    Only the weights are fit; the grid of scales is fixed at construction. Because the
    component densities do not depend on the weights, the integrals $g_k$ are evaluated
    once, up front, and the optimization then runs on those cached values rather than
    re-integrating at every step. Call `fit` before `posterior_inference` or `mean`, since
    both use the fitted weights.

    [^cauchy-simplex]:
        Chok J and Vasil GM. Optimization over a probability simplex.
        *Journal of Machine Learning Research*, 26(73):1-35, 2025.
        <http://jmlr.org/papers/v26/23-1166.html>

    Attributes:
        m (int): The number of markers.
        omega (float): The prevalence of the trait, or `None` if the prior is placed on
            the log-odds scale.
        integrator (SinhTrapezoidInfIntegrator): The integrator for estimating the log evidence.
        scales (jax.Array): The grid of standard deviations $\lbrace \sigma_k \rbrace_{k=1}^K$
            of the components. Note that these are standard deviations, while the model
            above is written in terms of the variances $\sigma^2_k$.
        pi_hat (jax.Array): The fitted mixture weights $\hat{\bm{\uppi}}$, of length $2K+1$,
            laid out as the point mass, then the positive components in the order of
            `scales`, then the negative ones in the same order, which is `None` until a
            converged `fit`. A dropped component has a weight of exactly zero rather than a
            small one, and it is one the fit rejected at its optimum rather than one it lost
            along the way, so a prior can shed one side of zero entirely. There are no
            standard errors to report, since the observed information of a weight the fit
            dropped to zero is not defined.
        mean (float): The mean of the fitted prior. See the property of the same name.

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

    def __init__(self, m, latent_omega=None, int_points=1000, scales=_DEFAULT_SCALES, **kwargs):

        r'''Initialize an ASH half-normal prior for fitting.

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
            scales (numpy.array): The standard deviations of the components. Each scale is
                used twice, once on each side of zero, and the point mass is added on top,
                so the fitted weights are of length $2K+1$.
            kwargs (dict): Keyword arguments for the integrator.
        '''

        self.m = m
        self.omega = latent_omega
        self.integrator = SinhTrapezoidInfIntegrator(int_points, **kwargs)
        self.scales = jnp.array(scales)

        self.pi_hat = None

        self.post_means = None
        self.ci_lb = None
        self.ci_ub = None
        self.lfdr = None
        self.lfsr = None

    def __repr__(self):

        r'''A summary of the prior, its grid of scales, its fitted weights, and its posterior state.'''

        return (
            f'{type(self).__name__}(m={self.m}, latent_omega={self.omega}, '
            f'n_scales={self.scales.shape[0]}, fitted={self.pi_hat is not None}, '
            f'inferred={self.post_means is not None})'
        )

    def fit(
        self, log_f, batch_size=100, epsilon=1E-10, max_iter=5000,
        conv_tol=1E-5, line_search_max_iter=60, lr_epsilon=1E-2, diagnostics=False,
        verbose=True
    ):

        r'''Fits the prior to the log-likelihood curves for individual markers.

        The component integrals $g_k$ are evaluated first, in batches of markers, and
        cached. Each scale contributes two components, one per side of zero, so there are
        $2K+1$ of them counting the point mass. Only the weights are then optimized, by the
        Cauchy-Simplex algorithm[^cauchy-simplex], which keeps the iterates on the simplex
        without projection. Components whose weight falls below `epsilon` are dropped from
        the active set and stay dropped, so the prior sheds scales, or whole sides, that it
        does not need over the course of the fit.

        Each iteration picks its step size by a line search. The largest step that keeps
        every weight non-negative, `eta_max`, would set at least one weight to exactly zero.
        Since a weight below `epsilon` leaves the active set for good, the search stops at
        `(1 - lr_epsilon) * eta_max` instead. This means each weight keeps at least the
        fraction `lr_epsilon` of its previous value at every iteration. `lr_epsilon` must
        lie strictly between 0 and 1. A small value allows large steps that prune
        unsupported components quickly, at the risk of dropping one before it can recover.
        A large value takes cautious steps that prune slowly and may need more iterations.
        To protect weights of at least `w`, keep `lr_epsilon` above `epsilon / w`.

        The convex objective is

        \[
            f(\bm{\uppi}) = -\sum_{i=1}^n \log \left[ \pi_0 \, f_{\hat{\beta} \mid \beta} ( \hat{\beta}_i \mid 0 )
            + \sum_{k=1}^{2K} \pi_k \, g_k (\hat{\beta}_i) \right] \,,
        \]

        and the gradient is

        \[
            \nabla_{\bm{\uppi}} f (\bm{\uppi}) = -\sum_{i=1}^n \frac{1}{\pi_0 \, f_{\hat{\beta} \mid \beta} ( \hat{\beta}_i \mid 0 )
            + \sum_{k=1}^{2K} \pi_k \, g_k (\hat{\beta}_i)} \begin{bmatrix}
                f_{\hat{\beta} \mid \beta} ( \hat{\beta}_i \mid 0 ) & g_1 (\hat{\beta}_i) & \cdots & g_{2K} (\hat{\beta}_i)
            \end{bmatrix}
        \]

        Convergence is judged by the Frank-Wolfe gap[^fw_gap] per marker. This is a linearization
        of the objective function at the current iteration. Because the problem is
        convex, the hyperplane is below the objective function, and this gap is guaranteed to be an
        upper bound on the log evidence per marker that the best weights would add.

        Nothing is stored unless the fit converges, since the weights are only meaningful at
        an optimum. On convergence they are stored on the `pi_hat` attribute.

        The batching only controls how the component integrals are evaluated; the
        optimization itself uses all markers at once, so `batch_size` affects memory rather
        than the fit.

        Setting `diagnostics` adds a second return value describing what the optimizer did
        at every iteration. It is returned whether or not the fit converged. Its weight
        history is laid out like the weights the fit stores, which is the point mass, then
        the positive components, then the negative ones.

        [^cauchy-simplex]:
            Chok J and Vasil GM. Optimization over a probability simplex.
            *Journal of Machine Learning Research*, 26(73):1-35, 2025.
            <http://jmlr.org/papers/v26/23-1166.html>

        [^fw_gap]:
            Jaggi, M. Revisiting Frank-Wolfe: Projection-Free Sparse Convex Optimization.
            *Proceedings of Machine Learning Research*. 28(1):427-435, 2013.
            <https://proceedings.mlr.press/v28/jaggi13.html>

        Args:
            log_f (lambda): The log-likelihood function. Must accept a `gene_mask` argument.
            batch_size (int): The batch size.
            epsilon (float): The weight below which a component is dropped.
            max_iter (int): The maximum number of optimization steps.
            conv_tol (float): The largest Frank-Wolfe gap per marker, in nats, that counts
                as converged.
            line_search_max_iter (int): The number of bisections the line search takes,
                which fixes its cost rather than its accuracy.
            lr_epsilon (float): The fraction of the largest feasible step held back by the
                line search, as a safeguard against zeroing a component in one step. Keep
                it above `epsilon` divided by the smallest weight worth retaining.
            diagnostics (bool): Also return the per-iteration diagnostics of the descent.
            verbose (bool): Report each stage as it starts. The optimization runs inside a
                single compiled call, so there is no per-iteration progress to report.

        Returns:
            converged (bool): Whether the fit converged before `max_iter` steps.
            simplex_diagnostics (SimplexDiagnostics): What the optimizer did at each
                iteration, which is only returned if `diagnostics` is set.
        '''

        # Create a mask for the batches
        steps_per_epoch = (self.m + batch_size - 1) // batch_size
        num_samples = steps_per_epoch * batch_size
        samples_to_add = num_samples - self.m
        indices = jnp.pad(jnp.arange(self.m), (0, samples_to_add), mode='wrap').reshape(steps_per_epoch, batch_size)

        @jax.jit
        def calculate_log_g(batch_indices):

            log_likelihood_0 = log_f(jnp.array([0.0]), gene_mask=batch_indices)

            # Log mixture integrals
            def log_g_k_batch(beta_sd, sign, batch_indices):

                def log_evidence(beta_grid):

                    if self.omega is None:

                        log_prior = jsp.stats.norm.logpdf(beta_grid, loc=0, scale=beta_sd) + jnp.log(2)
                        log_prior = jnp.where(sign * beta_grid < 0.0, -jnp.inf, log_prior)
                    
                    else:

                        beta_grid_latent, log_inv_jac = latent_beta(beta_grid, self.omega)
                        log_prior = jsp.stats.norm.logpdf(beta_grid_latent, loc=0, scale=beta_sd) + jnp.log(2)
                        log_prior = jnp.where(sign * beta_grid_latent < 0.0, -jnp.inf, log_prior)
                        log_prior += log_inv_jac
                    
                    log_likelihood = log_f(beta_grid, gene_mask=batch_indices)
                    return log_likelihood + log_prior
                
                return self.integrator.integrate(log_evidence)
            
            log_g_k_batch_scale = jax.vmap(log_g_k_batch, in_axes=(0, None, None))

            return jnp.vstack([
                log_likelihood_0.flatten(),
                log_g_k_batch_scale(self.scales, 1.0, batch_indices),
                log_g_k_batch_scale(self.scales, -1.0, batch_indices)
            ]).T

        k = 2 * self.scales.shape[0] + 1
        def process(_, batch_indices):
            return 0.0, calculate_log_g(batch_indices)
        _, log_g = jax.lax.scan(process, 0.0, indices)
        log_g = log_g.reshape(-1, k)[:self.m]
        log_g.block_until_ready()

        if verbose:
            print('Numerical integration completed.')

        # Use the Cauchy-Simplex algorithm to optimize
        @jax.jit
        def cauchy_simplex_iteration(state):

            pi, diagnostics_history, suboptimality, i = state

            log_evidence = jsp.special.logsumexp(log_g + jnp.log(pi), axis=-1)
            grad_f = -jnp.exp(log_g - log_evidence[:, None]).sum(axis=0)
            mean_grad = pi @ grad_f

            # The Frank-Wolfe gap
            suboptimality = (mean_grad - grad_f.min()) / self.m

            # Determine current active set
            active_set = pi >= epsilon

            # Determine bound on step size
            step_bound = jnp.where(active_set, grad_f, -jnp.inf).max()
            step_bound -= jnp.where(active_set, pi * grad_f, 0).sum()
            eta_max = jnp.where(step_bound > 0, 1 / step_bound, 0.0)

            # Derivative of objective with respect to step size for line search
            @jax.jit
            def f_grad_eta(eta):

                step_dir = pi * (grad_f - jnp.where(active_set, (pi * grad_f), 0).sum())
                log_step_dir = jnp.log(jnp.abs(step_dir))
                sign_step_dir = jnp.sign(step_dir)
                log_num_step, sign_num_step = jsp.special.logsumexp(
                    log_g + jnp.where(active_set, log_step_dir, -jnp.inf),
                    b=sign_step_dir, axis=-1, return_sign=True
                )

                pi_step = pi - eta * step_dir
                le_step = jsp.special.logsumexp(
                    log_g + jnp.where(active_set, jnp.log(pi_step), -jnp.inf),
                    axis=-1
                )

                return (sign_num_step * jnp.exp(log_num_step - le_step)).sum()

            # Line search for optimal step size using simple bisection method
            @jax.jit
            def eta_line_search_bisection(_, carry):

                eta_start, f_eta_start, eta_end, f_eta_end = carry
                eta_midpoint = (eta_start + eta_end) / 2
                grad_midpoint = f_grad_eta(eta_midpoint)

                return jax.lax.cond(
                    jnp.sign(grad_midpoint) == jnp.sign(f_eta_start),
                    lambda: (eta_midpoint, grad_midpoint, eta_end, f_eta_end),
                    lambda: (eta_start, f_eta_start, eta_midpoint, grad_midpoint)
                )

            eta_start, _, eta_end, _ = jax.lax.fori_loop(
                0, line_search_max_iter, eta_line_search_bisection, (
                    0.0, f_grad_eta(0.0),
                    eta_max * (1 - lr_epsilon), f_grad_eta(eta_max * (1 - lr_epsilon))
                )
            )
            eta = (eta_start + eta_end) / 2

            # New value for weights with optimal step size
            pi_tilde = grad_f - jnp.where(active_set, pi * grad_f, 0.0).sum()
            pi_tilde *= eta * pi
            pi_tilde = pi - pi_tilde
            pi_tilde = jnp.where(active_set, pi_tilde, 0.0)

            pi_tilde = jnp.clip(pi_tilde, 0.0, None)
            pi_tilde = pi_tilde / pi_tilde.sum()

            delta = pi_tilde - pi

            if diagnostics:
                diagnostics_history = diagnostics_history.update(
                    i,
                    loss=-log_evidence.sum(),
                    suboptimality=suboptimality,
                    weights=pi,
                    step_norm=jnp.linalg.norm(delta),
                    step_size=eta,
                    max_step_size=eta_max,
                    n_active=active_set.sum()
                )

            pi = pi_tilde

            return pi, diagnostics_history, suboptimality, i + 1

        @jax.jit
        def cauchy_simplex_stopping_condition(state):

            _, _, suboptimality, i = state
            return jnp.logical_and(suboptimality >= conv_tol, i < max_iter)

        if verbose:
            print('Using Cauchy-Simplex algorithm to estimate component weights.')

        pi_init = jnp.full(k, 1 / k)
        diagnostics_history_init = SimplexDiagnostics.empty(max_iter, k) if diagnostics else None
        pi, diagnostics_history, _, iterations = jax.lax.while_loop(
            cauchy_simplex_stopping_condition,
            cauchy_simplex_iteration,
            (pi_init, diagnostics_history_init, jnp.inf, jnp.asarray(0))
        )

        if diagnostics:
            simplex_diagnostics = jax.tree.map(
                lambda history: history[:iterations], diagnostics_history
            )

        if iterations >= max_iter:
            return (False, simplex_diagnostics) if diagnostics else False

        self.pi_hat = pi

        return (True, simplex_diagnostics) if diagnostics else True
    
    def posterior_inference(self, log_f, use_pi_0_hat=False, batch_size=100, ci_coverage=0.95, ci_low=-5, ci_high=5, ci_points=1001):

        r'''Posterior inference after fitting the model.

        After fitting the prior, we estimate the posterior by direct integration.
        Specifically, we first evaluate the conditional evidence

        \[
            \begin{align*}
                f_{\hat{\beta} \mid Z} ( \hat{\beta}_i \mid Z=k ) &= \int_{\mathbb{R}} f_{\hat{\beta} \mid \beta} ( \hat{\beta}_i \mid \beta_i ) \,
                \mathcal{HN}_{d_k} ( \beta_i \,; \sigma^2_k ) \, d\beta_i \\
                &\overset{\triangle}{=} g_k (\hat{\beta}_i)
            \end{align*}
        \]

        for each marker. Next, we estimate the posterior *responsibilities* for each marker,
        which are the probabilities of the gene coming from a specific component given
        the observed value. That is,

        \[
            \begin{align*}
                \tilde{\pi}_{ik} &= \mathbb{P} ( Z_i = k \mid \hat{\beta}_i ) \\
                &= \frac{ \pi_k \, f_{\hat{\beta} \mid Z} ( \hat{\beta}_i \mid Z_i = k ) }{ \sum_{\ell = 0}^K \pi_\ell \,
                f_{\hat{\beta} \mid Z} ( \hat{\beta}_i \mid Z_i = \ell ) } \\
                &= \frac{ \pi_k \, g_k(\hat{\beta}_i) }{ \sum_{\ell = 0}^K \pi_\ell \, g_\ell (\hat{\beta}_i) } \,.
            \end{align*}
        \]

        Then, we evaluate the posterior density as

        \[
            \begin{align*}
                f_{\beta \mid \hat{\beta}} ( \beta_i \mid \hat{\beta}_i ) &= \tilde{\pi}_{i0} \, f_{\beta \mid \hat{\beta}, Z} ( \beta_i \mid \hat{\beta}_i, Z = 0 ) + 
                \sum_{k=1}^K \tilde{\pi}_{ik} \, f_{\beta \mid \hat{\beta}, Z} ( \beta_i \mid \hat{\beta}_i, Z = k ) \\
                &= \tilde{\pi}_{i0} \, \delta(\beta_i) + \sum_{k=1}^K
                \frac{\tilde{\pi}_{ik} \, f_{\hat{\beta} \mid \beta} ( \hat{\beta}_i \mid \beta_i ) \, \mathcal{HN}_{d_k} ( \beta_i \,; \sigma^2_k )}{g_k(\hat{\beta}_i)} \,.
            \end{align*}
        \]

        Using the posterior density, we estimate the posterior mean as

        \[
            \begin{align*}
                \mathbb{E} [ \beta_i \mid \hat{\beta}_i ] &= \int_{\mathbb{R}} \beta_i \,
                f_{\beta \mid \hat{\beta}} ( \beta_i \mid \hat{\beta}_i ) \, d\beta_i \\
                &= \sum_{k=1}^K \frac{\tilde{\pi}_{ik}}{g_k(\hat{\beta}_i)} \int_{\mathbb{R}} \beta_i \,
                f_{\hat{\beta} \mid \beta} ( \hat{\beta}_i \mid \beta_i ) \, \mathcal{HN}_{d_k} ( \beta_i \,; \sigma^2_k ) \, d\beta_i \,.
            \end{align*}
        \]

        The point mass contributes no mass to the posterior mean, so only the half-normal
        components are integrated, over the quadrature grid of the integrator. Each
        component is restricted to its own side of zero, so the integrand is masked to
        that side rather than integrated over the whole line. The credible intervals and
        the sign densities instead use a separate, equidistant, bounded grid, since they
        are read off an empirical cumulative density function that requires ordered,
        evenly spaced points. The half-normal components are normalized over that grid and
        the point mass is then added to every grid point at or above zero. Component mass
        outside `(ci_low, ci_high)` is therefore redistributed, so the bounds should be
        wide enough to cover the posterior of every marker.

        The summaries are stored on the prior rather than returned. The `post_means`,
        `ci_lb`, `ci_ub`, `lfdr`, and `lfsr` attributes each hold one entry per marker, and
        the `posterior_info` property collects them into a data frame alongside q-values
        and s-values. The local false discovery rate is the posterior mass on the null
        component, and the local false sign rate is the smaller of the posterior mass on
        the non-positive and the non-negative reals, each of which includes the point mass at zero.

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
            RuntimeError: If the prior has no `pi_hat`, which is the case until a converged
                `fit`.
        '''

        if self.pi_hat is None:
            raise RuntimeError('The prior must be fit with fit before posterior inference')

        pi_hat = self.pi_hat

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

            log_f_batch = partial(log_f, gene_mask=batch_indices)

            ll = self.integrator.evaluate_on_grid(log_f_batch)
            ll_max = ll.max(axis=-1)[:, None]
            ll -= ll_max
            ll_0 = log_f_batch(jnp.array([0.0]))
            ll_0 -= ll_max

            def log_g_k(beta_sd, sign):

                def log_evidence(beta_grid):

                    if self.omega is None:

                        lpr = jsp.stats.norm.logpdf(beta_grid, loc=0, scale=beta_sd)  + jnp.log(2)
                        lpr = jnp.where(sign * beta_grid < 0.0, -jnp.inf, lpr)

                    else:

                        beta_grid_latent, log_inv_jac = latent_beta(beta_grid, self.omega)
                        lpr = jsp.stats.norm.logpdf(beta_grid_latent, loc=0, scale=beta_sd)  + jnp.log(2)
                        lpr = jnp.where(sign * beta_grid_latent < 0.0, -jnp.inf, lpr)
                        lpr += log_inv_jac

                    return ll + lpr
                
                return self.integrator.integrate(log_evidence)
            
            log_g_k_scale = jax.vmap(log_g_k, in_axes=(0, None))

            # Log conditional evidence
            log_g = jnp.vstack([
                ll_0.flatten(),
                log_g_k_scale(self.scales, 1.0),
                log_g_k_scale(self.scales, -1.0)
            ]).T

            # Posterior responsibilities
            log_pi_tilde = log_responsibilities(log_g, jnp.log(pi_hat), use_pi_0_hat=use_pi_0_hat)

            # Estimate posterior means
            def post_means_g_k(beta_sd, sign):

                def post_mean_integrand(beta_grid):

                    lpr = jsp.stats.norm.logpdf(beta_grid, loc=0, scale=beta_sd) + jnp.log(2)
                    lpr = jnp.where(sign * beta_grid < 0.0, -jnp.inf, lpr)
                    signs = jnp.sign(beta_grid[None, :])
                    signs = jnp.where(sign * beta_grid < 0.0, 0, signs)
                    abs_int = jnp.log(jnp.abs(beta_grid[None, :])) + ll + lpr
                    return abs_int, signs

                lpm_abs, lpm_sign = self.integrator.integrate_signed(post_mean_integrand)
                return lpm_sign * jnp.exp(lpm_abs)

            post_means_g_k_scale = jax.vmap(post_means_g_k, in_axes=(0, None))

            pm_comps = jnp.vstack([
                jnp.zeros(batch_size),
                post_means_g_k_scale(self.scales, 1.0),
                post_means_g_k_scale(self.scales, -1.0)
            ]).T

            lpm_abs, lpm_sign = jsp.special.logsumexp(a=log_pi_tilde - log_g, b=pm_comps, axis=-1, return_sign=True)
            post_means = lpm_sign * jnp.exp(lpm_abs)

            # Estimate posterior evaluations at a fine grid
            ll = log_f_batch(ci_grid)[:, :, None]
            ll -= ll_max[:, :, None]
            lpr_comps = jsp.stats.norm.logpdf(ci_grid[:, None], loc=0, scale=self.scales[None, :]) + jnp.log(2)
            lpr_comps = jnp.hstack([
                jnp.where(ci_grid[:, None] < 0.0, -jnp.inf, lpr_comps),
                jnp.where(ci_grid[:, None] > 0.0, -jnp.inf, lpr_comps)
            ])
            lj_comps = ll + lpr_comps[None, :, :]
            lp_comps = jsp.special.logsumexp(lj_comps + log_pi_tilde[:, None, 1:] - log_g[:, None, 1:], axis=-1)

            # Use fine grid to estimate credible intervals
            ci_grid_delta = ci_grid[-1] - ci_grid[-2]
            scaled_lp = lp_comps + jnp.log(ci_grid_delta)
            scaled_lp -= jsp.special.logsumexp(scaled_lp, axis=-1)[:, None]  # Ensure that the eCDF is between 0 and 1
            scaled_lp += jsp.special.logsumexp(log_pi_tilde[:, 1:], axis=-1)[:, None]  # Ensure that the eCDF is between 0 and pi_tilde_comps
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

    @property
    def mean(self) -> float:

        r'''The mean of the fitted prior.

        A half-normal density with standard deviation $\sigma_k$ has mean
        $\sigma_k \sqrt{2 / \pi}$ on the positive side and the negative of that on the
        negative side, and the point mass contributes nothing. The mean of the prior is
        therefore

        \[
            \mathbb{E} [ \beta ] = \sqrt{\frac{2}{\pi}} \left[ \sum_{k \,:\, d_k = \oplus}
            \hat{\pi}_k \, \sigma_k - \sum_{k \,:\, d_k = \ominus} \hat{\pi}_k \, \sigma_k \right] \,.
        \]

        This is the mean of the prior itself, not of the posterior. It is zero when the
        weights are symmetric across the two sides.

        Raises:
            RuntimeError: If the prior has no `pi_hat`, which is the case until a converged
                `fit`.
        '''

        if self.pi_hat is None:
            raise RuntimeError('The prior must be fit with fit before computing the mean')

        pi_hat = self.pi_hat

        n_c = self.scales.shape[0]
        pos_mean = np.sum(pi_hat[1:n_c+1] * self.scales * np.sqrt(2 / np.pi)).item()
        neg_mean = -np.sum(pi_hat[n_c+1:] * self.scales * np.sqrt(2 / np.pi)).item()
        return pos_mean + neg_mean
