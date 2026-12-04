r'''Cross-validated empirical Bayes inference with a covariate-dependent gamma prior.

Provides the `LinearGeneBayesPrior` class, which fits a spike-and-slab prior whose slab
mean depends on marker-level covariates through a log link, and then performs posterior
inference for each marker. The slab is a two-sided gamma density parameterized by its mean
and a shared dispersion, so the covariates shift where each marker is shrunk toward while
the shape of the slab is common across markers. This is a linear analogue of the GeneBayes
approach[^genebayes], in which the covariate model is a gradient-boosted ensemble rather
than a linear predictor.

Because the prior is flexible enough to overfit, the parameters are fit by $k$-fold cross
validation with early stopping rather than to convergence. Each fold is fit on its training
folds and stopped when the negative log evidence on its validation folds stops improving.
Every fold therefore has its own parameter estimates, and posterior inference for a marker
uses the fold whose model never saw that marker during training, so the prior applied to a
marker is always out of sample.

The prior can be placed on either the log-odds scale or the latent liability scale. On the
latent scale, the slab is evaluated at the transformed effect sizes and corrected by the log
inverse Jacobian of the transform, so the integration still happens over the log-odds grid
on which the likelihood is defined. The transform maps zero to zero and is monotone, so the
side of the slab a grid point falls on is the same on either scale.

[^genebayes]:
    Zent T, Spence JP, *et al.* Bayesian estimation of gene constraint from an evolutionary 
    model with gene features. *Nature Genetics*. 56:1632–1643, 2024.
    <https://doi.org/10.1038/s41588-024-01820-9>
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


class LinearGeneBayesPrior:

    r'''A covariate-dependent gamma prior on the effect sizes, fit by cross validation.

    The gamma density is supported only on the non-negative reals, so the slab is built
    from the one-sided densities

    \[
        \begin{align*}
            \mathrm{Gamma}_\oplus \left( x \,; \alpha, \theta \right) &= \frac{x^{\alpha - 1} \exp \left( -x / \theta \right)}{\Gamma (\alpha) \, \theta^\alpha} \mathbb{I} [x > 0] \\
            \mathrm{Gamma}_\ominus \left( x \,; \alpha, \theta \right) &= \frac{(-x)^{\alpha - 1} \exp \left( x / \theta \right)}{\Gamma (\alpha) \, \theta^\alpha} \mathbb{I} [x < 0] \,.
        \end{align*}
    \]

    Fits the prior distribution for

    \[
        \begin{align*}
            \hat{\beta}_i \mid \beta_i &\sim \mathcal{P}_{\hat{\beta} \mid \beta} \\
            \beta_i &\sim \pi_0 \, \delta(\cdot) + (1 - \pi_0) \left[ \pi_+ \, \mathrm{Gamma}_\oplus ( \alpha, \theta_i)
            + (1 - \pi_+) \, \mathrm{Gamma}_\ominus ( \alpha, \theta_i) \right] \,,
        \end{align*}
    \]

    where $f_{\hat{\beta} \mid \beta} (\cdot)$ is the PDF of the observations, the Dirac
    measure $\delta(\cdot)$ represents a point mass at zero,
    and $\pi_+$ is the weight on the positive support $\oplus$.

    In contrast to `SpikeAndSlabGammaPrior`, whose slab is the same for every marker, the
    slab here is reparameterized in terms of its mean and a dispersion, and the mean is a
    log-linear function of the $p$ covariates $\mathbf{x}_i$ for marker $i$,

    \[
        \alpha = \frac{1}{\phi} \,, \quad \theta_i = \phi \, \exp \left( \mathbf{x}_i^\top \bm{\upkappa} \right) \,,
    \]

    so that the slab has mean $\alpha \theta_i = \exp ( \mathbf{x}_i^\top \bm{\upkappa} )$ and
    variance $\alpha \theta_i^2 = \phi \exp ( 2 \, \mathbf{x}_i^\top \bm{\upkappa} )$ on each
    side. The dispersion $\phi$, the sign weight $\pi_+$, and the spike weight $\pi_0$ are
    shared across markers, so the covariates move only the location of the slab.

    An alternative but equivalent hierarchical model is

    \[
        \begin{align*}
            \hat{\beta}_i \mid \beta_i &\sim \mathcal{P}_{\hat{\beta} \mid \beta} \\
            \beta_i \mid Z = 0 &\sim \delta(\cdot) \\
            \beta_i \mid Z = 1, D = d &\sim \mathrm{Gamma}_d (\alpha, \theta_i) \\
            D &\sim \mathrm{Bernoulli} (\pi_+) \\
            Z &\sim \mathrm{Bernoulli} (1 - \pi_0) \,,
        \end{align*}
    \]

    where the support is $D \in \lbrace \oplus, \ominus \rbrace$.

    The log-likelihood is

    \[
        \ell (\beta \mid \hat{\beta}) = \log f_{\hat{\beta} \mid \beta} (\hat{\beta} \mid \beta) \,,
    \]

    which must be provided for numerical integration. The parameters
    $\bm{\upkappa}, \phi, \pi_+, \pi_0$ maximize the log evidence, but because the covariate
    model can overfit, they are not fit to convergence. Instead, the markers are split into
    $k$ folds and one set of parameters is fit per fold, stopping when the negative log
    evidence on that fold's validation markers stops improving. Posterior inference for a
    marker then uses the fold whose model never trained on it, so the prior is always out of
    sample. Call `fit` before `posterior_inference`, and pass the same design matrix to both.

    Attributes:
        m (int): The number of markers.
        folds (int): The number of folds for k-fold cross-validation.
        n_val_sets (int): The number of validation folds used for early stopping.
        omega (float): The prevalence of the trait, or `None` if the prior is placed on
            the log-odds scale.
        sample_folds (jax.Array): The fold assignment of each marker, of length `m`.
        train_folds (jax.Array): The folds used for training in each fit, of shape
            `(folds, folds - n_val_sets - 1)`.
        val_folds (jax.Array): The folds used for early stopping in each fit, of shape
            `(folds, n_val_sets)`.
        test_folds (jax.Array): The held-out fold of each fit, of shape `(folds, 1)`. This
            is what makes a fit applicable to the markers it never saw.
        integrator (SinhTrapezoidInfIntegrator): The integrator for estimating the log evidence.
        params_hats (jax.Array): The fitted parameters of every fold, of shape
            `(folds, p + 3)`, on the scale the optimizer works with, which is `None` until a
            converged `fit`. The first $p$ columns are $\hat{\bm{\upkappa}}$, indexed by the
            columns of the design matrix passed to `fit`, and the last three are
            $\log \hat{\phi}$, $\mathrm{logit} \, \hat{\pi}_+$, and
            $\mathrm{logit} \, \hat{\pi}_0$. The rows follow the order of the `train_folds`
            and `test_folds` of this prior, so they cannot be used independently of it.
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

    def __init__(self, m, folds, n_val_sets, latent_omega=None, seed=42, int_points=1000, **kwargs):

        r'''Initialize a linear GeneBayes prior for fitting.

        The prior can be fit to either the log odds ratio scale (default) or the latent
        scale. To fit to the latent scale, the prevalence of the trait must be provided
        using the `latent_omega` argument.

        Markers are assigned to folds here, once, so that repeated fits use the same split.
        Each of the `folds` fits gets its own training folds, validation folds, and a single
        held-out fold, taken from successive rotations of the fold indices. This requires
        `n_val_sets` to be at most `folds - 2`, so that every fit has at least one training
        fold left over.

        Args:
            m (int): The number of markers.
            folds (int): The number of folds for k-fold cross-validation.
            n_val_sets (int): The number of validation sets to use for early stopping.
            latent_omega (float): Prevalence to fit the distribution to the latent scale rather than the log odds scale.
            seed (int): The seed for k-fold cross-validation.
            int_points (int): The number of integration points, which is the exact size
                of the grid. Together with the half-width `T` of the integrator, this sets
                the narrowest prior the quadrature can resolve, which is the grid spacing
                near the origin. See the vignette on diagnosing a prior fit.
            kwargs (dict): Keyword arguments for the integrator.
        '''


        self.m = m
        self.folds = folds
        self.n_val_sets = n_val_sets

        self.omega = latent_omega

        # Assign data to folds
        key = jax.random.PRNGKey(seed)
        key, sample_key = jax.random.split(key)
        self.sample_folds = jnp.tile(jnp.arange(self.folds), self.m // self.folds + 1)
        self.sample_folds = jax.random.permutation(sample_key, self.sample_folds[:self.m])

        # Assign different folds to different iterations
        # This uses the circulant matrix of all folds
        all_folds = jax.vmap(
            lambda shift: jnp.roll(jnp.arange(self.folds), shift=-shift)
        )(jnp.arange(self.folds))
        n_train_sets = self.folds - self.n_val_sets - 1
        self.train_folds = all_folds[:, :n_train_sets]
        self.val_folds = all_folds[:, n_train_sets:(n_train_sets + self.n_val_sets)]
        self.test_folds = all_folds[:, -1:]

        self.integrator = SinhTrapezoidInfIntegrator(int_points, **kwargs)

        self.params_hats = None

        self.post_means = None
        self.ci_lb = None
        self.ci_ub = None
        self.lfdr = None
        self.lfsr = None

    def __repr__(self):

        r'''A summary of the prior, its cross-validation folds, its fitted state, and its posterior state.'''

        return (
            f'{type(self).__name__}(m={self.m}, latent_omega={self.omega}, '
            f'folds={self.folds}, n_val_sets={self.n_val_sets}, '
            f'fitted={self.params_hats is not None}, '
            f'inferred={self.post_means is not None})'
        )

    def fit(
        self, log_f, X, batch_size=100, max_epochs=1000, transition_steps=1000, decay_rate=0.9, lr=1E-2,
        init_kappa=None, init_phi=0.5, init_pi_pos=0.5, init_pi_0=0.5, patience=10,
        seed=42, diagnostics=False, verbose=True
    ):

        r'''Fits the prior to the log-likelihood curves for individual markers.

        The design matrix must be $m \times p$, with one row per marker in the same order
        as the likelihoods, and one column per covariate. It should include an intercept
        column if the log slab mean is not to be forced through the origin.

        One set of parameters is fit per fold. Within each fold, the negative log evidence
        on the training markers is minimized by stochastic gradient descent, using
        `optax.adamw` with an exponentially decaying learning rate. The dispersion is
        optimized on the log scale and the two weights on the logit scale, so all stay in
        range. After every epoch the negative log evidence is evaluated on that fold's
        validation markers, and the fit stops once `patience` consecutive epochs fail to
        improve it. The parameters kept for a fold are always those of its best validation
        epoch, whether it stopped early or ran out of epochs. Nothing is stored unless every
        fold stopped early. When they all do, the per-fold estimates are stored on the
        `params_hats` attribute, which the `kappa_hats`, `phi_hats`, `pi_pos_hats`, and
        `pi_0_hats` properties read.

        Setting `diagnostics` adds a second return value describing what the optimizer did
        at every iteration, which is one minibatch rather than one epoch. It is returned
        whether or not every fold stopped early. The folds stop at different epochs, so it
        is one record per fold rather than a single stacked one, and each fold's parameter
        history is on the scale the optimizer works with, whose first $p$ columns are
        $\bm{\upkappa}$ and whose last three are $\log \phi$, $\mathrm{logit} \, \pi_+$,
        and $\mathrm{logit} \, \pi_0$. Validation happens once per epoch, so each epoch's
        validation loss is repeated across that epoch's iterations.

        Unlike the other priors, no standard errors are computed. The estimates are the
        product of early stopping rather than of an unconstrained optimum, so the observed
        information at the stopping point would not have its usual interpretation.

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
            init_phi (float): The initial value for $\phi$.
            init_pi_pos (float): The initial value for $\pi_+ \in (0, 1)$.
            init_pi_0 (float): The initial value for $\pi_0 \in (0, 1)$.
            patience (int): The number of epochs without validation improvement that
                triggers early stopping.
            seed (int): The seed for stochastic gradient descent.
            diagnostics (bool): Also return the per-iteration diagnostics of each fold.
            verbose (bool): Create progress bar.

        Returns:
            converged (bool): Whether every fold stopped early, rather than running out of
                epochs.
            sgd_diagnostics (list): What the descent did at each iteration of each fold, as
                a `SGDDiagnostics` per fold, which is only returned if `diagnostics` is set.
        '''

        # Number of coefficients to fit
        p = X.shape[1]

        # Negative log evidence of batch
        def nle_batch(params, batch_indices, batch_mask):

            # Log evidence of the slab component
            def log_evidence_slab(beta_grid):

                kappa, phi = params[:p], jnp.exp(params[-3])
                log_pi_pos = params[-2] - jax.nn.softplus(params[-2])
                log_pi_neg = -jax.nn.softplus(params[-2])
                log_pi_1 = -jax.nn.softplus(params[-1])

                alpha = 1 / phi
                theta = phi * jnp.exp((X @ kappa)[batch_indices])

                if self.omega is None:

                    log_prior_slab = jnp.where(
                        beta_grid >= 0.0,
                        log_pi_pos + jsp.stats.gamma.logpdf(beta_grid[None, :], alpha, scale=theta[:, None]),
                        log_pi_neg + jsp.stats.gamma.logpdf(-beta_grid[None, :], alpha, scale=theta[:, None])
                    )

                else:

                    beta_grid_latent, log_inv_jac = latent_beta(beta_grid, self.omega)
                    log_prior_slab = jnp.where(
                        beta_grid_latent >= 0.0,
                        log_pi_pos + jsp.stats.gamma.logpdf(beta_grid_latent[None, :], alpha, scale=theta[:, None]),
                        log_pi_neg + jsp.stats.gamma.logpdf(-beta_grid_latent[None, :], alpha, scale=theta[:, None])
                    )
                    log_prior_slab += log_inv_jac

                log_likelihood = log_f(beta_grid, gene_mask=batch_indices)
                return log_pi_1 + log_likelihood + log_prior_slab

            log_pi_0 = params[-1] - jax.nn.softplus(params[-1])
            log_likelihood_0 = log_f(jnp.array([0.0]), gene_mask=batch_indices)
            comp_0 = (log_pi_0 + log_likelihood_0).squeeze(axis=-1)

            comp_1 = self.integrator.integrate(log_evidence_slab)

            nle = -jsp.special.logsumexp(jnp.vstack([comp_0, comp_1]), axis=0)

            return (nle * batch_mask).sum()
        
        nle_batch_value_and_grad = jax.value_and_grad(nle_batch, argnums=0)

        # Training step for one batch
        def train_step(carry, batch_data):

            batch_indices, batch_mask = batch_data
            params, opt_state, step = carry
            loss, gradient = nle_batch_value_and_grad(params, batch_indices, batch_mask)

            updates, opt_state = optimizer.update(gradient, opt_state, params)
            params_new = optax.apply_updates(params, updates)

            step_diagnostics = SGDDiagnostics(
                loss=loss,
                val_loss=jnp.nan,
                grad_norm=jnp.linalg.norm(gradient),
                params=params,
                param_norm=jnp.linalg.norm(params),
                step_norm=jnp.linalg.norm(updates),
                learning_rate=lr_schedule(step)
            )

            return (params_new, opt_state, step + 1), step_diagnostics
        
        # Training for one epoch
        @jax.jit
        def train_epoch(params, opt_state, step, permuted_indices, batch_masks):

            batches = permuted_indices.reshape(batch_masks.shape)
            carry = (params, opt_state, step)
            carry, epoch_diagnostics = jax.lax.scan(train_step, carry, (batches, batch_masks))
            params, opt_state, step = carry

            return params, opt_state, step, epoch_diagnostics
        
        # Validation step for one batch
        def val_step(carry, batch_data):

            batch_indices, batch_mask = batch_data
            params = carry
            loss, _ = nle_batch_value_and_grad(params, batch_indices, batch_mask)

            return params, loss
        
        # Validation for one epoch
        @jax.jit
        def val_epoch(params, indices, batch_masks):

            batches = indices.reshape(batch_masks.shape)
            _, losses = jax.lax.scan(val_step, params, (batches, batch_masks))

            return jnp.sum(losses)

        
        key = jax.random.PRNGKey(seed)
        converged = True

        n_params = p + 3
        sgd_diagnostics = []

        params_hats = jnp.empty((self.folds, p + 3))
        
        for k in range(self.folds):

            if verbose:
                print(f'Fitting Fold {k+1}')

            train_idx = jnp.arange(self.m)[jnp.isin(self.sample_folds, self.train_folds[k])]
            val_idx = jnp.arange(self.m)[jnp.isin(self.sample_folds, self.val_folds[k])]

            train_samples, = train_idx.shape
            train_steps_per_epoch = (train_samples + batch_size - 1) // batch_size
            train_num_samples = train_steps_per_epoch * batch_size
            train_samples_to_add = train_num_samples - train_samples
            train_batch_masks = (jnp.arange(train_num_samples) < train_samples).astype(int).reshape(train_steps_per_epoch, batch_size)

            val_samples, = val_idx.shape
            val_steps_per_epoch = (val_samples + batch_size - 1) // batch_size
            val_num_samples = val_steps_per_epoch * batch_size
            val_samples_to_add = val_num_samples - val_samples
            val_batch_masks = (jnp.arange(val_num_samples) < val_samples).astype(int).reshape(val_steps_per_epoch, batch_size)

            patience_counter = 0
            best_val_loss = jnp.inf
            early_stopped = False

            step = jnp.zeros((), dtype=int)

            diagnostics_history = [SGDDiagnostics(
                val_loss=jnp.empty(0), params=jnp.empty((0, n_params))
            )]

            # Optimization
            lr_schedule = optax.schedules.exponential_decay(
                init_value=lr, transition_steps=transition_steps, decay_rate=decay_rate
            )

            optimizer = optax.adamw(lr_schedule)

            if init_kappa is None:
                params = jnp.hstack((jnp.zeros(p), jnp.log(init_phi), jsp.special.logit(init_pi_pos), jsp.special.logit(init_pi_0)))
            else:
                params = jnp.hstack((init_kappa, jnp.log(init_phi), jsp.special.logit(init_pi_pos), jsp.special.logit(init_pi_0)))
            opt_state = optimizer.init(params)
            best_params = params

            for epoch in (pbar := tqdm(range(max_epochs), disable=(not verbose))):

                key, sample_key = jax.random.split(key)
                permuted_indices = jax.random.permutation(sample_key, train_idx)
                permuted_indices = jnp.pad(permuted_indices, (0, train_samples_to_add), mode='wrap')

                params, opt_state, step, epoch_diagnostics = train_epoch(
                    params, opt_state, step, permuted_indices, train_batch_masks
                )

                loss = jnp.sum(epoch_diagnostics.loss)
                loss.block_until_ready()

                indices = jnp.pad(val_idx, (0, val_samples_to_add), mode='wrap')
                val_loss = val_epoch(params, indices, val_batch_masks)

                val_loss.block_until_ready()

                pbar.set_description(f'Epoch {epoch + 1} of {max_epochs} | Training Negative Log Evidence: {loss:.4f} | Validation Negative Log Evidence: {val_loss:.4f}')

                if diagnostics:
                    # One validation loss covers every iteration of the epoch that earned it
                    diagnostics_history.append(replace(
                        epoch_diagnostics, val_loss=jnp.full(train_steps_per_epoch, val_loss)
                    ))

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    best_params = params
                else:
                    patience_counter += 1

                if patience_counter >= patience:
                    if verbose:
                        print(f'Early stopping triggered after {epoch + 1} epochs.')
                    early_stopped = True
                    pbar.close()
                    break

            params = best_params
            converged &= early_stopped

            sgd_diagnostics.append(jax.tree.map(
                lambda *epochs: jnp.concatenate(epochs), *diagnostics_history
            ))

            params_hats = params_hats.at[k].set(params)

        if not converged:
            return (False, sgd_diagnostics) if diagnostics else False

        self.params_hats = params_hats

        return (True, sgd_diagnostics) if diagnostics else True

    @property
    def kappa_hats(self) -> jax.Array:

        r'''The fitted coefficients $\hat{\bm{\upkappa}}$ of each fold, of shape `(folds, p)`, or `None` until a converged `fit`.'''

        if self.params_hats is None:
            return None

        return self.params_hats[:, :-3]

    @property
    def phi_hats(self) -> jax.Array:

        r'''The fitted dispersion $\hat{\phi}$ of each fold, of length `folds`, or `None` until a converged `fit`.'''

        if self.params_hats is None:
            return None

        return jnp.exp(self.params_hats[:, -3])

    @property
    def pi_pos_hats(self) -> jax.Array:

        r'''The fitted weight $\hat{\pi}_+$ on the positive support of each fold, of length `folds`, or `None` until a converged `fit`.'''

        if self.params_hats is None:
            return None

        return jsp.special.expit(self.params_hats[:, -2])

    @property
    def pi_0_hats(self) -> jax.Array:

        r'''The fitted spike weight $\hat{\pi}_0$ of each fold, of length `folds`, or `None` until a converged `fit`.'''

        if self.params_hats is None:
            return None

        return jsp.special.expit(self.params_hats[:, -1])
    
    def posterior_inference(self, log_f, X, batch_size=100, ci_coverage=0.95, ci_low=-5, ci_high=5, ci_points=1001):

        r'''Posterior inference after fitting the model.

        After fitting the prior, we estimate the posterior by direct integration.
        Specifically, we first evaluate the conditional evidence

        \[
            \begin{align*}
                f_{\hat{\beta} \mid Z} ( \hat{\beta}_i \mid Z = 0 ) &= f_{\hat{\beta} \mid \beta} ( \hat{\beta}_i \mid 0 ) \\
                f_{\hat{\beta} \mid Z} ( \hat{\beta}_i \mid Z = 1 ) &= \int_{\mathbb{R}} f_{\hat{\beta} \mid \beta} ( \hat{\beta}_i \mid \beta_i )
                \mathrm{Gamma}_{D} ( \beta_i \,; \hat{\alpha}, \hat{\theta}_i ) \, d\beta_i
            \end{align*}
        \]

        for each marker, where $\hat{\theta}_i$ is built from the fitted linear predictor for
        that marker, and the parameters are taken from the fold that did not train on it.
        Next, we estimate the posterior *responsibilities* for each marker,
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
                \frac{\tilde{\pi}_{i1} \, f_{\hat{\beta} \mid \beta} ( \hat{\beta}_i \mid \beta_i ) \, \mathrm{Gamma}_{D} ( \beta_i \,; \hat{\alpha}, \hat{\theta}_i )}{ f_{\hat{\beta} \mid Z} ( \hat{\beta}_i \mid Z = 1 ) } \,.
            \end{align*}
        \]

        Using the posterior density, we estimate the posterior mean as

        \[
            \begin{align*}
                \mathbb{E} [ \beta_i \mid \hat{\beta}_i ] &= \int_{\mathbb{R}} \beta_i \,
                f_{\beta \mid \hat{\beta}} ( \beta_i \mid \hat{\beta}_i ) \, d\beta_i \\
                &= \frac{\tilde{\pi}_{i1}}{f_{\hat{\beta} \mid Z} ( \hat{\beta}_i \mid Z = 1 )} \int_{\mathbb{R}} \beta_i \,
                f_{\hat{\beta} \mid \beta} ( \hat{\beta}_i \mid \beta_i ) \, \mathrm{Gamma}_{D} ( \beta_i \,; \hat{\alpha}, \hat{\theta}_i ) \, d\beta_i \,.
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
            RuntimeError: If the prior has no `params_hats`, which is the case until a
                converged `fit`.
        '''

        if self.params_hats is None:
            raise RuntimeError('The prior must be fit with fit before posterior inference')

        kappa_hats, phi_hats = self.kappa_hats, self.phi_hats
        pi_pos_hats, pi_0_hats = self.pi_pos_hats, self.pi_0_hats

        # Create a mask for the batches
        steps_per_epoch = (self.m + batch_size - 1) // batch_size
        num_samples = steps_per_epoch * batch_size
        samples_to_add = num_samples - self.m
        indices = jnp.pad(jnp.arange(self.m), (0, samples_to_add), mode='wrap').reshape(steps_per_epoch, batch_size)

        # Create grid to estimate confidence intervals
        ci_grid = jnp.linspace(ci_low, ci_high, ci_points)
        pos_idx = jnp.searchsorted(ci_grid, 0.0, side='left')

        # Create a lookup table to map from sample indices to the fold that did not use that sample for training
        model_indices = jnp.arange(self.folds)
        model_lookup = jnp.zeros(self.folds, dtype=jnp.int64).at[self.test_folds.flatten()].set(model_indices)

        @jax.jit
        def process_batch(batch_indices):

            fold_ids = model_lookup[self.sample_folds[batch_indices]]

            def log_prior(beta_grid):

                alpha_hat = 1 / phi_hats[fold_ids]
                theta_hat = phi_hats[fold_ids] * jnp.exp((X[batch_indices, :] * kappa_hats[fold_ids, :]).sum(axis=-1))

                if self.omega is None:

                    lpr = jnp.where(
                        beta_grid >= 0.0,
                        jnp.log(pi_pos_hats[fold_ids, None]) + jsp.stats.gamma.logpdf(beta_grid[None, :], alpha_hat[:, None], scale=theta_hat[:, None]),
                        jnp.log(1 - pi_pos_hats[fold_ids, None]) + jsp.stats.gamma.logpdf(-beta_grid[None, :], alpha_hat[:, None], scale=theta_hat[:, None])
                    )

                else:

                    beta_grid_latent, log_inv_jac = latent_beta(beta_grid, self.omega)
                    lpr = jnp.where(
                        beta_grid_latent >= 0.0,
                        jnp.log(pi_pos_hats[fold_ids, None]) + jsp.stats.gamma.logpdf(beta_grid_latent[None, :], alpha_hat[:, None], scale=theta_hat[:, None]),
                        jnp.log(1 - pi_pos_hats[fold_ids, None]) + jsp.stats.gamma.logpdf(-beta_grid_latent[None, :], alpha_hat[:, None], scale=theta_hat[:, None])
                    )
                    lpr += log_inv_jac

                # Take mean between neighbors for undefined values that occur at zero
                return jnp.where(jnp.isinf(lpr), 0.5 * (jnp.roll(lpr, 1) + jnp.roll(lpr, -1)), lpr)
        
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
            pi_hat = jnp.log(jnp.vstack([
                pi_0_hats[fold_ids],
                1 - pi_0_hats[fold_ids]
            ])).T

            # Posterior responsibilities
            log_g_weighted = pi_hat + log_g
            log_pi_tilde = log_g_weighted - jsp.special.logsumexp(log_g_weighted, axis=-1)[:, None]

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
