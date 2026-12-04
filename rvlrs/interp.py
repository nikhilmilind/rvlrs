r'''Interpolation of profile log-likelihood approximations.

Provides a single class, `LinearInterp`, that takes profile log-likelihood
approximations evaluated on a shared grid of effect sizes and turns them into functions
that can be evaluated at arbitrary effect sizes. It is constructed from the evaluation
grid and the evaluated log-likelihoods, `fit` prepares the interpolation, and
`log_likelihood` evaluates it on a new grid.

The evaluations are for several markers at once. If the profile log-likelihood of $m$
markers was evaluated at $n$ grid points, then `eval_grid` has length $n$ and `log_lik`
has shape `(m, n)`, and `log_likelihood` returns one row per marker.

`LinearInterp` interpolates linearly between the evaluations, so it passes through every
one of them, and extrapolates with the slopes of the end segments. It is fit outside of
`jax`, but it evaluates under it, and it satisfies the `log_f` contract for inference.

Examples:
    The evaluations almost always come from a fitted `ScoreRVLRS`, whose log-likelihood
    is expensive to evaluate. Prior fitting evaluates the log-likelihood many times, so
    evaluate it once on a grid and interpolate:

    ```py
    sum_stats.fit_contingency_counts()
    assert sum_stats.fit_global_params()

    eb = ScoreEB(sum_stats)
    eb.fit_simple_eb()
    rvlrs = ScoreRVLRS(eb)

    beta_grid = jnp.concatenate((
        jnp.linspace(-50, -6, 45),
        jnp.linspace(-5, 5, 1001),
        jnp.linspace(6, 50, 45)
    ))
    log_lik = rvlrs.log_likelihood_zero(beta_grid)

    interp = LinearInterp(beta_grid, log_lik)
    interp.fit()

    prior = NormalPrior(sum_stats.m, latent_omega=sum_stats.omega_hat)
    prior.fit(interp.log_likelihood, batch_size=50, max_epochs=2_000, lr=1E-3)
    ```

    Note that the grid is dense near zero and sparse in the tails. The tails of the
    log-likelihood are close to linear, so a coarse grid there is enough, and
    `LinearInterp` also extrapolates linearly beyond the last grid point.
'''

import jax
import jax.numpy as jnp


class LinearInterp:

    r'''Simple linear interpolation of the points.

    Interpolates linearly between the evaluation points, so the approximation passes
    through every one of them. Outside the evaluation grid, the approximation is
    extrapolated with the slopes of the first and last segments, which is reasonable
    because the tails of the log-likelihood approach a linear boundary.

    The `log_likelihood` function satisfies the `log_f` contract for inference.

    Attributes:
        eval_grid (jax.numpy.array): The points at which the profile log-likelihood was
            evaluated, of length `n`.
        log_lik (jax.numpy.array): The evaluated points $\hat{\ell}(\beta_i^\star)$, of
            shape `(m, n)`.
        m (int): The number of markers.
        m_left (jax.numpy.array): The slopes of the left tails, of length `m`. This is set
            by `fit`.
        m_right (jax.numpy.array): The slopes of the right tails, of length `m`. This is
            set by `fit`.
    '''

    def __init__(self, eval_grid, log_lik):

        r'''Initializes the linear approximation.

        Args:
            eval_grid (numpy.array): The points at which the profile log-likelihood was
                evaluated, of length `n`.
            log_lik (numpy.array): The evaluated points $\hat{\ell}(\beta_i^\star)$, of
                shape `(m, n)`.
        '''

        self.eval_grid = jnp.asarray(eval_grid)
        self.log_lik = jnp.asarray(log_lik)
        self.m = self.log_lik.shape[0]

    def __repr__(self):

        r'''A summary of the approximation and whether it has been fit.'''

        return (
            f'{type(self).__name__}(m={self.m}, n={self.eval_grid.shape[0]}, '
            f'fitted={getattr(self, "m_left", None) is not None})'
        )

    def fit(self):

        r'''Fit the linear approximation.

        Only the tail slopes have to be estimated, since the interior of the
        approximation is interpolated at evaluation time.

        This sets the `m_left` and `m_right` attributes.
        '''

        self.m_left = (self.log_lik[:, 1] - self.log_lik[:, 0]) / (self.eval_grid[1] - self.eval_grid[0])
        self.m_right = (self.log_lik[:, -1] - self.log_lik[:, -2]) / (self.eval_grid[-1] - self.eval_grid[-2])

    def log_likelihood(self, beta_grid, gene_mask=None):

        r'''The log-likelihood based on the linear approximation.

        This function satisfies the `log_f` contract for inference.

        Args:
            beta_grid (jax.numpy.array): Grid of log odds ratios, of length `q`.
            gene_mask (jax.numpy.array): A boolean array or collection of indices to
                select genes. If `None`, every gene is selected.

        Returns:
            log_lik (jax.Array): The approximated log-likelihood, with one row per
                selected gene and `q` columns.
        '''

        if gene_mask is None:
            gene_mask = jnp.arange(self.m)

        @jax.jit
        def interp_extrap(x, xp, fp, m_left, m_right):
            y_interp = jnp.interp(x, xp, fp)
            y = jnp.where(x < xp[0], fp[0] + m_left * (x - xp[0]), y_interp)
            y = jnp.where(x > xp[-1], fp[-1] + m_right * (x - xp[-1]), y)
            return y

        interp_extrap_batch = jax.vmap(interp_extrap, in_axes=(None, None, 0, 0, 0))

        log_lik = interp_extrap_batch(
            beta_grid, self.eval_grid,
            self.log_lik[gene_mask], self.m_left[gene_mask], self.m_right[gene_mask]
        )

        return log_lik

