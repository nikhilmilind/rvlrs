r'''Numerical integration of log integrands.

Provides a single class, `SinhTrapezoidInfIntegrator`, which integrates over the real
line.

The integrator works entirely in log space. The integrand is supplied as its logarithm, the
quadrature weights are accumulated in log space, and the returned value is the logarithm
of the integral. This keeps the very small densities that arise in likelihoods
from underflowing. Integrands that are not everywhere positive are handled by
`integrate_signed`, which takes the log absolute integrand together with its signs.

The integrator is constructed with a number of integration points. `grid` exposes the points the
integrand will be evaluated at, and `integrate` returns the log integral. The integrand is evaluated for a whole batch at once, so one
call integrates many integrands that share a grid. The quadrature grid never changes
after construction, so any part of the integrand that is constant across calls can be
evaluated once with `evaluate_on_grid` and passed back through `log_f_evals`.

Everything is written in `jax`, so the integrator is differentiable and can be used
inside a fitting loop.
'''

import jax.numpy as jnp
import jax.scipy as jsp


class SinhTrapezoidInfIntegrator:

    r'''An integrator that operates in log space over the real line using the trapezoid rule.

    The integrator covers the whole line with a single grid and never truncates the domain
    at a point that maps to infinity. The tails are reached by
    stretching an equidistant grid through the hyperbolic sine, so the points thin out
    geometrically as they move away from the origin.

    To evaluate integrals over $\mathbb{R}$, we use the transformation

    \[
        x = \sinh(t) \,,
    \]

    with differential

    \[
        dx = \cosh(t) \, dt \,.
    \]

    The interval $[-T, T]$ maps to $[-\sinh(T), \sinh(T)]$, and the transformed integral is

    \[
        \int_{\mathbb{R}} f(x) \, dx = \int_{-\infty}^{\infty} \cosh(t) f(\sinh(t)) \, dt
        \approx \int_{-T}^{T} \cosh(t) f(\sinh(t)) \, dt \,,
    \]

    which is then approximated by the trapezoid rule on an equidistant grid in $t$.

    The parameter $T$ controls how far the grid reaches, and it does so exponentially,
    since $\sinh(T)$ grows like $\frac{1}{2} e^T$. The default of $T = 3$ reaches roughly
    $\pm 10$, which on the log odds ratio scale covers any effect size worth entertaining.
    Because the grid stops at a finite point rather than at a singularity, raising $T$
    costs only resolution near the origin, so $N$ has to grow with $T$ to keep the same
    accuracy.

    The two parameters trade off against each other, and the trade-off has a simple form.
    The grid spacing near the origin is $\frac{2T}{N-1}$, which is the narrowest feature
    the rule can resolve, and the grid reaches out to $\sinh(T)$, which is the widest
    feature it can contain. An integrand concentrated on a scale much narrower than the
    spacing falls between grid points, and the rule will report an integral that is far
    too large rather than merely inaccurate.

    Attributes:
        N (int): The number of integration points, which is the exact size of `grid`.
        T (float): The half-width of the equidistant grid on the hyperbolic sine scale.
        grid (jax.Array): The grid of evaluation points on the original scale, which is
            equidistant in $t$ and therefore not equidistant in $x$.
        delta_x (float): The spacing between grid points on the hyperbolic sine scale,
            which is $\frac{2T}{N-1}$.
        grid_factor (jax.Array): The log of the Jacobian $\cosh(t)$ at each grid point.

    Examples:
        We can evaluate the integral of the normal density at various scales, which should all evaluate to 0 (the logarithm of
        1).

        ```py
        import jax.numpy as jnp
        import jax.scipy as jsp

        n_s = 10
        scales = jnp.linspace(0.5, 1.5, n_s)

        def log_integrand(grid):
            return jsp.stats.norm.logpdf(
                grid.reshape(1, -1), loc=0,
                scale=scales.reshape(-1, 1)
            )

        real_integrator = SinhTrapezoidInfIntegrator(201, T=4)
        I = real_integrator.integrate(log_integrand)
        ```

        For integrands that change sign, use `integrate_signed`, which takes the log of
        the absolute integrand together with its signs. Here we take the first moment of
        the normal density at various locations, which should recover the locations
        themselves.

        ```py
        import jax.numpy as jnp
        import jax.scipy as jsp

        n_l = 10
        locs = jnp.linspace(-1, 1, n_l)

        def log_integrand(grid):
            grid = grid.reshape(1, -1)
            log_abs = jnp.log(jnp.abs(grid)) + jsp.stats.norm.logpdf(
                grid, loc=locs.reshape(-1, 1), scale=1
            )
            return log_abs, jnp.sign(grid) * jnp.ones((n_l, 1))

        real_integrator = SinhTrapezoidInfIntegrator(201, T=4)
        log_abs_I, sign_I = real_integrator.integrate_signed(log_integrand)
        ```

        The first output is the logarithm of the absolute value of the integral, and the
        second is its sign, so `sign_I * jnp.exp(log_abs_I)` recovers `locs`.
    '''

    def __init__(self, N, T=3):

        r'''Creates a new integrator.

        Creates a new integrator implementing the trapezoid rule with the number of
        integration points $N$. The integration is performed over the real line.

        The $N$ points are placed equidistantly on $[-T, T]$ and then pushed through the
        hyperbolic sine, so the realized grid holds exactly $N$ points reaching out to
        $\pm \sinh(T)$. Raise `T` to push the grid further into the tails, and raise `N`
        alongside it to hold the resolution near the origin, which is $\frac{2T}{N-1}$.

        Args:
            N (int): The number of integration points.
            T (float): Positive value representing the actual interval used for integration on the hyperbolic sine scale.

        Raises:
            ValueError: If `T` is not positive.
        '''

        self.N = N
        self.T = T

        if T <= 0.0:
            raise ValueError('T must be positive.')

        # Create a grid of equidistant points, transformed to the hyperbolic sine scale
        self.grid = jnp.sinh(jnp.linspace(-self.T, self.T, self.N))
        self.delta_x = (2 * self.T) / (self.N - 1)

        # Create grid weights
        self.grid_factor = jnp.log(jnp.cosh(jnp.linspace(-self.T, self.T, self.N)))

    def __repr__(self):

        r'''A summary of the integration grid on the real line.'''

        return (
            f'{type(self).__name__}(N={self.N}, T={self.T:.4g}, '
            f'int_domain=({self.grid[0]:.4g}, {self.grid[-1]:.4g}))'
        )

    def evaluate_on_grid(self, log_f):

        r'''Evaluates the integrand at the grid points.

        The output can be used to speed up integration if some parts of the integrand
        are reused over multiple integrations.

        Args:
            log_f (lambda): The log integrand function.

        Returns:
            log_f_evals (jax.Array): The log integrand at the grid points, with one row
                per batch, which can be passed to `integrate`.
        '''

        return log_f(self.grid)

    def integrate(self, log_f=None, log_f_evals=None):

        r'''Integrates a function with respect to the evaluation grid.

        This function expects, as input, the log integrand function. The log integrand
        should take a one-dimensional grid of evaluation points as input.

        The output is expected to be $B\times N$, where $B$ is the number of batches
        and $N$ is the number of evaluation points.

        The integrator will return $B$ numerical approximations, which are the logarithms
        of the integrals.

        If you have pre-computed the log integrand, you can specify it using the
        `log_f_evals` argument. If specified, `log_f` is ignored.

        Args:
            log_f (lambda): The log integrand function.
            log_f_evals (jax.numpy.array): The evaluations of the log integrand function,
                with one row per batch.

        Returns:
            log_integral (jax.Array): The log of the integral, of length `B`.

        Raises:
            RuntimeError: If neither `log_f` nor `log_f_evals` is provided.
        '''

        if log_f is None and log_f_evals is None:
            raise RuntimeError('Either log_f or log_f_evals must be provided')
        elif log_f is not None:
            log_f_evals = log_f(self.grid)

        log_f_evals = log_f_evals.at[:, [0, -1]].add(-jnp.log(2))

        log_f_evals += self.grid_factor.reshape(1, -1)
        log_f_evals += jnp.log(self.delta_x)
        return jsp.special.logsumexp(log_f_evals, axis=-1)

    def integrate_signed(self, log_f=None, log_f_evals=None):

        r'''Integrates a possibly non-positive function with respect to the evaluation grid.

        This function expects, as input, the log integrand function. The log integrand
        should take a one-dimensional grid of evaluation points as input.

        The output is expected to be a tuple. The first element should be a $B\times N$
        array of log absolute integrand values, where $B$ is the number of batches and
        $N$ is the number of evaluation points. The second element should be an array of
        the same size containing `1` for positive values, `-1` for negative values, and
        `0` otherwise.

        The integrator will return $B$ numerical approximations. Because the integral
        itself may be negative, the result is the log of its absolute value together with
        its sign.

        If you have pre-computed the log integrand, you can specify it using the
        `log_f_evals` argument. If specified, `log_f` is ignored.

        Args:
            log_f (lambda): The log integrand function.
            log_f_evals (tuple): The evaluations of the log integrand function, as a tuple
                of the log absolute values and the signs.

        Returns:
            log_integral (jax.Array): The log absolute value of the integral, of length
                `B`.
            sign (jax.Array): The sign of the integral, of length `B`.

        Raises:
            RuntimeError: If neither `log_f` nor `log_f_evals` is provided.
        '''

        if log_f is None and log_f_evals is None:
            raise RuntimeError('Either log_f or log_f_evals must be provided')
        elif log_f is not None:
            log_f_evals = log_f(self.grid)

        evals, signs = log_f_evals

        evals = evals.at[:, [0, -1]].add(-jnp.log(2))

        evals += self.grid_factor.reshape(1, -1)
        evals += jnp.log(self.delta_x)
        return jsp.special.logsumexp(evals, axis=-1, b=signs, return_sign=True)
