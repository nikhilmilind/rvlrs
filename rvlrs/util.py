r'''Numerical utilities for inference within the package.

Provides helpers for various numerical tasks and summarizations that are
routinely performed within the package.
'''

import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
import optimistix as optx
import pandas as pd


def log_binom(x, y):

    r'''Returns the log binomial coefficient.

    The log binomial coefficient is

    \[
        \log {x \choose y} = \log \Gamma (x+1) - \log \Gamma (y+1) - \log \Gamma(x-y+1) \,.
    \]

    Args:
        x (float): The first argument to the binomial coefficent.
        y (float): The second argument to the binomial coefficient.

    Returns:
        log_binom_val (jax.Array): The log binomial coefficient, which is $-\infty$
            where $y < 0$ or $y > x$.
    '''

    log_binom_val = jsp.special.gammaln(x + 1) - jsp.special.gammaln(y + 1) - jsp.special.gammaln(x - y + 1)
    return jnp.where((y < 0) | (y > x), -jnp.inf, log_binom_val)


def log_cumsum(log_x):

    r'''Returns the log of the cumulative sums of an array in log space.

    Suppose we have a vector $\log (\mathbf{x})$, where the logarithm is computed
    element-wise. This function returns $\log (\mathbf{y})$, where

    \[
        y_k = \sum_{i=1}^k x_i \,.
    \]

    Args:
        log_x (jax.Array): The vector $\log (\mathbf{x})$.

    Returns:
        log_y (jax.Array): The vector $\log (\mathbf{y})$ of cumulative sums, with the
            same shape as `log_x`.
    '''

    def scan_operation(carry, log_x_i):

        new_carry = jnp.logaddexp(carry, log_x_i)
        return new_carry, new_carry
    
    _, log_y = jax.lax.scan(scan_operation, init=-jnp.inf, xs=log_x)

    return log_y


@jax.jit
def log_poisson_binomial_pmf(p, n=None):

    r'''Returns the log probability mass function of a Poisson binomial distribution.

    A brute-force implementation of the probability mass function (PMF) given a vector
    of probabilities. Uses a sequence of convolutions to generate the PMF[^biscarri].

    Only the first `n` entries of `p` are used as trials, so a vector padded to a fixed
    length can be passed with the true number of trials. The number of trials may be a
    traced value, which lets genes with different numbers of carriers share one padded
    length under `jax.vmap` or `jax.lax.scan`. The padding can hold any value, since it
    is never read.

    The function supports forward-mode differentiation, such as `jax.jvp` and
    `jax.jacfwd`, but not reverse-mode differentiation such as `jax.grad`.

    [^biscarri]:
        Biscarri W *et al.* A simple and fast method for computing the Poisson binomial
        distribution function.
        *Computational Statistics and Data Analysis*. 122:92-100, 2018.
        <https://doi.org/10.1016/j.csda.2018.01.007>

    Args:
        p (jax.Array): The success probabilities $p_i$ of the trials, a non-empty vector
            with entries in $[0, 1]$. Entries from index `n` onward are ignored.
        n (int): The number of trials, between 1 and `p.size`. If `None`, every entry
            of `p` is a trial.

    Returns:
        log_pmf (jax.Array): The log probability mass function, of shape
            `(p.size + 1,)`, whose entry $k$ is the log probability of $k$ successes.
            Entries above `n` are $-\infty$.
    '''

    size = p.size
    if n is None:
        n = size

    log_p = jnp.log(p)
    log_1_p = jnp.log1p(-p)
    log_pmf = jnp.log(jnp.zeros(size + 3))

    log_pmf = log_pmf.at[1].set(log_1_p[0])
    log_pmf = log_pmf.at[2].set(log_p[0])

    def loop_body(i, log_pmf):
        def conv_body(j, log_pmf_new):
            return log_pmf_new.at[j + 1].set(
                jnp.logaddexp(log_p[i] + log_pmf[j], log_1_p[i] + log_pmf[j + 1])
            )
        return jax.lax.fori_loop(0, i + 2, conv_body, log_pmf)
    log_pmf = jax.lax.fori_loop(1, n, loop_body, log_pmf)

    return log_pmf[1:(size + 2)]


@jax.jit
def log_poisson_binomial_pmf_fft(p, n):

    r'''Returns the log probability mass function of a Poisson binomial distribution, using a fast Fourier transform.

    Evaluates the probability generating function

    \[
        G(z) = \prod_{i=1}^n \left( 1 - p_i + p_i z \right)
    \]

    at the roots of unity $z_m = e^{-2 \pi i m / N}$, with $N$ = `p.size + 1`, and inverts
    the discrete Fourier transform to recover the probability mass function
    (PMF)[^hong]. This takes $O(N^2)$ operations, like `log_poisson_binomial_pmf`, but
    with no sequential loop.

    The PMF is computed on the probability scale rather than in log space, so each entry
    carries an absolute error near machine precision, about $10^{-15}$. Probabilities
    smaller than this, such as those in the far tails or of counts made impossible by
    certain trials, are not accurate. They come out as small finite values rather than
    $-\infty$, and are floored at the log of the smallest positive normal float, about
    $-708$. Use `log_poisson_binomial_pmf` when the tails matter.

    Only the first `n` entries of `p` are used as trials, so a vector padded to a fixed
    length can be passed with the true number of trials. The number of trials may be a
    traced value, as under `jax.vmap` or `jax.lax.scan`. The padding can hold any value,
    including `nan`, since it is never used.

    The function supports both forward-mode and reverse-mode differentiation.

    [^hong]:
        Hong Y. On computing the distribution function for the Poisson binomial
        distribution.
        *Computational Statistics and Data Analysis*. 59:41-51, 2013.
        <https://doi.org/10.1016/j.csda.2012.10.006>

    Args:
        p (jax.Array): The success probabilities $p_i$ of the trials, a non-empty vector
            with entries in $[0, 1]$. Entries from index `n` onward are ignored.
        n (int): The number of trials, between 0 and `p.size`.

    Returns:
        log_pmf (jax.Array): The log probability mass function, of shape
            `(p.size + 1,)`, whose entry $k$ is the log probability of $k$ successes.
            Entries above `n` are $-\infty$.
    '''

    p = jnp.where(jnp.arange(p.size) < n, p, 0.0)
    N = p.size + 1
    
    z = jnp.exp(-2j * jnp.pi * jnp.arange(N // 2 + 1) / N)
    pmf = jnp.fft.irfft(jnp.prod(1.0 - p[None, :] + p[None, :] * z[:, None], axis=1), n=N)
    log_pmf = jnp.log(jnp.maximum(pmf, jnp.finfo(pmf.dtype).tiny))
    return jnp.where(jnp.arange(N) <= n, log_pmf, -jnp.inf)


def log_p_value_lower(log_pmf, A):

    r'''Returns the log probability of a count at most as large as the observed one.

    Args:
        log_pmf (jax.Array): The log probability mass function of the count, with the
            support along the last axis. Entries for impossible counts should be
            $-\infty$.
        A (jax.Array): The observed count. Float counts are truncated to integers.

    Returns:
        log_p (jax.Array): The log lower tail probability $\log \mathbb{P} (X \leq A)$, with the
            last axis of `log_pmf` removed.
    '''

    idx = jnp.arange(log_pmf.shape[-1])
    A = jnp.asarray(A, int)[..., None]
    w = jnp.where(idx <= A, 0.0, -jnp.inf)
    return jsp.special.logsumexp(log_pmf + w, axis=-1)


def log_p_value_upper(log_pmf, A):

    r'''Returns the log probability of a count at least as large as the observed one.

    Args:
        log_pmf (jax.Array): The log probability mass function of the count, with the
            support along the last axis. Entries for impossible counts should be
            $-\infty$.
        A (jax.Array): The observed count. Float counts are truncated to integers.

    Returns:
        log_p (jax.Array): The log upper tail probability $\log \mathbb{P} (X \geq A)$, with the
            last axis of `log_pmf` removed.
    '''

    idx = jnp.arange(log_pmf.shape[-1])
    A = jnp.asarray(A, int)[..., None]
    w = jnp.where(idx >= A, 0.0, -jnp.inf)
    return jsp.special.logsumexp(log_pmf + w, axis=-1)


def log_p_value(log_pmf, A):

    r'''Returns the log two-sided p-value of an observed count, as twice the smaller tail.

    The p-value is

    \[
        p = \min \left\{ 1, 2 \min \left[ \mathbb{P} (X \leq A), \mathbb{P} (X \geq A) \right] \right\} \,,
    \]

    which is the p-value that the confidence intervals of `b_pivot_ci` and `pb_pivot_ci`
    invert. Zero lies outside the $1 - \alpha$ interval of a gene exactly when this
    p-value is below $\alpha$. The test is conservative, so with a small support it
    rejects less often than $\alpha$ under the null. Use `log_mid_p_value` for a test
    whose p-values average one half under the null.

    Args:
        log_pmf (jax.Array): The log probability mass function of the count at the null,
            with the support along the last axis. Entries for impossible counts should be
            $-\infty$.
        A (jax.Array): The observed count. Float counts are truncated to integers.

    Returns:
        log_p (jax.Array): The log p-value, with the last axis of `log_pmf` removed.
    '''

    return jnp.minimum(
        0.0,
        jnp.log(2) + jnp.minimum(
            log_p_value_lower(log_pmf, A),
            log_p_value_upper(log_pmf, A)
        )
    )


def b_pivot_ci(eta_bar, A, R, alpha, R_max, rtol=1E-3, atol=1E-3):

    r'''Returns the exact binomial confidence interval of the log odds ratio of a gene.

    The carriers share the covariate value $\bar{\eta}$, so the number of cases among
    them is binomial with success probability $\sigma(\beta + \bar{\eta})$. Each bound is
    the $\beta$ at which one tail of that distribution equals $\alpha / 2$,

    \[
        \mathbb{P}_{\beta_\mathrm{lb}}(X \geq A) = \frac{\alpha}{2} \,, \qquad
        \mathbb{P}_{\beta_\mathrm{ub}}(X \leq A) = \frac{\alpha}{2} \,.
    \]

    The interval inverts the test of `log_p_value`, so it excludes zero exactly when that
    p-value is below $\alpha$. The lower bound is $-\infty$ when no carrier is a case, and
    the upper bound is $\infty$ when every carrier is a case.

    Each bound is found by bisection, starting within 10 of the empirical log odds ratio
    $\mathrm{logit}((A + 1/2) / (R + 1)) - \bar{\eta}$. The bracket is widened until it
    contains the bound. A bound that the bisection does not converge to is NaN.

    `R` may be a traced value, such as inside `jax.lax.scan`, as long as `R_max` is a
    concrete Python integer.

    Args:
        eta_bar (float): The mean covariate value $\bar{\eta}$ of the carriers.
        A (int): The number of carriers who are cases.
        R (int): The number of carriers.
        alpha (float): One minus the confidence level, so 0.05 gives a 95% interval.
        R_max (int): A concrete upper bound on `R` that fixes the length of the support.
        rtol (float): The relative tolerance of the bisection.
        atol (float): The absolute tolerance of the bisection.

    Returns:
        beta_lb (jax.Array): The lower bound of the interval.
        beta_ub (jax.Array): The upper bound of the interval.
    '''

    A_support = jnp.arange(R_max + 1)
    beta_0 = jsp.special.logit((A + 0.5) / (R + 1)) - eta_bar

    def ci_upper_objective(beta, args):
        eta_bar, A, R, alpha = args
        log_pmf = jsp.stats.binom.logpmf(A_support, R, jsp.special.expit(beta + eta_bar))
        log_p = log_p_value_lower(log_pmf, A) - jnp.log(alpha / 2)
        return jnp.where(jnp.isclose(A, R), beta - beta_0, log_p)

    def ci_lower_objective(beta, args):
        eta_bar, A, R, alpha = args
        log_pmf = jsp.stats.binom.logpmf(A_support, R, jsp.special.expit(beta + eta_bar))
        log_p = log_p_value_upper(log_pmf, A) - jnp.log(alpha / 2)
        return jnp.where(jnp.isclose(A, 0.0), beta - beta_0, log_p)

    solver = optx.Bisection(rtol=rtol, atol=atol, expand_if_necessary=True)

    def solve(objective):
        sol = optx.root_find(
            objective, solver, beta_0, args=(eta_bar, A, R, alpha), throw=False,
            options={'lower': beta_0 - 10, 'upper': beta_0 + 10}
        )
        return jnp.where(sol.result == optx.RESULTS.successful, sol.value, jnp.nan)

    beta_lb = jnp.where(jnp.isclose(A, 0.0), -jnp.inf, solve(ci_lower_objective))
    beta_ub = jnp.where(jnp.isclose(A, R), jnp.inf, solve(ci_upper_objective))

    return beta_lb, beta_ub


def pb_pivot_ci(eta, A, R, alpha, rtol=1E-3, atol=1E-3):

    r'''Returns the confidence interval of the log odds ratio of a gene over draws of its covariate values.

    Given one draw $b$ of the covariate values of the carriers, the number of cases among
    them is Poisson binomial with success probabilities $\sigma(\beta + \eta_i^{(b)})$.
    The PMF is averaged over the $B$ draws, and each bound is the $\beta$ at which one
    tail of that average equals $\alpha / 2$,

    \[
        \frac{1}{B} \sum_{b=1}^B \mathbb{P}^{(b)}_{\beta_\mathrm{lb}}(X \geq A) = \frac{\alpha}{2} \,,
        \qquad
        \frac{1}{B} \sum_{b=1}^B \mathbb{P}^{(b)}_{\beta_\mathrm{ub}}(X \leq A) = \frac{\alpha}{2} \,.
    \]

    With a single draw in which every carrier shares one value, this is the interval of
    `b_pivot_ci`. The lower bound is $-\infty$ when no carrier is a case, and the upper
    bound is $\infty$ when every carrier is a case.

    Each bound is found by bisection, starting within 10 of the empirical log odds ratio
    $\mathrm{logit}((A + 1/2) / (R + 1)) - \hat{\bar{\eta}}$, where $\hat{\bar{\eta}}$ is
    the mean of the draws over the carriers. The bracket is widened until it contains the
    bound. A bound that the bisection does not converge to is NaN.

    Every evaluation of either tail computes one Poisson binomial PMF per draw, so the
    cost grows with the number of draws and with the square of the padded length.

    Args:
        eta (jax.Array): The covariate value draws, of shape `(B, R_max)`. Only the first
            `R` columns are carriers, and the padding past them can hold any value.
        A (int): The number of carriers who are cases.
        R (int): The number of carriers. It may be a traced value.
        alpha (float): One minus the confidence level, so 0.05 gives a 95% interval.
        rtol (float): The relative tolerance of the bisection.
        atol (float): The absolute tolerance of the bisection.

    Returns:
        beta_lb (jax.Array): The lower bound of the interval.
        beta_ub (jax.Array): The upper bound of the interval.
    '''

    eta_bar_hat = jnp.sum(jnp.where(jnp.arange(eta.shape[-1]) < R, eta, 0.0)) / (R * eta.shape[0])
    beta_0 = jsp.special.logit((A + 0.5) / (R + 1)) - eta_bar_hat

    def ci_upper_objective(beta, args):
        eta, A, R, alpha = args
        log_pmf = jax.vmap(log_poisson_binomial_pmf_fft, in_axes=[0, None])(jsp.special.expit(beta + eta), R)
        log_pmf = jsp.special.logsumexp(log_pmf, axis=0) - jnp.log(eta.shape[0])
        log_p = log_p_value_lower(log_pmf, A) - jnp.log(alpha / 2)
        return jnp.where(jnp.isclose(A, R), beta - beta_0, log_p)

    def ci_lower_objective(beta, args):
        eta, A, R, alpha = args
        log_pmf = jax.vmap(log_poisson_binomial_pmf_fft, in_axes=[0, None])(jsp.special.expit(beta + eta), R)
        log_pmf = jsp.special.logsumexp(log_pmf, axis=0) - jnp.log(eta.shape[0])
        log_p = log_p_value_upper(log_pmf, A) - jnp.log(alpha / 2)
        return jnp.where(jnp.isclose(A, 0.0), beta - beta_0, log_p)

    solver = optx.Bisection(rtol=rtol, atol=atol, expand_if_necessary=True)

    def solve(objective):
        sol = optx.root_find(
            objective, solver, beta_0, args=(eta, A, R, alpha), throw=False,
            options={'lower': beta_0 - 10, 'upper': beta_0 + 10}
        )
        return jnp.where(sol.result == optx.RESULTS.successful, sol.value, jnp.nan)

    beta_lb = jnp.where(jnp.isclose(A, 0.0), -jnp.inf, solve(ci_lower_objective))
    beta_ub = jnp.where(jnp.isclose(A, R), jnp.inf, solve(ci_upper_objective))

    return beta_lb, beta_ub


def log_mid_p_value(log_pmf, A, rtol=1E-7):

    r'''Returns the log two-sided mid-p-value of an observed count.

    The counts less likely than the observed one contribute their full probability, and
    the counts as likely as it, including itself, contribute half of theirs. Under the
    null the mid-p-value averages exactly one half, whereas the exact p-value is one for
    the most likely count and so piles up there when the support is small[^midp].
    
    [^midp]:
        Kim D and Agresti A. Improved Exact Inference About Conditional Association 
        in Three-Way Contingency Tables.
        *Journal of the American Statistical Association*. 90(430):632-639, 1995.
        <https://doi.org/10.2307/2291076>

    Args:
        log_pmf (jax.Array): The log probability mass function of the count at the null,
            with the support along the last axis.
        A (jax.Array): The observed count, a scalar.
        rtol (float): The relative tolerance within which two probabilities are
            treated as equal.

    Returns:
        log_mid_p (jax.Array): The log mid-p-value, with the last axis of `log_pmf`
            removed.
    '''

    log_pmf_A = log_pmf[..., A.astype(int)][..., None]

    tie = jnp.abs(log_pmf - log_pmf_A) <= jnp.log1p(rtol)
    less = (log_pmf < log_pmf_A) & ~tie

    log_weight = jnp.where(less, 0.0, jnp.where(tie, jnp.log(0.5), -jnp.inf))

    return jsp.special.logsumexp(log_pmf + log_weight, axis=-1)


@jax.custom_jvp
def _ndtri_log(log_p):

    r'''Returns the standard normal quantile of a log probability.

    Returns the $z$ that solves $\log \Phi (z) = \log p$, which is $\Phi^{-1}(p)$
    evaluated without ever forming $p$ itself.

    The argument must satisfy $\log p \leq \log (\frac{1}{2})$, so that $z \leq 0$. The other
    half of the map follows from $\Phi^{-1}(p) = -\Phi^{-1}(1 - p)$, so a caller only ever has
    to invert the smaller of the two tails.

    An initial guess is refined by Newton's method on $f(z) = \log \Phi (z) - \log p$, which is
    monotone in $z$, so the iteration cannot leave the domain. The derivative is supplied
    analytically by the implicit function theorem rather than by differentiating the
    iteration, so it is exact however many steps are taken.

    Newton's method is performed for 10 iterations. The derivative of the objective is

    \[
        f'(z) = \frac{\phi (z)}{\Phi(z)} \,.
    \]

    The initial value for $z$ is chosen by explicitly trying to estimate it using standard
    implementations not in log space using exponentiation, or using an approximation[^quant]
    for the quantile function,
    
    \[
        \Phi^{-1}(p) \sim -\sqrt{-2\log \left( p \sqrt{-4\pi \log(p)} \right)} \,.
    \]

    [^quant]:
        Fung T and Seneta E. Quantile Function Expansion Using Regularly Varying Functions.
        *Methodology and Computing in Applied Probability*. 20:1091-1103, 2018.
        <https://doi.org/10.1007/s11009-017-9593-0>
    
    Args:
        log_p (jax.Array): The log probabilities, each at most $\log (\frac{1}{2})$.

    Returns:
        z (jax.Array): The quantiles, with the same shape as `log_p`.
    '''

    # Use either the ndtri method or the asymptotic method for the initial value
    # Choose the initial value based on precision

    z_direct = jsp.special.ndtri(jnp.exp(jnp.maximum(log_p, -700.0)))
    z_asymptotic = -jnp.sqrt(-2.0 * log_p - 2.0 * jnp.log(jnp.sqrt(-4.0 * jnp.pi * log_p)))
    z = jnp.where(log_p > -700.0, z_direct, z_asymptotic)

    # Newton's method to refine the initial estimate

    def newton_step(z, _):
        f = jsp.special.log_ndtr(z) - log_p
        log_f_prime = jsp.stats.norm.logpdf(z) - jsp.special.log_ndtr(z)
        return z - f * jnp.exp(-log_f_prime), None

    z_refined, _ = jax.lax.scan(newton_step, z, None, length=10)

    return z_refined


@_ndtri_log.defjvp
def _ndtri_log_jvp(primals, tangents):

    r'''Returns the exact derivative of `_ndtri_log` with respect to the log probabilities.

    `_ndtri_log` is $\Phi^{-1}(q)$ and the log probabilities are $q = \log(p)$.

    Rewriting `_ndtri_log` implicitly as $\Phi (z) = p$ and differentiating with respect to $q$ 
    gives 
    
    \[
        \phi(z) \frac{dz}{dq} = \frac{dp}{dq} \implies \frac{dz}{dq} = \frac{p}{\phi(z)} \,,
    \]
    
    which is evaluated in log space.

    Args:
        primals (tuple): The log probabilities.
        tangents (tuple): The tangents of the log probabilities.

    Returns:
        z (jax.Array): The quantiles.
        dz (jax.Array): The tangents of the quantiles.
    '''

    log_p, = primals
    dlog_p, = tangents

    z = _ndtri_log(log_p)

    return z, dlog_p * jnp.exp(log_p - jsp.stats.norm.logpdf(z))


def latent_beta(log_odds_beta, omega):

    r'''Returns the latent effect sizes for a grid of log-odds ratios.

    We use the probit-transformed risk difference[^pbit][^transform] to convert effect sizes
    on the log odds ratio scale to the latent scale. We separate individuals into
    the experimental group (those that have the rare variant) and the control group
    (those that do not have the rare variant). In the control group, we assume that
    the probability of having the disease is defined by the prevalence, 
    $p_C = \omega$. We also assume that we can interpret the observed log odds ratio,
    $b$, as a one unit increase on the logit scale. Therefore, the probability of 
    having the disease in the experimental group is 
    $p_E = \sigma(\mathrm{logit} (\omega) + b)$.

    To convert to the latent effect size scale, we want to identify a latent effect
    $\beta$ that has the same effect on the probability of having the disease in a 
    probit model. The Z score for the control group is $z_C = \Phi^{-1} (p_C)$, and
    the Z score for the experimental group is $z_E = \Phi^{-1}(p_E)$. The 
    standardized effect size that results in this change in probability on the probit
    scale is $\beta = z_E - z_C$. Therefore, the probit-transformed risk difference
    map from the log odds ratio scale to the latent scale is

    \[
        \beta = \Phi^{-1} [ \sigma( \mathrm{logit} (\omega) + b) ] - \Phi^{-1} (\omega) \,.
    \]

    Note that $T = -\Phi^{-1}(\omega) = \Phi^{-1}(1-\omega)$ is the "threshold" in the
    liability threshold model. Therefore,
    
    \[
        \beta = \Phi^{-1} [ \sigma( \mathrm{logit} (\omega) + b) ] + T \,.
    \]

    This function returns the grid of latent effect sizes and the log inverse Jacobian 
    of the map.

    The map is evaluated entirely in log space. If written directly, the logistic term
    saturates at one for even moderately negative $b$, and inverting $\Phi$ at a
    probability that close to one throws away most of the significant digits. Instead the
    two tails are held as $\log \sigma (u)$ and $\log \sigma (-u)$ for
    $u=\mathrm{logit} (\omega) + b$, and whichever of them is the smaller is inverted 
    by `_ndtri_log`. Both are computed by a `logaddexp`, so neither saturates, and the 
    map is accurate and increasing over the whole real line rather than over a bounded window.

    The Jacobian is assembled from the same two log tails as

    \[
        \log \frac{\partial \beta}{\partial b} = \log \sigma (u) + \log \sigma (-u)
        - \log \phi \left( \beta - T \right) \,,
    \]

    which avoids evaluating $\Phi$ and its complement at an argument that has already lost
    precision.

    [^pbit]:
        Sánchez-Meca, J *et al.* Effect-Size Indices for Dichotomized Outcomes in Meta-Analysis.
        *Psychological Methods*. 8(4):448-467, 2003.
        <https://doi.org/10.1037/1082-989X.8.4.448>
    [^transform]:
        Wu T and Sham PC. On the Transformation of Genetic Effect Size from Logit to Liability Scale.
        *Behavior Genetics*. 51:215-222, 2021.
        <https://doi.org/10.1007/s10519-021-10042-2>

    Args:
        log_odds_beta (jax.Array): The grid of log-odds ratios.
        omega (float): The prevalence of the trait.

    Returns:
        beta_grid_latent (jax.Array): The grid of latent effect sizes $\beta$, with the
            same shape as `log_odds_beta`.
        log_inv_jac (jax.Array): The log inverse Jacobian of the map, with the same
            shape as `log_odds_beta`.
    '''

    log_half = jnp.log(0.5)

    log_omega = jnp.log(omega)
    log_one_minus_omega = jnp.log1p(-omega)

    # _ndtri_log only solves for z < 0, so two branches are needed depending on the prevalence
    T = jnp.where(
        log_omega <= log_half,
        -_ndtri_log(jnp.minimum(log_omega, log_half)),
        _ndtri_log(jnp.minimum(log_one_minus_omega, log_half))
    )

    u = jsp.special.logit(omega) + log_odds_beta

    # The two tails of the logistic term, neither of which saturates
    log_sigma_u = -jnp.logaddexp(0.0, -u)
    log_sigma_neg_u = -jnp.logaddexp(0.0, u)

    # Invert whichever tail is the smaller one, and reflect if it was the upper tail
    z_lower = _ndtri_log(jnp.minimum(log_sigma_u, log_half))
    z_upper = -_ndtri_log(jnp.minimum(log_sigma_neg_u, log_half))
    z = jnp.where(u > 0.0, z_upper, z_lower)

    beta_grid_latent = z + T

    log_inv_jac = log_sigma_u + log_sigma_neg_u - jsp.stats.norm.logpdf(z)

    return beta_grid_latent, log_inv_jac


def log_responsibilities(log_g, log_pi, use_pi_0_hat=False):

    r'''Returns the log posterior responsibilities of every mixture component.

    The responsibility of component $k$ for marker $i$ is the posterior probability that
    the marker was drawn from that component,

    \[
        \tilde{\pi}_{ik} = \frac{ \pi_k \, g_k ( \hat{\beta}_i ) }{ \sum_{\ell = 0}^K
        \pi_\ell \, g_\ell ( \hat{\beta}_i ) } \,,
    \]

    where $g_k$ is the conditional evidence of component $k$. Component $0$ is the null
    component, so $\tilde{\pi}_{i0}$ is the local false discovery rate of the marker.

    By default, the null responsibility is instead the conservative bound[^lfdr] obtained
    by setting $\pi_0 = 1$ in the numerator while leaving the fitted marginal in the
    denominator,

    \[
        \tilde{\pi}_{i0} = \min \left( 1, \frac{ g_0 ( \hat{\beta}_i ) }{ \sum_{\ell = 0}^K
        \pi_\ell \, g_\ell ( \hat{\beta}_i ) } \right) \,,
    \]

    and the remaining mass $1 - \tilde{\pi}_{i0}$ is split across the non-null components
    in proportion to their fitted responsibilities. Since $\hat{\pi}_0 \le 1$, this bound
    is never smaller than the null responsibility under $\hat{\pi}_0$, so the local false
    discovery and sign rates that follow from it are never anti-conservative. The bound
    does not depend on how well $\hat{\pi}_0$ is estimated, which matters when the null
    component is weakly identified.

    [^lfdr]:
        Efron, B. Large-Scale Inference: Empirical Bayes Methods for Estimation, Testing, and Prediction.
        Cambridge University Press, 1st edition, 2013.
        <https://doi.org/10.1017/CBO9780511761362>

    Args:
        log_g (jax.Array): The log conditional evidence of every component, of shape
            `(n, K+1)`, with the null component first. May be shifted by any per-marker
            constant, since the responsibilities are invariant to it.
        log_pi (jax.Array): The log mixture weights of the fitted prior, with the null
            component first. Either of shape `(K+1,)`, which shares one set of weights
            across the batch, or of shape `(n, K+1)`, which gives every element of the
            batch its own weights.
        use_pi_0_hat (bool): Whether to weight the null component by the fitted
            $\hat{\pi}_0$ rather than the conservative $\pi_0 = 1$.

    Returns:
        log_pi_tilde (jax.Array): The log responsibilities, of shape `(n, K+1)`, whose
            rows sum to one.
    '''

    # Weights that are shared across the batch are broadcast over its elements
    log_pi = jnp.atleast_2d(log_pi)

    log_evidence = jsp.special.logsumexp(log_pi + log_g, axis=-1)[:, None]
    log_pi_tilde = log_pi + log_g - log_evidence

    if use_pi_0_hat:
        return log_pi_tilde

    # Set the posterior resopnsibility for the null component assuming a prior mass of one
    # Use an epsilon to leave some mass to distribute to the rest of the components
    eps = jnp.finfo(log_g.dtype).eps
    log_pi_tilde_0 = jnp.minimum(-eps, log_g[:, :1] - log_evidence)

    log_pi_tilde_alt = log_pi_tilde[:, 1:] - jsp.special.logsumexp(log_pi_tilde[:, 1:], axis=-1)[:, None]
    log_pi_tilde_alt += jax.nn.log1mexp(-log_pi_tilde_0)

    return jnp.concatenate((log_pi_tilde_0, log_pi_tilde_alt), axis=-1)


def posterior_summaries(log_ecdf, ci_grid, ci_grid_delta, ci_coverage):

    r'''Returns posterior summaries.
    
    Given the log empirical cumulative density function (eCDF) evaluated over a grid of
    points, computes lower and upper credible intervals, and the local false discovery and
    sign rates[^lfsr].

    [^lfsr]:
        Stephens, M. False discovery rates: a new deal.
        *Biostatistics*. 18(2):275-294, 2017.
        <https://doi.org/10.1093/biostatistics/kxw041>

    Args:
        log_ecdf (jax.Array): The log empirical cumulative density function for a batch.
        ci_grid (jax.Array): The equidistant grid over which the eCDF is computed.
        ci_grid_delta (float): The spacing between adjacent points of `ci_grid`. The
            grid must be equidistant for the interpolation to be valid.
        ci_coverage (float): The coverage of the credible interval, in $(0, 1)$.

    Returns:
        ci_lb (jax.Array): The lower bound of the credible interval, with one entry per
            element of the batch. Exactly zero if it falls inside the atom.
        ci_ub (jax.Array): The upper bound of the credible interval, with one entry per
            element of the batch. Exactly zero if it falls inside the atom.
        lfdr (jax.Array): The local false discovery rate, with one entry per element of
            the batch. Only meaningful if the posterior carries an atom at zero, since a
            continuous posterior places no mass there beyond a single grid cell.
        lfsr (jax.Array): The local false sign rate, with one entry per element of the
            batch.
    '''

    # Get the lower and upper quantiles required for adequate coverage
    ci_q_lb = (1 - ci_coverage) / 2
    ci_q_ub = 1 - ci_q_lb

    # Get the grid points where the eCDF matches the quantiles
    lb_idx = jnp.argmax(log_ecdf >= jnp.log(ci_q_lb), axis=-1)
    ub_idx = jnp.argmax(log_ecdf > jnp.log(ci_q_ub), axis=-1)
    lb_idx_m1 = jnp.maximum(0, lb_idx - 1)
    ub_idx_m1 = jnp.maximum(0, ub_idx - 1)

    # Interpolate between grid points to estimate the credible interval
    ecdf_l0 = jnp.exp(jnp.take_along_axis(log_ecdf, lb_idx_m1[:, None])).flatten()
    ecdf_l1 = jnp.exp(jnp.take_along_axis(log_ecdf, lb_idx[:, None])).flatten()

    ecdf_u0 = jnp.exp(jnp.take_along_axis(log_ecdf, ub_idx_m1[:, None])).flatten()
    ecdf_u1 = jnp.exp(jnp.take_along_axis(log_ecdf, ub_idx[:, None])).flatten()

    ci_lb = ((ci_q_lb - ecdf_l0) / (ecdf_l1 - ecdf_l0)) * ci_grid_delta + ci_grid[lb_idx_m1]
    ci_ub = ((ci_q_ub - ecdf_u0) / (ecdf_u1 - ecdf_u0)) * ci_grid_delta + ci_grid[ub_idx_m1]

    pos_idx = jnp.searchsorted(ci_grid, 0.0, side='left')
    neg_idx = jnp.maximum(0, pos_idx - 1)

    # If the lower/upper bound fall at the zero cell, set the bound to zero instead of interpolating
    ci_lb = jnp.where(lb_idx == pos_idx, 0.0, ci_lb)
    ci_ub = jnp.where(ub_idx == pos_idx, 0.0, ci_ub)

    np_d = jnp.exp(log_ecdf[:, pos_idx])
    nn_d = 1 - jnp.exp(log_ecdf[:, neg_idx])
    lfdr = jnp.maximum(jnp.minimum(np_d + nn_d - 1.0, 1.0), 0.0)
    lfsr = jnp.maximum(jnp.minimum(jnp.minimum(np_d, nn_d), 1.0), 0.0)

    return ci_lb, ci_ub, lfdr, lfsr


def posterior_frame(post_means, ci_lb, ci_ub, lfdr, lfsr):

    r'''Returns the posterior summaries of every marker as a data frame.

    Collects the per-marker summaries into one row per marker, in the order they are
    given, and adds a q-value and an s-value to each row. The q-value of a marker is the
    cumulative mean of the local false discovery rates of the markers with a local false
    discovery rate at least as small, so it estimates the false discovery rate incurred by
    reporting all of them. The s-value does the same for the local false sign rates and
    the false sign rate[^lfsr].

    A prior without a null component has no local false discovery rates to rank markers
    by. Passing `None` for `lfdr` then omits the `beta_lfdr` and `beta_q` columns rather
    than filling them.

    [^lfsr]:
        Stephens, M. False discovery rates: a new deal.
        *Biostatistics*. 18(2):275-294, 2017.
        <https://doi.org/10.1093/biostatistics/kxw041>

    Args:
        post_means (jax.Array): The posterior mean of each marker.
        ci_lb (jax.Array): The lower bound of the credible interval of each marker.
        ci_ub (jax.Array): The upper bound of the credible interval of each marker.
        lfdr (jax.Array): The local false discovery rate of each marker, or `None` for a
            prior whose posterior carries no mass at zero.
        lfsr (jax.Array): The local false sign rate of each marker.

    Returns:
        results (pandas.DataFrame): The summaries of every marker, with the columns
            `beta_pm`, `beta_ci_lb`, `beta_ci_ub`, `beta_lfdr`, `beta_lfsr`, `beta_q`, and
            `beta_s`, of which the two lfdr columns are present only if `lfdr` is given.
    '''

    results = pd.DataFrame()

    results['beta_pm'] = np.asarray(post_means)
    results['beta_ci_lb'] = np.asarray(ci_lb)
    results['beta_ci_ub'] = np.asarray(ci_ub)

    if lfdr is not None:
        results['beta_lfdr'] = np.asarray(lfdr)
    results['beta_lfsr'] = np.asarray(lfsr)

    if lfdr is not None:
        # Sort by lfdr and calculate q-value
        results = results.sort_values('beta_lfdr')
        results['beta_q'] = np.cumsum(results['beta_lfdr']) / (np.arange(len(results)) + 1)

    # Sort by lfsr and calculate s-value
    results = results.sort_values('beta_lfsr')
    results['beta_s'] = np.cumsum(results['beta_lfsr']) / (np.arange(len(results)) + 1)

    return results.sort_index()
