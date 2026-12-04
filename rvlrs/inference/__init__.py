r'''Empirical Bayes inference of the effect size prior.

This module fits that distribution of effects across genes and then uses it to 
sharpen the estimate for each gene individually. The input is a per-gene log-likelihood curve, 
such as the one produced by `score.ScoreRVLRS`, and the output is a posterior mean, a credible 
interval, and a local false sign rate for every gene, together with a local false discovery 
rate for the priors that fit a null component.

Every prior in this module follows the same three-step interface. The prior is constructed
with the number of markers, fit to the log-likelihood curves, and then queried for
posterior summaries:

```py
prior = NormalPrior(sum_stats.m)
converged = prior.fit(log_f)
prior.posterior_inference(log_f)
results = prior.posterior_info
```

Every `fit` returns whether it converged, and stores the estimates and their standard
errors only if it did. Each prior stores the raw vector its optimizer works with, together 
with the inverse observed information where it has one, and exposes the parameters and their 
standard errors as properties named after them. `fit` also takes `diagnostics=True`, which 
adds a record of what its optimizer did at every iteration.

`posterior_inference` stores its summaries on the prior rather than returning them. Every
prior ends up with the same five attributes, each an array of length `m`: `post_means`,
`ci_lb`, `ci_ub`, `lfdr`, and `lfsr`. The last two are the local false discovery rate, the
posterior mass on the null component, and the local false sign rate, the smaller of the
posterior mass on either side of zero. Only a prior that fits a null component has a
discovery rate to report, so `lfdr` is `None` for `NormalPrior`, `LinearPrior`, and
`GeneSetPrior`.

A prior that does fit a null component weights it by $\pi_0 = 1$ rather than by the fitted
$\hat{\pi}_0$ when it forms the posterior, which bounds the mass on the null from above and
makes the discovery and sign rates conservative. Pass `use_pi_0_hat=True` to
`posterior_inference` to weight the null by $\hat{\pi}_0$ instead, which recovers the
posterior of the fitted prior. This applies to `SpikeAndSlabNormalPrior`,
`SpikeAndSlabGammaPrior`, `ASHPrior`, and `ASHHalfNormalPrior`.

The `posterior_info` property collects those arrays into a `pandas` data frame, one row per
gene in the order the genes were given, and adds the q-value and the s-value of each gene.
These are the cumulative means of the local false discovery rates and of the local false
sign rates over the genes ranked at least as highly by the corresponding rate, so they
estimate the error rate incurred by reporting all of them. A prior with no null component
has no q-values, so its frame omits the `beta_lfdr` and `beta_q` columns.

## The log-likelihood function

The one contract to understand is `log_f`. Each prior integrates the likelihood against
the prior numerically, so it needs to evaluate the likelihood of an arbitrary grid of
effect sizes, for an arbitrary subset of genes. A conforming `log_f` therefore has the
signature

```py
log_f(beta_grid, gene_mask=None) -> jax.Array  # shape (len(gene_mask), len(beta_grid))
```

where `beta_grid` is a one-dimensional grid of log odds ratios and `gene_mask` selects
genes. The prior uses `gene_mask` to select each minibatch. Because `log_f` is called inside 
`jax.jit` and differentiated through, it must be written in `jax`.

The methods of `score.ScoreRVLRS` satisfy this contract directly, and so does the
`log_likelihood` of every approximation in the `interp` module, which is what makes an
interpolated curve a drop-in replacement for an exact one:

```py
from rvlrs import ScoreEB, ScoreRVLRS, ScoreSumStats
from rvlrs.inference import NormalPrior

_, sum_stats = ScoreSumStats.from_regenie_output('sum_stats.regenie')

sum_stats.fit_contingency_counts()
assert sum_stats.fit_global_params()

eb = ScoreEB(sum_stats)
eb.fit_simple_eb()
rvlrs = ScoreRVLRS(eb)

prior = NormalPrior(rvlrs.m, int_points=50_000, T=3)
converged = prior.fit(
    rvlrs.log_likelihood_zero, batch_size=50, max_epochs=2000, lr=1E-3
)

print(f'Mean: {prior.mu_hat:.4g} ± {2 * prior.mu_se:.4g}')
print(f'SD: {prior.sigma_hat:.4g} ± {2 * prior.sigma_se:.4g}')
```

The `int_points` and `T` arguments configure the quadrature, and `T` is forwarded to
`integrator.SinhTrapezoidInfIntegrator`.

Fitting evaluates `log_f` once per minibatch per epoch, so an expensive likelihood should
be evaluated once on a grid and interpolated.

```py
import jax
import jax.numpy as jnp
from rvlrs import LinearInterp

beta_grid = jnp.linspace(-2.0, 2.0, 201)
log_lik, *_ = rvlrs.log_likelihood_eb(jax.random.PRNGKey(0), beta_grid)

lin_interp = LinearInterp(beta_grid, log_lik)
lin_interp.fit()

converged = prior.fit(lin_interp.log_likelihood, batch_size=50)
```

`interp.LinearInterp.log_likelihood` satisfies the `log_f` contract, and so does any other
function with the same signature.

## Choosing a prior

The priors differ in how much structure they impose on the effect size distribution. Each
is documented on its own page.

| Prior | Shape of the prior |
| --- | --- |
| [`NormalPrior`](inference/normal_prior.md) | A single normal density. |
| [`SpikeAndSlabNormalPrior`](inference/spike_and_slab_normal_prior.md) | A point mass at zero and a normal slab. |
| [`SpikeAndSlabGammaPrior`](inference/spike_and_slab_gamma_prior.md) | A point mass at zero and a two-sided gamma slab. |
| [`ASHPrior`](inference/ash_prior.md) | A point mass and a mixture of normals over a fixed grid of scales. |
| [`ASHHalfNormalPrior`](inference/ash_halfnormal_prior.md) | A point mass and a mixture of half-normals, which need not be symmetric. |
| [`LinearPrior`](inference/linear_prior.md) | A normal density whose mean is a linear function of gene covariates. |
| [`GeneSetPrior`](inference/gene_set_prior.md) | A normal density with its own mean and standard deviation for each gene set. |
| [`LinearGeneBayesPrior`](inference/linear_gene_bayes_prior.md) | A two-sided gamma slab whose mean is a log-linear function of gene covariates. |

A point mass at zero is worth having when most genes are expected to have no effect,
since it lets the posterior place explicit probability on exactly zero. The ASH priors
trade a parametric family for a mixture over fixed scales.

## Covariate-dependent priors

`LinearPrior`, `GeneSetPrior`, and `LinearGeneBayesPrior` shrink each gene toward a prediction from gene-level covariates rather than toward a common mean. They
take a design matrix of shape `(m, p)`, with rows in the same order as the summary
statistics, and it must be passed to both `fit` and `posterior_inference`:

```py
import numpy as np
from rvlrs.inference import LinearGeneBayesPrior

X = jnp.array(np.hstack((
    np.ones(sum_stats.m)[:, None],       # intercept
    s_het[:, None]                      # a gene-level covariate
)))

prior = LinearGeneBayesPrior(
    sum_stats.m, folds=10, n_val_sets=2,
    int_points=50_000, T=3
)
converged = prior.fit(
    rvlrs.log_likelihood_zero, X, batch_size=500, max_epochs=1000, patience=50
)

prior.posterior_inference(
    rvlrs.log_likelihood_zero, X, batch_size=500, ci_points=50_000
)
results = prior.posterior_info
```

Include an intercept column explicitly if the prior mean should not be forced through the
origin. `GeneSetPrior` is the exception to the general design matrix.

`LinearGeneBayesPrior` is flexible enough to overfit, so it fits by $k$-fold cross
validation with early stopping.

## The latent liability scale

By default the prior is placed on the log odds ratio scale, on which the likelihood is
defined. Passing `latent_omega`, the prevalence of the trait, places it on the latent
liability scale instead:

```py
prior = NormalPrior(sum_stats.m, latent_omega=0.34, int_points=50_000)
```
'''

from .ash_halfnormal_prior import ASHHalfNormalPrior
from .ash_prior import ASHPrior
from .diagnostics import SGDDiagnostics, SimplexDiagnostics
from .gene_set_prior import GeneSetPrior
from .linear_gene_bayes_prior import LinearGeneBayesPrior
from .linear_prior import LinearPrior
from .normal_prior import NormalPrior
from .spike_and_slab_gamma_prior import SpikeAndSlabGammaPrior
from .spike_and_slab_normal_prior import SpikeAndSlabNormalPrior

__all__ = [
    'ASHHalfNormalPrior',
    'ASHPrior',
    'GeneSetPrior',
    'LinearGeneBayesPrior',
    'LinearPrior',
    'NormalPrior',
    'SGDDiagnostics',
    'SimplexDiagnostics',
    'SpikeAndSlabGammaPrior',
    'SpikeAndSlabNormalPrior'
]
