# Using external log-likelihood curves

Any per-gene likelihood can be fit with the models in `rvlrs.inference`. 
This vignette starts from curves on the disk and ends with a `log_f` the priors accept. 
Fitting a prior to it is exactly as in the [end-to-end vignette](regenie_to_inference.md#fitting-the-prior).

The external model here is the RSS approximation: a curve centred on `BETA` with standard
deviation `SE`. Everything below can be run from
[`examples/external_likelihoods.ipynb`](https://github.com/nikhilmilind/rvlrs/blob/main/examples/external_likelihoods.ipynb).

## What the priors require

Each prior integrates the likelihood against the prior numerically, so it needs
to evaluate the likelihood at an arbitrary grid of effect sizes for an arbitrary
subset of genes:

```py
log_f(beta_grid, gene_mask=None) -> jax.Array
```

Three things follow from that signature.

- `log_f` is called inside `jax.jit` and differentiated through, so it must be
  written in `jax`. A `numpy` or `torch` callable will not do.
- The grid is chosen by the prior, not by you, and it will include points outside
  whatever grid your model was evaluated on. The behavior in the tails matters.
- Curves need only be correct up to a per-gene additive constant, since the
  constant cancels in the posterior.

The way to satisfy all three is to hand your evaluations to `LinearInterp`, which
interpolates linearly between them, extrapolates with the slopes of the end
segments, and exposes exactly this signature.

## Writing the external curves

To have something on disk, evaluate the normal approximation on a grid and store
it with the grid, one row per gene and one column per effect size:

```py
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from rvlrs import LinearInterp

regenie = pd.read_table(
    'examples/type_2_diabetes_mellitus_all_of_us_20_or_more.regenie.gz', sep=' ', engine='pyarrow'
)
regenie = regenie[regenie.ALLELE1 == 'M2.0.01']

eval_grid = np.concatenate((
    np.linspace(-50, -6, 45),
    np.linspace(-5, 5, 1001),
    np.linspace(6, 50, 45)
))

wald = -0.5 * ((regenie.BETA.values[:, None] - eval_grid[None, :]) / regenie.SE.values[:, None])**2

curves = pd.DataFrame(wald, columns=[f'{b:.6g}' for b in eval_grid])
curves.insert(0, 'ensg', regenie.ID.str.replace(r'\..*$', '', regex=True).values)

curves.to_parquet('examples/output/type_2_diabetes.wald.parquet', index=False)
np.save('examples/output/type_2_diabetes.wald_grid.npy', eval_grid)
```

Your own model replaces this step. What follows assumes only a file like it.

## From a stored grid

Rows must be in a known order, and that order fixes the gene identity of every
array the priors return.

```py
curves = pd.read_parquet('examples/output/type_2_diabetes.wald.parquet')

genes = curves.ensg.values
beta_grid = np.load('examples/output/type_2_diabetes.wald_grid.npy')
log_lik = curves.drop(columns='ensg').to_numpy()

m, n = log_lik.shape
assert n == beta_grid.shape[0]

# Anchoring each curve is optional but keeps the numbers well scaled.
log_lik = log_lik - log_lik.max(axis=1, keepdims=True)

interp = LinearInterp(beta_grid, log_lik)
interp.fit()

print(m, n)
```

```
16789 1091
```

`interp.log_likelihood` is now a conforming `log_f`. It takes any grid, including
points far outside the stored one, and any gene indices, repeats included:

```py
print(interp.log_likelihood(jnp.linspace(-100, 100, 7), gene_mask=jnp.array([0, 0, 1])).shape)
```

```
(3, 7)
```

Hand it to any prior together with `m`, and carry `genes` alongside the
`posterior_info` it produces, as in `prior.posterior_info.assign(ensg=genes)`.

!!! warning "Extrapolation"

    `LinearInterp` explicitly assumes linear tails outside the evaluation grid. This
    might not be accurate for your likelihood curves, and may require you to write a 
    custom `log_f` function that extrapolates appropriately for your use case. You can
    get away with using the linear tails if you evaluate the grid far enough into the tails.

## Writing `log_f` yourself

If the likelihood has a closed form, skip the interpolation and write it
directly. It only has to be a `jax` function with the right signature:

```py
beta_hat = jnp.asarray(regenie.BETA.values)
se_hat = jnp.asarray(regenie.SE.values)

def log_f(beta_grid, gene_mask=None):

    '''The normal log-likelihood of each gene's estimate at each grid value.'''

    if gene_mask is None:
        gene_mask = jnp.arange(beta_hat.shape[0])

    b = beta_hat[gene_mask][:, None]
    s = se_hat[gene_mask][:, None]

    return jax.scipy.stats.norm.logpdf(b, loc=beta_grid[None, :], scale=s)
```

Up to the per-gene constant, it agrees with the interpolated stored curves:

```py
check_grid = jnp.linspace(-3, 3, 7)
difference = log_f(check_grid) - interp.log_likelihood(check_grid)
print(np.abs(np.asarray(difference - difference[:, :1])).max())
```

```
7.275957614183426e-12
```

Two requirements are easy to miss. `gene_mask` may be an array of indices *or* a
boolean mask, and the priors pass indices with repeats when the final minibatch
is padded, so index rather than filter. The normal approximation (also called the
RSS likelihood) is already implemented in `ScoreRVLRS`, so you do not need to 
implement it this way.

## Covariate-dependent priors

Nothing changes for the covariate-dependent priors except that the design matrix
must be in the same row order as the curves. External curves arrive with their
own gene ordering, so align the covariates to `genes` explicitly, for instance
with `features.set_index('ensg').reindex(genes)`, rather than trusting two files
to agree. The [gene set vignette](gene_set_prior.md#building-overlapping-gene-sets) builds
such a matrix.
