# Exporting log-likelihood curves

Sometimes, you may be interested in generating the APLL curves and 
saving them to the disk (for an external GeneBayes run, for example).
This vignette writes the curves to disk as values
on a dense grid, and reads them back into `LinearInterp`.

This example starts from a `ScoreRVLRS` built on the type 2 diabetes example, exactly as in
the [end-to-end vignette](regenie_to_inference.md). Everything below can be run
from
[`examples/exporting_likelihoods.ipynb`](https://github.com/nikhilmilind/rvlrs/blob/main/examples/exporting_likelihoods.ipynb),
which takes under two minutes and writes its files to `examples/output/`.

```py
import jax.numpy as jnp
import numpy as np
import pandas as pd

from rvlrs import LinearInterp, ScoreEB, ScoreRVLRS, ScoreSumStats

_, sum_stats = ScoreSumStats.from_regenie_output(
    'examples/type_2_diabetes_mellitus_all_of_us_20_or_more.regenie.gz', mask='M2.0.01'
)

sum_stats.fit_contingency_counts()

assert sum_stats.fit_global_params()

eb = ScoreEB(sum_stats)
eb.fit_simple_eb()

rvlrs = ScoreRVLRS(eb)

genes = pd.Series(rvlrs.marker).str.replace(r'\..*$', '', regex=True)
```

The curves below are zeroth-order. For a final analysis, export the EB curves
instead, with the zeroth-order ones substituted for the genes the EB likelihood
does not apply to, as in [the end-to-end vignette](regenie_to_inference.md#the-eb-apll).
Nothing about the export changes.

## Writing the curves

Pick a grid, evaluate, and store the values. Keep the grid with the curves, since
the values are meaningless without it. Use a grid that is dense near zero and
sparse in the tails, as for any `LinearInterp`, since the tails are close to
linear.

The curves are only defined up to a per-gene additive constant, and it is good practice
to anchor the curves to zero.

```py
beta_grid = jnp.concatenate((
    jnp.linspace(-50, -6, 45),
    jnp.linspace(-5, 5, 1001),
    jnp.linspace(6, 50, 45)
))

log_lik = rvlrs.log_likelihood_zero(beta_grid)
log_lik = log_lik - log_lik.max(axis=1, keepdims=True)
```

A single `.npz` keeps the grid, the curves, and the gene identifiers together:

```py
np.savez_compressed(
    'examples/output/type_2_diabetes.log_likelihood.npz',
    ensg=genes.values,
    beta_grid=np.asarray(beta_grid),
    log_lik=np.asarray(log_lik)
)
```

For a consumer that reads tables, write one column per grid point instead:

```py
curves = pd.DataFrame(
    np.asarray(log_lik),
    columns=[f'{b:.6g}' for b in np.asarray(beta_grid)]
)
curves.insert(0, 'ensg', genes.values)

curves.to_parquet('examples/output/type_2_diabetes.log_likelihood.parquet', index=False)
```

For the 16,789 genes and 1,091 grid points of this example, the `.npz` is 136 MB
and the parquet file is 182 MB.

## Reading them back

The stored grid and curves reload into `LinearInterp`. The gene identifiers are
stored as strings, so loading them needs `allow_pickle=True`:

```py
stored = np.load('examples/output/type_2_diabetes.log_likelihood.npz', allow_pickle=True)

interp = LinearInterp(stored['beta_grid'], stored['log_lik'])
interp.fit()

assert np.array_equal(stored['ensg'], genes.values)
print(np.abs(np.asarray(interp.log_likelihood(beta_grid)) - np.asarray(log_lik)).max())
```

```
0.0
```

`LinearInterp` passes through every stored value, so on the stored grid the
reloaded curves are exactly the curves that were written. Between grid points it
interpolates linearly, and beyond the ends it extrapolates with the slopes of the
end segments.

A parquet file reloads the same way. Its column names are the grid values:

```py
curves = pd.read_parquet('examples/output/type_2_diabetes.log_likelihood.parquet')

interp = LinearInterp(
    curves.columns[1:].astype(float).to_numpy(),
    curves.drop(columns='ensg').to_numpy()
)
interp.fit()
```

`interp.log_likelihood` satisfies the `log_f` contract the priors expect, so it can
be passed to `fit` and `posterior_inference` directly, as in the [external curves
vignette](external_likelihoods.md).

Whichever format you pick, carry the gene identifiers with the curves. Their rows
follow `rvlrs.marker`, which is sorted by $\hat{\beta}$, so row order alone will
not line the curves back up with the input file.
