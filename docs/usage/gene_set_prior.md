# Fitting a gene set prior

`GeneSetPrior` is a hierarchical model for gene sets. Each set gets a normal
prior with its own mean and its own standard deviation. That prior is the
distribution of effect sizes among the set's members, and it is estimated from
their likelihood curves. The fitted mean says whether a set shifts its members
away from zero, and the fitted standard deviation says how much the members
differ from one another. Both come with standard errors, and each set comes with
a test against the null that its members have no effect.

The parameters of one set do not interact with those of any other. Fitting many
sets in one call therefore gives the same estimates as fitting each set on its
own, and the sets may overlap, as described below.

This vignette asks whether genes whose burden raises or lowers HbA1c also carry
burden effects on type 2 diabetes. HbA1c measures average blood glucose, so the
answer should be yes. Both traits are shipped as examples, and everything below
can be run from
[`examples/gene_set_prior.ipynb`](https://github.com/nikhilmilind/rvlrs/blob/main/examples/gene_set_prior.ipynb),
which takes about two minutes.

## The type 2 diabetes curves

The curves are the zeroth-order curves of the [end-to-end
vignette](regenie_to_inference.md), interpolated with `LinearInterp`:

```py
import jax.numpy as jnp
import numpy as np
import pandas as pd

from rvlrs import LinearInterp, ScoreEB, ScoreRVLRS, ScoreSumStats
from rvlrs.inference import GeneSetPrior

_, sum_stats = ScoreSumStats.from_regenie_output(
    'examples/type_2_diabetes_mellitus_all_of_us_20_or_more.regenie.gz', mask='M2.0.01'
)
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

interp = LinearInterp(beta_grid, rvlrs.log_likelihood_zero(beta_grid))
interp.fit()
```

For a final analysis, use the EB curves instead, as the end-to-end vignette
describes. Nothing below changes.

## Building overlapping gene sets

The prior takes the gene sets as an indicator matrix `X` of shape `(n, p)` and a
log-likelihood function with `n` curves, one per row of `X`. The columns of `X`
are sets. Each row has exactly one 1, which marks the set that curve belongs to.

A row is a membership, not a gene. A gene in three sets contributes three rows,
each with a copy of its curve. A gene in no set contributes no rows.

The sets here come from the HbA1c burden tests. Genes are ranked by their HbA1c
effect, and the sets are nested (the top 100, 200, 300, 400, and 500 genes in
each direction). A set of all genes is added as a reference. Every ranked gene is
therefore in several sets.

```py
hba1c = pd.read_table(
    'examples/hba1c_all_of_us_20_or_more.regenie.gz', sep=' ', engine='pyarrow'
)
hba1c = hba1c[hba1c.ALLELE1 == 'M2.0.01']

# Rank only the genes that also have a type 2 diabetes curve, so every set is full
hba1c = hba1c[hba1c.ID.isin(rvlrs.marker)].sort_values('BETA', ascending=False)
print(len(hba1c), 'genes in both files')

gene_sets = {}
for n in (100, 200, 300, 400, 500):
    gene_sets[f'increasing_top_{n}'] = hba1c.ID.values[:n]
for n in (100, 200, 300, 400, 500):
    gene_sets[f'decreasing_top_{n}'] = hba1c.ID.values[::-1][:n]
gene_sets['all_genes'] = rvlrs.marker

names = list(gene_sets)
```

```
12488 genes in both files
```

Each membership becomes one row. `gene_index` holds the position of its curve in
`interp`, and `set_index` the column of its set:

```py
position = pd.Series(np.arange(rvlrs.m), index=rvlrs.marker)
gene_index = np.concatenate([position[ids].to_numpy() for ids in gene_sets.values()])
set_index = np.concatenate([np.full(len(ids), j) for j, ids in enumerate(gene_sets.values())])

X = jnp.asarray(np.eye(len(names))[set_index])
print(X.shape)
```

```
(19789, 11)
```

The 16,789 genes contribute 19,789 rows. The log-likelihood passed to the prior
returns the curve of each row by looking up its gene. The prior asks for curves
through `gene_mask`, which here indexes rows rather than genes:

```py
gene_index = jnp.asarray(gene_index)

def log_f(beta_grid, gene_mask=None):
    '''The likelihood curves of the memberships, one row per gene in each set.'''
    rows = gene_index if gene_mask is None else gene_index[gene_mask]
    return interp.log_likelihood(beta_grid, gene_mask=rows)
```

## Fitting the prior

The prior is sized by the number of rows, not the number of genes:

```py
prior = GeneSetPrior(X.shape[0], int_points=1000, floor_scale=8)
print(f'tau_floor: {prior.tau_floor:.4f}')

converged = prior.fit(
    log_f, X,
    batch_size=2000, max_epochs=10_000, lr=0.005, decay_rate=0.7, check_every=500
)
assert converged
```

```
tau_floor: 0.0480
RuntimeWarning: The standard deviation contributions of gene sets [5, 6, 7, 8, 9,
10] reached the floor 0.04805. A contribution of zero is the null for a set, so
this is a boundary estimate rather than a failure, and their standard errors are
reported as NaN because nothing two-sided is identified there. See the
tau_floored attribute
```

The fit converges at its second check, in about 45 seconds.
If a fit of your own does not converge, ask for `diagnostics=True`, as in
[Diagnosing a prior fit](inference_diagnostics.md).

The fitted parameters are indexed by the columns of `X`:

```py
pd.DataFrame({
    'set': names,
    'n_genes': np.asarray(X.sum(axis=0), dtype=int),
    'kappa': np.asarray(prior.kappa_hat),
    'kappa_se': np.asarray(prior.kappa_se),
    'tau': np.asarray(prior.tau_hat),
    'tau_se': np.asarray(prior.tau_se),
    'floored': np.asarray(prior.tau_floored)
}).round(4)
```

```
                   set  n_genes   kappa  kappa_se     tau  tau_se  floored
    increasing_top_100      100  0.3049    0.0314  0.1999  0.0320    False
    increasing_top_200      200  0.2763    0.0196  0.1487  0.0245    False
    increasing_top_300      300  0.2433    0.0156  0.1374  0.0203    False
    increasing_top_400      400  0.2158    0.0126  0.1112  0.0190    False
    increasing_top_500      500  0.1966    0.0107  0.0922  0.0189    False
    decreasing_top_100      100 -0.1992    0.0270  0.0480     NaN     True
    decreasing_top_200      200 -0.1887    0.0182  0.0480     NaN     True
    decreasing_top_300      300 -0.1694    0.0144  0.0480     NaN     True
    decreasing_top_400      400 -0.1530    0.0123  0.0480     NaN     True
    decreasing_top_500      500 -0.1438    0.0108  0.0480     NaN     True
             all_genes    16789  0.0044    0.0011  0.0480     NaN     True
```

`kappa_hat` is the prior mean of each set and `tau_hat` its prior standard
deviation, both on the log odds scale. Genes that raise HbA1c raise the risk of
type 2 diabetes, and genes that lower it lower the risk. In both directions the
mean shrinks as a set reaches further down the ranking, from 0.30 for the top 100
increasing genes to 0.20 for the top 500. All genes together sit at nearly zero.

The increasing sets have a width of their own, and it narrows as the set grows,
from 0.20 for the top 100 to 0.09 for the top 500. The top-ranked genes differ
substantially in how much they raise risk. The decreasing sets are as narrow as
the floor allows.

## A set on the floor

A set that reaches `tau_floor` is a boundary estimate, not a failure. For such a
set:

- `tau_hat` is an upper bound, not an estimate. The width is smaller than the
  floor, by an amount the fit cannot tell.
- `tau_se`, `squared_effect_se`, and both bounds of `squared_effect_ci` are NaN.
- `kappa_hat` and `kappa_se` are still estimated normally.
- The likelihood ratio test below still applies.

The floor trades resolution for a fit that converges. Lowering it, with
`tau_floor` or `floor_scale`, resolves narrower widths if the data can identify
them. It also needs a finer grid, since the floor should stay a few grid cells
wide, and it can stop the fit from converging.

## Testing each set

Two summaries combine the mean and the width of a set into a single number:

- `mean_effect` is $\hat{\kappa}_j$ itself. It keeps its sign, so it separates
  a set that raises the effects of its members from one that lowers them.
- `squared_effect` is $\hat{\kappa}_j^2 + \hat{\tau}_j^2$, the expected squared
  effect of a member. A set scores highly whether it shifts its members away from
  zero or spreads them out, so this ranks sets by how much effect they carry,
  regardless of direction.

Each set is also tested against the null that its members have no effect at all,
$\kappa_j = \tau_j = 0$. The statistic is a likelihood ratio, and
`squared_effect_log_p` is the natural log p-value of the likelihood ratio test.

```py
ci_lb, ci_ub = prior.squared_effect_ci()

pd.DataFrame({
    'set': names,
    'squared_effect': np.asarray(prior.squared_effect),
    'ci_lb': np.asarray(ci_lb),
    'ci_ub': np.asarray(ci_ub),
    'log10_p': np.asarray(prior.squared_effect_log_p) / np.log(10)
}).round(4)
```

```
                   set  squared_effect   ci_lb   ci_ub   log10_p
    increasing_top_100          0.1329  0.0955  0.1850  -41.4846
    increasing_top_200          0.0985  0.0761  0.1274  -63.3485
    increasing_top_300          0.0781  0.0618  0.0986  -75.7299
    increasing_top_400          0.0589  0.0468  0.0742  -80.7056
    increasing_top_500          0.0471  0.0374  0.0595  -85.2554
    decreasing_top_100          0.0420     NaN     NaN  -12.9882
    decreasing_top_200          0.0379     NaN     NaN  -25.5559
    decreasing_top_300          0.0310     NaN     NaN  -32.8359
    decreasing_top_400          0.0257     NaN     NaN  -36.6332
    decreasing_top_500          0.0230     NaN     NaN  -42.2442
             all_genes          0.0023     NaN     NaN    0.0000
```

Every HbA1c set carries an effect on type 2 diabetes. The expected squared effect
falls as a set grows, but the p-value keeps shrinking, because a larger set has
more members to provide evidence.

The confidence interval of `squared_effect` is built on the log scale, so it is
asymmetric and never reaches below zero. It is NaN for the sets on the floor,
since their width has no standard error.

!!! warning "Overlapping sets are not independent tests"

    Each test is valid for its own set. Sets that share genes share data, though,
    so their statistics are correlated. Here `increasing_top_500` contains every
    gene of `increasing_top_100`, and the two p-values are not two separate pieces
    of evidence. Account for this when correcting for multiple testing.

!!! warning "The test is against no effect, not against the other genes"

    A small p-value says that the members of a set have nonzero effects. It does
    not say that they have larger effects than the genes outside it. If every
    gene in the genome had modest effects, every set would test as significant.
