# Meta-analyzing several studies

`ScoreRVLRS` takes one fitted `ScoreEB` per study and evaluates the likelihood
of all of them together. A gene reported by several studies gets one curve, the
sum of the log-likelihoods of every study that reports it.

Each study is still prepared on its own, exactly as in the [end-to-end
vignette](regenie_to_inference.md). What needs care is the order of the genes. 
`ScoreRVLRS` merges the studies on their marker IDs and sorts the merged genes again, 
so its rows line up with none of the studies it was built from. 
**Key everything on `rvlrs.marker`, never on position.**

The examples are two type 2 diabetes cohorts from All of Us, shipped with the
repository, with prevalences of about 5% and 25%. Everything below can be run from
[`examples/meta_analysis.ipynb`](https://github.com/nikhilmilind/rvlrs/blob/main/examples/meta_analysis.ipynb),
which takes about eight minutes.

## Preparing each study

Every study gets its own `ScoreSumStats` and `ScoreEB`, and its own global
parameter estimates, since the prevalence, the covariate value variance, and
the covariate value prior all differ between studies:

```py
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from rvlrs import LinearInterp, ScoreEB, ScoreRVLRS, ScoreSumStats
from rvlrs.inference import SpikeAndSlabGammaPrior

studies = {
    'cohort_a': 'examples/type_2_diabetes_mellitus_all_of_us_20_or_more_cohort_A_firth.regenie.gz',
    'cohort_b': 'examples/type_2_diabetes_mellitus_all_of_us_20_or_more_cohort_B_firth.regenie.gz'
}

ebs = {}

for name, path in studies.items():

    _, sum_stats = ScoreSumStats.from_regenie_output(path, mask='M2.0.01', firth=True)
    sum_stats.fit_contingency_counts()

    assert sum_stats.fit_global_params()
    print(f'omega_hat: {sum_stats.omega_hat:.4f}, sigma2_eta_hat: {sum_stats.sigma2_eta_hat:.4f}')

    eb = ScoreEB(sum_stats)
    eb.fit_simple_eb()

    ebs[name] = eb
```

```
780 out of 15089 genes are Firth-corrected, reverting...
omega_hat: 0.0494, sigma2_eta_hat: 1.2087
938 out of 15089 genes are Firth-corrected, reverting...
omega_hat: 0.2508, sigma2_eta_hat: 1.1948
```

Unlike the end-to-end example, these cohorts were run through `regenie` with
Firth correction. `firth=True` tells `ScoreSumStats` to expect it and revert the
corrected genes to the score test, which the likelihood assumes. The reversion
is an approximation, as the [end-to-end
vignette](regenie_to_inference.md) warns, so run `regenie`
without `--firth` when you can.

The studies are merged on their marker IDs, so the same gene has to carry the
same ID in every study. `regenie` names a gene's burden test after the gene and
the mask, such as `ENSG00000186092.M2.0.01`, so read the same `mask` from every
file. Two studies run with different mask definitions produce IDs that never
match, and every gene then appears as reported by one study only.

## Building the meta-analysis

```py
rvlrs = ScoreRVLRS(*ebs.values(), names=ebs.keys())

print(rvlrs)
```

```
ScoreRVLRS(n_studies=2, m=15504, R=[21, 22126], n_eb_feasible=13142)
```

The studies are indexed in the order they were passed, and `rvlrs.names` holds
their names in that order. The names label the per-study columns of
[`rvlrs.df`](#the-gene-table). Without `names`, the studies are numbered from 1.
`rvlrs.m` counts the genes reported by any study.

## The order of the genes

Every curve, p-value, interval, and feasibility flag that `ScoreRVLRS` returns
follows `rvlrs.marker`, and so does every attribute with a gene axis. Row `j` of
any of them is the gene `rvlrs.marker[j]`.

```py
for name, eb in ebs.items():
    in_order = np.array_equal(eb.sum_stats.marker, rvlrs.marker[:eb.sum_stats.m])
    print(name, eb.sum_stats.m, in_order)
```

```
cohort_a 15089 False
cohort_b 15089 False
```

Even a single study should not be indexed by position across the two objects.
Both sort on the same effect estimate, but genes with tied estimates can come out
in a different order.

To line up anything indexed by a study's own rows with the merged genes, look
each merged gene up by its ID. `pandas.Index.get_indexer` does this in one call
and gives `-1` for a gene the study does not report:

```py
rows = {
    name: pd.Index(eb.sum_stats.marker).get_indexer(rvlrs.marker)
    for name, eb in ebs.items()
}
```

`rows['cohort_a'][j]` is the row of `ebs['cohort_a'].sum_stats` that holds gene
`rvlrs.marker[j]`, or `-1` if that study does not report it.

## What each study contributes

The summary statistics of every study are copied onto `ScoreRVLRS` on
construction, already aligned with `rvlrs.marker`. `rvlrs.beta_hat`,
`rvlrs.se_hat`, `rvlrs.S`, `rvlrs.V`, `rvlrs.R`, `rvlrs.A`, and
`rvlrs.eta_bar_hat` each have one row per study and one column per gene. These
attributes keep their study axis even when there is only one study.

An entry for a gene that a study does not report is zero, which is also a value
a real gene can take, so read `rvlrs.mask` alongside them. It is 1 where a study
reports a gene and 0 where it does not:

```py
mask = np.asarray(rvlrs.mask).astype(bool)

print(mask.sum(axis=1))           # genes reported by each study
print((mask.sum(axis=0) == 2).sum())  # genes reported by both
```

```
[15089 15089]
14674
```

### The gene table

`rvlrs.df` collects all of this into one table, with one row per gene in the
order of `rvlrs.marker`. Its index runs from 0 to `rvlrs.m - 1`, so the index of
a row is that gene's position in every curve, and the value to pass in a
`gene_mask`.

```py
rvlrs.df.columns
```

```
Index(['marker', 'chrom', 'beta_hat_ivw', 'se_hat_ivw', 'z_ivw', 'n_reporting',
       'eb_feasible', 'beta_hat_cohort_a', 'se_hat_cohort_a', 'S_cohort_a',
       'V_cohort_a', 'R_cohort_a', 'A_cohort_a', 'eta_bar_hat_cohort_a',
       'z_cohort_a', 'eb_feasible_cohort_a', 'beta_hat_cohort_b',
       'se_hat_cohort_b', 'S_cohort_b', 'V_cohort_b', 'R_cohort_b',
       'A_cohort_b', 'eta_bar_hat_cohort_b', 'z_cohort_b',
       'eb_feasible_cohort_b'],
      dtype='str')
```

The first columns describe each gene across the studies. `n_reporting` counts
the studies that report it, and `eb_feasible` is `rvlrs.eb_feasible`. Each study
then contributes `beta_hat`, `se_hat`, `S`, `V`, `R`, `A`, `eta_bar_hat`, `z`,
and `eb_feasible`, suffixed with its name. Unlike the attributes, the table
leaves an entry missing where a study does not report a gene, rather than zero.
`R` and `A` are nullable integers and the per-study `eb_feasible` is a nullable
boolean, so they keep their types alongside the gaps.

A single study is not suffixed. Its table has `marker`, `chrom`, `beta_hat`,
`se_hat`, `S`, `V`, `R`, `A`, `eta_bar_hat`, `z`, and `eb_feasible`, and leaves
out the combined columns, which would repeat the study's own. Nothing is missing,
so `R` and `A` are plain integers and `eb_feasible` is a plain boolean.

## Selecting genes

The `gene_mask` argument of every likelihood indexes the rows of `ScoreRVLRS`,
not the rows of any one study. The index of `rvlrs.df` is exactly that, so a
filter on the table gives a mask directly:

```py
# Autosomal genes reported by both studies
gene_mask = rvlrs.df.query('chrom != "X" and n_reporting == 2').index.to_numpy()
print(len(gene_mask))
```

```
14377
```

The attributes of `rvlrs`, and `rvlrs.marker`, work as well:

```py
# Genes with at most 1000 carriers in every study that reports them
gene_mask, = np.nonzero(np.asarray(rvlrs.R).max(axis=0) <= 1000)

# Genes named in a list
genes_of_interest = ['ENSG00000186092.M2.0.01', 'ENSG00000187634.M2.0.01']
named, = np.nonzero(np.isin(rvlrs.marker, genes_of_interest))
```

!!! warning "A mask built on one study selects the wrong genes"

    A mask computed from `eb.sum_stats`, such as from `eb.sum_stats.R`, indexes
    that study's own order. Passed to `ScoreRVLRS` it runs without error and
    returns the curves of whichever genes happen to sit at those rows. Build
    masks from `rvlrs.df` or the attributes of `rvlrs`, or translate them
    through the marker IDs.

## Evaluating the likelihoods

All three likelihoods are called exactly as for one study:

```py
beta_grid = jnp.concatenate((
    jnp.linspace(-50, -6, 45),
    jnp.linspace(-5, 5, 1001),
    jnp.linspace(6, 50, 45)
))

log_lik_zero = rvlrs.log_likelihood_zero(beta_grid)
log_lik_rss = rvlrs.log_likelihood_rss(beta_grid)
```

The zeroth-order and EB curves are the sums of the curves of the studies that
report each gene. The RSS curve is the normal likelihood of
`rvlrs.beta_hat_ivw` with standard error `rvlrs.se_hat_ivw`, which for a gene in
one study is that study's own estimate.

The p-values and intervals pool the carriers of every study that reports a gene:

- With `inference=True`, `log_likelihood_zero` treats the pooled number of cases
  as binomial with the carrier-weighted mean case rate of the studies.
- `log_likelihood_eb` pairs draw $b$ of each study with draw $b$ of the others and
  treats the pooled number of cases as Poisson binomial over all of their
  carriers. That is the exact null given the draws, so nothing is approximated
  beyond the sampling itself.

The EB APLL is the one we recommend for a final
analysis. It is slow, so the notebook does not run it, and the rest of this page
fits the prior to the zeroth-order curves.

```py
key = jax.random.PRNGKey(0)
rng = np.random.default_rng(0)
order = rng.permutation(rvlrs.m)

log_lik_eb = np.empty((rvlrs.m, beta_grid.size))
log_p_eb = np.empty(rvlrs.m)
summaries = []

for start in range(0, rvlrs.m, 1000):

    batch = jnp.asarray(np.sort(order[start:start + 1000]))
    key, batch_key = jax.random.split(key)

    log_lik, log_p, log_mid_p, beta_lb, beta_ub, summary = rvlrs.log_likelihood_eb(
        batch_key, beta_grid, gene_mask=batch, verbose=False
    )

    log_lik_eb[np.asarray(batch)] = np.asarray(log_lik)
    log_p_eb[np.asarray(batch)] = np.asarray(log_p)
    summaries.append((np.asarray(batch), summary))
```

Each batch is written back into the rows it came from, so the assembled arrays
follow `rvlrs.marker` like everything else.

## Genes the EB likelihood does not apply to

A gene has a meaningless EB curve if it is on the X chromosome, if no
assignment of covariate values can reproduce its summary statistics, or if its
Fisher information sits on the bound that only equal covariate values reach.
Reverting the Firth correction produces genes of the last kind, so they are the
largest group excluded in both cohorts here. See
[genes the EB likelihood does not apply to](sampler_diagnostics.md#genes-the-eb-likelihood-does-not-apply-to)
for all three.

- `rvlrs.study_eb_feasible` has one row per study. An entry is `False` for a
  gene that study cannot represent, and also for a gene it does not report.
- `rvlrs.eb_feasible` is `True` for a gene only if every study that reports it
  can represent it.

Use `rvlrs.eb_feasible` to decide which EB results to keep, since it is aligned
with the rows of the curves. A gene that is fine in one study and not in another
is marked `False`, and its pooled EB curve should be replaced or dropped like any
other. This is common. In the two cohorts above, only 13,142 of the 15,504
genes are marked `True`, and 1,667 of the 14,674 shared genes are representable
in one study but not the other.

```py
study_feasible = np.asarray(rvlrs.study_eb_feasible)
print(np.asarray(rvlrs.eb_feasible).sum())
print(((study_feasible.sum(axis=0) == 1) & (mask.sum(axis=0) == 2)).sum())
```

```
13142
1667
```

Substituting the zeroth-order results for them works exactly as for one study:

```py
log_lik, (log_p, log_mid_p, beta_lb, beta_ub) = rvlrs.log_likelihood_zero(
    beta_grid, inference=True
)

feasible, = np.nonzero(np.asarray(rvlrs.eb_feasible))
log_lik_eb, log_p_eb, *_ = rvlrs.log_likelihood_eb(
    key, beta_grid, gene_mask=jnp.asarray(feasible), verbose=False
)

log_lik = log_lik.at[feasible].set(log_lik_eb)
log_p = log_p.at[feasible].set(log_p_eb)
```

The [sampler diagnostics vignette](sampler_diagnostics.md#genes-the-eb-likelihood-does-not-apply-to)
explains why each kind of gene is excluded.

## Sampler diagnostics with several studies

The `summary` returned by `log_likelihood_eb` has one row per study and one
column per selected gene. An entry is `NaN` where a study does not report a
gene, since that gene was never sampled there. Check every study, ignoring those
gaps:

```py
log_lik, log_p, log_mid_p, beta_lb, beta_ub, summary = rvlrs.log_likelihood_eb(
    key, beta_grid, gene_mask=jnp.arange(200), verbose=False
)

for i, name in enumerate(rvlrs.names):
    accept_prob = np.asarray(summary.accept_prob[i])
    reported = ~np.isnan(accept_prob)
    print(name, reported.sum(), np.nanmin(accept_prob), np.nanmax(np.asarray(summary.start_error[i])))
```

With `return_diagnostics=True`, the last element is a tuple with one
`EBDiagnostics` per study. Each covers only the genes its study reports, so its
positions skip the others, and `gene_mask` holds each gene's index into
`rvlrs.marker`. To find the diagnostics of a gene by name:

```py
*_, diagnostics = rvlrs.log_likelihood_eb(
    key, beta_grid, gene_mask=jnp.arange(20), return_diagnostics=True, verbose=False
)

gene = rvlrs.marker[3]
for name, study_diagnostics in zip(rvlrs.names, diagnostics):
    k, = np.nonzero(rvlrs.marker[np.asarray(study_diagnostics.gene_mask)] == gene)
    if k.size == 0:
        print(name, 'does not report', gene)
    else:
        print(name, study_diagnostics.rhat_for_gene(int(k[0])).max())
```

With a single study, neither has a study axis: the summary fields have one entry
per gene and the diagnostics are a single `EBDiagnostics`, as described in the
[sampler diagnostics vignette](sampler_diagnostics.md).

## Collecting the results

A prior is fit to the merged curves as in the [end-to-end
vignette](regenie_to_inference.md), after interpolating them with
`LinearInterp`:

```py
interp = LinearInterp(beta_grid, log_lik_zero)
interp.fit()

prior = SpikeAndSlabGammaPrior(rvlrs.m, int_points=10_000, T=5)

converged = prior.fit(
    interp.log_likelihood,
    batch_size=2000, max_epochs=10_000, lr=0.05, decay_rate=0.7, check_every=500
)
assert converged

print(f'Shape: {prior.alpha_hat:.4g} ± {2 * prior.alpha_se:.4g}')
print(f'Scale: {prior.theta_hat:.4g} ± {2 * prior.theta_se:.4g}')
print(f'P(positive | non-null): {prior.pi_pos_hat:.4g} ± {2 * prior.pi_pos_se:.4g}')
print(f'P(null): {prior.pi_0_hat:.4g} ± {2 * prior.pi_0_se:.4g}')
```

```
Shape: 0.9212 ± 0.5323
Scale: 0.2697 ± 0.1086
P(positive | non-null): 0.994 ± 0.08879
P(null): 0.98 ± 0.0124
```

The prior is close to the end-to-end one: about 98% of genes have no effect, 
and nearly all of the rest raise risk.

Its `posterior_info` follows `rvlrs.marker`, similar to `rvlrs.df`. The two tables
share their index and line up side by side:

```py
prior.posterior_inference(interp.log_likelihood, batch_size=2000, ci_points=50_000)

results = pd.concat((rvlrs.df, prior.posterior_info), axis=1)
```

The per-gene results of a likelihood line up the same way, as in
`rvlrs.df.assign(log_p=np.asarray(log_p))`.

To bring in a column that only a study's own table has, such as the Firth flag,
merge its `df` on the marker IDs with a suffix, rather than placing it by
position:

```py
for name, eb in ebs.items():
    study = eb.sum_stats.df[['marker', 'firth']].rename(columns={'firth': f'firth_{name}'})
    results = results.merge(study, on='marker', how='left')

results.sort_values('beta_lfsr').to_csv('examples/output/type_2_diabetes.meta.csv', index=None)

print((results.beta_lfsr < 0.05).sum(), 'genes with an lfsr below 0.05')
results.sort_values('beta_lfsr')[
    ['marker', 'n_reporting', 'beta_hat_ivw', 'beta_pm', 'beta_lfsr', 'firth_cohort_a', 'firth_cohort_b']
].head(10)
```

```
6 genes with an lfsr below 0.05

                        marker  n_reporting  beta_hat_ivw   beta_pm     beta_lfsr firth_cohort_a firth_cohort_b
15463  ENSG00000146830.M2.0.01            2      1.648324  1.110735  6.619189e-09          False           True
15441  ENSG00000140262.M2.0.01            2      1.441118  0.957159  7.870771e-04          False           True
15254  ENSG00000101745.M2.0.01            2      0.849824  0.616950  6.646267e-03          False           True
15485  ENSG00000099381.M2.0.01            2      2.113090  1.134065  6.686569e-03          False           True
15365  ENSG00000137776.M2.0.01            2      1.062255  0.738656  1.281719e-02           True           True
15378  ENSG00000130559.M2.0.01            2      1.109784  0.733950  1.381102e-02           True           True
15453  ENSG00000106633.M2.0.01            2      1.574062  0.888027  5.911838e-02           True           True
15366  ENSG00000144357.M2.0.01            2      1.070378  0.642894  6.542949e-02          False           True
15279  ENSG00000121753.M2.0.01            2      0.891631  0.574016  7.413773e-02          False           True
15494  ENSG00000135100.M2.0.01            1      2.751329  1.170857  8.145720e-02            NaN           True
```
