# Diagnosing the covariate value sampler

A constrained Hamiltonian Monte Carlo sampler is used to draw covariate
values when estimating the EB APLL.

The sampler is written in `jax` and can therefore fail quietly. 
A chain whose step size has collapsed still returns a finite, smooth, entirely plausible-looking curve — it is just the
average over a chain that never moved.

Everything below uses the type 2 diabetes example from the [end-to-end
vignette](regenie_to_inference.md), with the covariate prior from
`fit_simple_eb`. It can be run from
[`examples/sampler_diagnostics.ipynb`](https://github.com/nikhilmilind/rvlrs/blob/main/examples/sampler_diagnostics.ipynb),
which takes about three minutes.

```py
import jax
import jax.numpy as jnp
import numpy as np

from rvlrs import HMCOptions, LinearInterp, ScoreEB, ScoreRVLRS, ScoreSumStats
from rvlrs.inference import SpikeAndSlabGammaPrior

_, sum_stats = ScoreSumStats.from_regenie_output(
    'examples/type_2_diabetes_mellitus_all_of_us_20_or_more.regenie.gz', mask='M2.0.01'
)
sum_stats.fit_contingency_counts()

assert sum_stats.fit_global_params()

eb = ScoreEB(sum_stats)
eb.fit_simple_eb()

rvlrs = ScoreRVLRS(eb)
```

The sampler is the slow part of the package, so the examples run it on six
genes, picked at random among those the EB APLL applies to, with at most 64
carriers each:

```py
R = np.asarray(rvlrs.R)[0]
eligible = np.flatnonzero(np.asarray(rvlrs.eb_feasible) & (R <= 64))

genes = jnp.asarray(np.sort(np.random.default_rng(0).choice(eligible, 6, replace=False)))
print(rvlrs.marker[np.asarray(genes)], R[np.asarray(genes)])
```

```
['ENSG00000114646.M2.0.01' 'ENSG00000261873.M2.0.01'
 'ENSG00000077150.M2.0.01' 'ENSG00000183779.M2.0.01'
 'ENSG00000256223.M2.0.01' 'ENSG00000121741.M2.0.01'] [34 57 43 54 30 55]
```

!!! note "`fit_simple_eb` and `fit_eb` check the same thing"

    Both priors make `log_likelihood_eb` available, and both record
    `eb_feasible` the same way. `fit_simple_eb` needs no local parameters while
    the feasibility check does. If you run it before
    `ScoreSumStats.fit_contingency_counts`, that part of the check is completed
    by `ScoreRVLRS` when it is built. The X chromosome exclusion needs no local
    parameters, so it happens whichever order you use. The flag is populated by
    the time you have a `ScoreRVLRS`.

## The summary you always get

`log_likelihood_eb` never returns the curve alone. Every call returns a
[`covariates.EBSummary`](../covariates.md) beside it, holding three numbers per
gene: the acceptance probability, the step size, and the constraint residual at
the starting point. With one study, each field has one entry per gene. With several, 
each field has one row per study passed to `ScoreRVLRS`, and one column per gene.

```py
beta_grid = jnp.linspace(-5.0, 5.0, 101)
hmc_options = HMCOptions(num_warmup=500, num_samples=1000)

log_lik, log_p, log_mid_p, beta_lb, beta_ub, summary = rvlrs.log_likelihood_eb(
    jax.random.PRNGKey(1), beta_grid, gene_mask=genes, hmc_options=hmc_options
)

print(np.round(np.asarray(summary.accept_prob), 3))
print(np.asarray(summary.step_size).min(), np.asarray(summary.start_error).max())
```

```
[0.865 0.888 0.905 0.875 0.868 0.853]
0.28781611735000506 1.4606726391517754e-17
```

Each field is reduced over a gene's chains in the direction a problem shows up
in: the acceptance probability is *averaged*, the step size is the *minimum*, and
the starting residual is the *maximum*. One bad chain out of four is enough to
spoil the average over chains that the likelihood is built from, so a gene should
stand out even if its other chains were fine. What the three numbers mean, and
what a failure looks like in them, is described [below](#initialization-on-constraint-manifold).

## Asking for the diagnostics

Use `return_diagnostics=True` to retrieve in-depth diagnostics. With
one study it is a single [`covariates.EBDiagnostics`](../covariates.md), holding
the draws and everything derived from them. With several studies it is a tuple with one per
study:

```py
log_lik, log_p, log_mid_p, beta_lb, beta_ub, summary, diagnostics = rvlrs.log_likelihood_eb(
    jax.random.PRNGKey(1), beta_grid,
    gene_mask=genes,
    num_chains=4,
    return_diagnostics=True,
    hmc_options=hmc_options
)

print(diagnostics.n_genes, diagnostics.num_chains, diagnostics.num_samples)
print(diagnostics.strata)
```

```
6 4 1000
[32, 64]
```

Genes are indexed *positionally*, in the same order as the rows of `log_lik`.
Each study's diagnostics cover only the genes that study reports, so with one
study gene `i` in the diagnostics is row `i` of the likelihood. With several, the
positions skip the genes a study does not report. `diagnostics.gene_mask` maps
those positions back to indices into `rvlrs.marker`.

!!! warning "Request diagnostics for a handful of genes, not for all of them"

    The six genes above are a few megabytes, but 20,000 genes at a padded MAC of 
    512 with these settings would be over three terabytes.

## Genes the EB likelihood does not apply to

Three kinds of gene take no part in the EB likelihood. They are recorded in the `eb_feasible` flag.

### The X chromosome

The X chromosome is coded differently for males and females, resulting in excess
rare variant homozygosity in the burden genotyping, violating the modeling assumptions of the APLL.

Nothing about this depends on the data of a particular gene, so `fit_eb` and
`fit_simple_eb` drop the X chromosome outright and report it:

```
449 of 16789 genes are on the X chromosome, for which the EB likelihood is
misspecified. They are excluded from the EB fit and recorded in the eb_feasible
attribute. Substitute log_likelihood_zero for their curves.
```

The zeroth-order likelihood is unaffected. Use it for these genes, as 
in [substituting the zeroth-order curves](#substituting-the-zeroth-order-curves) below.

### Genes the model cannot represent

The draws have to reproduce both

\[
    \sum_{i=1}^R \sigma ( \eta_i ) = A - S \,, \quad \sum_{i=1}^R \sigma ( \eta_i )
    \left[ 1 - \sigma ( \eta_i ) \right] = V \,.
\]

It is possible for genes to have values of $A$, $S$, and $V$ such that no 
$(\eta_1, \dots, \eta_R)$ can satisfy this constraint. This generally happens
when the rare variant homozygosity of the burden genotype is too high.

`fit_simple_eb` and `fit_eb` check it before sampling anything, record the
result in `eb_feasible`, and report a count when any gene fails. On the example
it prints:

```
721 of 16789 genes have summary statistics that no assignment of covariate values
can reproduce. They are recorded in the eb_feasible attribute. Discard those
curves, or substitute log_likelihood_zero for them.
```

Together with the X chromosome, that leaves 16,050 of the 16,789 genes for the
EB likelihood.

### Genes on the bound

The second sum can be no larger than

\[
    V_{\max} = (A - S) \left[ 1 - \frac{A - S}{R} \right] \,,
\]

and it reaches that value only when every $\eta_i$ is equal. A gene whose $V$
equals $V_{\max}$, up to rounding, is therefore reproduced by exactly one
assignment of covariate values, and the sampler has nowhere to move. Such genes
are excluded too, with their own message. The example above has none.
Reverting the Firth correction puts genes exactly on this bound, and cohort A of the
[meta-analysis vignette](meta_analysis.md) prints:

```
780 of 15089 genes have a Fisher information on the bound, which only equal
covariate values reproduce. They are recorded in the eb_feasible attribute.
Substitute log_likelihood_zero for their curves.
```

`rvlrs.eb_feasible` is a boolean array with one entry per gene, in the row order
of the curves. With several studies, a gene is marked `False` if any study that
reports it cannot represent it, and `rvlrs.study_eb_feasible` holds the flag of
each study. `eb.eb_feasible` holds the same flag for one study, in the order of
`eb.sum_stats.marker`.

### Dropping them

Either kind of excluded gene is handled the same way, since `eb_feasible` covers
both. Dropping them is the simplest response, and the right one if the affected
genes are few and not of interest. Evaluate the likelihood on the feasible genes 
only, and carry the gene identifiers alongside so the rows stay interpretable:

```py
feasible, = jnp.nonzero(rvlrs.eb_feasible)

log_lik, log_p, log_mid_p, beta_lb, beta_ub, summary = rvlrs.log_likelihood_eb(
    jax.random.PRNGKey(1), beta_grid, gene_mask=feasible
)
genes = rvlrs.marker[np.asarray(feasible)]

interp = LinearInterp(beta_grid, log_lik)
interp.fit()
```

The curves now have one row per kept gene, so anything downstream has to be told
the new count rather than `rvlrs.m`:

```py
prior = SpikeAndSlabGammaPrior(len(feasible), int_points=50_000, T=5)
```

### Substituting the zeroth-order curves

Usually preferable, because it keeps every gene in the analysis. Evaluate the zeroth-order APLL for all genes,
and then overwrite the rows the EB curve is valid for. On a full run that is every gene in `feasible`. The notebook does the same with
its six genes, which are all feasible.

```py
log_lik, (log_p, log_mid_p, beta_lb, beta_ub) = rvlrs.log_likelihood_zero(
    beta_grid, inference=True
)

log_lik_eb, log_p_eb, log_mid_p_eb, beta_lb_eb, beta_ub_eb, summary = rvlrs.log_likelihood_eb(
    jax.random.PRNGKey(1), beta_grid, gene_mask=feasible
)
log_lik = log_lik.at[feasible].set(log_lik_eb)
log_p = log_p.at[feasible].set(log_p_eb)
log_mid_p = log_mid_p.at[feasible].set(log_mid_p_eb)
beta_lb = beta_lb.at[feasible].set(beta_lb_eb)
beta_ub = beta_ub.at[feasible].set(beta_ub_eb)
```

Row order and gene count are unchanged, so nothing downstream needs adjusting.
Passing `gene_mask=feasible` also means the sampler is never run on a gene the EB
likelihood does not apply to, avoiding unecessary computation.

Both curves are only defined up to a per-gene additive constant, so mixing the
two families across rows is safe. They are not on a common scale in any other
sense, which is worth remembering if you compare curves *between* genes rather
than fitting a prior across them.

## Initialization on constraint manifold

HMC must begin on the constraint surface because the integrator can only
preserve constraints that already hold.

```py
print(np.asarray(diagnostics.start_error).max())
```

```
9.844909984274533e-17
```

That is the squared norm of the two constraints at the starting point, one value
per gene per chain, and `summary.start_error` is its maximum over each gene's
chains. Compare it against `HMCFeasibleStartOptions.tol`, which defaults to `1e-16`. 
Anything above it means the projection onto the constraint surface did not converge,
and nothing downstream is trustworthy.

## Acceptance and step size

The diagnostics report the acceptance rate and the step size
per chain rather than reduced per gene:

```py
print(np.round(np.asarray(diagnostics.mean_accept_prob()), 3))
print(np.asarray(diagnostics.step_size).min())
```

```
[[0.861 0.893 0.887 0.882]
 [0.893 0.871 0.893 0.891]
 [0.904 0.89  0.872 0.877]
 [0.88  0.894 0.843 0.876]
 [0.86  0.889 0.872 0.862]
 [0.88  0.883 0.877 0.873]]
0.2826519297546827
```

Each row represents a gene and each column represents a chain. Dual averaging targets
`HMCOptions.target_accept`, which defaults to 0.8, and every chain here is close
to it.

!!! warning "What a collapsed chain looks like"

    The failure to watch for is an acceptance rate near zero paired with a step
    size many orders of magnitude below the others (*e.g.*, `1e-90` rather than `1e-1`).
    Dual averaging responds to rejection by shrinking the step, so if the chain
    cannot move at all, the step size runs away toward zero and the chain freezes
    in place.

    The usual cause is a starting point off the constraint surface, which is why
    `start_error` is worth reading first. Neither the collapse nor the bad start
    can be recovered from the draws alone, which is why both are reported
    separately.

## Mixing

`rhat` and `ess` reduce over the coordinates of each gene, and `converged` folds
both into one verdict. Both statistics come from `arviz_stats` in their
rank-normalized split forms so the numbers are comparable with what any other
tool would report.

```py
print(np.round(diagnostics.rhat(), 4))
print(np.round(diagnostics.ess(), 1))
print(diagnostics.converged())
```

```
[1.0065 1.0057 1.0052 1.0051 1.0037 1.0064]
[2274.9 2633.3 2267.8 2600.7 2679.6 2743.1]
[ True  True  True  True  True  True]
```

`rhat` takes the *maximum* over a gene's coordinates, since a gene has mixed
only once every coordinate has, and `ess` takes the *minimum*, which is the
coordinate the draws are least informative about. The conventional thresholds are
1.01 and 100, which is what `converged` defaults to.

Every gene passes. The closest to the threshold is gene 0, with an R-hat of
1.0065 on 4000 draws. A gene just above 1.01 should be sampled with a longer chain.

To find which coordinate is responsible for a gene's R-hat, check per coordinate:

```py
worst = int(np.argmax(diagnostics.rhat()))
print(np.round(diagnostics.rhat_for_gene(worst), 4).max())
print(np.round(diagnostics.ess_for_gene(worst), 1).min())
print(len(diagnostics.rhat_for_gene(worst)))
```

```
1.0065
2274.9
34
```

These return one value per *real* carrier, and the padded coordinates are
dropped. Gene 0 has 34 carriers, and its largest per-coordinate R-hat is the
1.0065 that `rhat` reports for it.

Four chains cost four times as much. You can run the EB APLL with
the default single chain, then re-run a small `gene_mask` with `num_chains=4` and
`return_diagnostics=True` to check that the sampler is behaving on genes
you care about.

## When a statistic is not a number

| Value | Meaning | What to do |
| --- | --- | --- |
| `nan` | No statistic exists. Every chain of every coordinate sat at exactly the same value, or the chains were too short to split. | Treat the curve as unusable. Check `start_error`, then `step_size`. |
| `inf`, or a value like `1e15` | The chains disagree on a coordinate that none of them explored. | Treat the curve as unusable. Check `start_error`, then `step_size`. |
| R-hat above 1.01 | The chains have not converged on a common distribution. | Raise `num_warmup`, then `num_samples`. |
| ESS well below `num_chains * num_samples` | The draws are correlated. Ordinary for HMC, and only a problem if it is small in absolute terms. | Raise `num_samples`. |

`converged` requires a *finite* statistic, so neither `nan` nor `inf` passes,
however permissive the thresholds you give it. A gene that fails should be
resampled rather than trusted.

## Looking at the draws

`eta_samples_for_gene` gives one gene's draws, trimmed to its real carriers:

```py
draws = diagnostics.eta_samples_for_gene(4)
print(draws.shape, int(diagnostics.R[4]), int(diagnostics.R_max[4]))
```

```
(4, 1000, 30) 30 32
```

Genes are sampled in strata that share a padded carrier count so that the
sampler compiles once per stratum rather than once per gene. The stored draws
follow that layout — padded to the stratum width and grouped by it — and
`diagnostics.eta_samples` exposes it directly if you want a whole stratum at
once:

```py
print({R_max: block.shape for R_max, block in diagnostics.eta_samples.items()})
```

```
{32: (1, 4, 1000, 32), 64: (5, 4, 1000, 64)}
```

The padded coordinates are drawn from the prior but are not constrained, so they
move freely and mean nothing. `eta_samples_for_gene` drops them for you.
