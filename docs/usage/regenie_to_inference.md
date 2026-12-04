# End-to-end from `regenie`

This vignette goes from a `regenie` gene burden output file to posterior means,
credible intervals, and local false sign rates for every gene, using a
spike-and-slab gamma prior.

The data are burden tests for type 2 diabetes from All of Us, shipped with the
repository as `examples/type_2_diabetes_mellitus_all_of_us_20_or_more.regenie.gz`.
The trait has a prevalence of about 15%. Everything below can be run from
[`examples/regenie_to_inference.ipynb`](https://github.com/nikhilmilind/rvlrs/blob/main/examples/regenie_to_inference.ipynb),
which takes about seven minutes on a laptop CPU.

!!! danger "Run `regenie` with no Firth correction and with `--af-cc`"

    Do **not** pass `--firth` (or `--firth --approx`). Omit it entirely so that
    step 2 reports the plain score test. The likelihood reconstruction assumes
    the score test at the null. A Firth-penalized estimate is a different
    quantity, and while `ScoreSumStats` can revert it, the reversion is an
    approximation.

    Do pass **`--af-cc`**. It adds the `A1FREQ_CASES` and `N_CASES` columns,
    from which `ScoreSumStats` recovers the exact contingency count $A$ for
    every gene. Without them, $A$ has to be estimated.

    ```sh
    regenie \
      --step 2 \
      --bt \
      --af-cc \
      ...
    ```

## Reading the summary statistics

`regenie` is usually run with burden masks, which appear in the output as alleles
in the `ALLELE1` column, so pick the mask you want. `from_regenie_output` always
returns the raw and the Firth-reverted statistics.

```py
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from rvlrs import LinearInterp, ScoreEB, ScoreRVLRS, ScoreSumStats
from rvlrs.inference import SpikeAndSlabGammaPrior

raw_sum_stats, sum_stats = ScoreSumStats.from_regenie_output(
    'examples/type_2_diabetes_mellitus_all_of_us_20_or_more.regenie.gz',
    mask='M2.0.01'
)

print(f'{sum_stats.m} genes, {sum_stats.n} individuals')
sum_stats.df.head()
```

```
No genes are Firth-corrected; raw and corrected outputs are identical.
16789 genes, 532708 individuals

                    marker chrom  beta_hat    se_hat         S         V   R          z  A
0  ENSG00000251493.M2.0.01     5  -1.32199  0.582299 -3.898846  2.949225  25  -2.270294  0
1  ENSG00000165215.M2.0.01     7  -1.31823  0.494902 -5.382113  4.082833  33  -2.663618  0
2  ENSG00000186480.M2.0.01     7  -1.26630  0.641271 -3.079310  2.431738  23  -1.974672  0
3  ENSG00000074266.M2.0.01    11  -1.26491  0.630278 -3.184163  2.517304  26  -2.006908  0
4  ENSG00000180872.M2.0.01     6  -1.25463  0.608067 -3.393226  2.704563  23  -2.063309  0
```

!!! note

    The row order of `sum_stats.df` is not the row order of the input file because `ScoreSumStats` 
    orders by the effect size $\hat{\beta}$. The first rows above
    are the genes with the most negative estimates. `ScoreRVLRS` sorts the genes again by their effect estimate across the studies it is given, and its curves follow `rvlrs.marker`. Merge results
    back on the `marker` column rather than by position.

## Fitting the local parameters

`ScoreSumStats.fit_contingency_counts` estimates the contingency count $A$
and the mean covariate value $\bar{\eta}$ of the carriers of each gene.
These are the inputs to the zeroth-order APLL.

```py
sum_stats.fit_contingency_counts(batch_size=100)
```

```
Using the reported contingency counts; skipping the estimation of A.
```

Because `regenie` was run with `--af-cc`, `ScoreSumStats` recovered the true
contingency counts on construction, and they are used directly rather than
estimated. Pass `force=True` to estimate them anyway.

## Fitting the global parameters

The prevalence $\omega$ and the covariate value variance $\sigma^2_\eta$ are
global parameters used for the EB APLL. They are shared across genes and are
estimated from the low-MAC markers on the autosomes. `inf_R` caps which markers
enter that fit. Run this step after the local parameters have been fit:

```py
converged = sum_stats.fit_global_params()

if not converged:
    raise RuntimeError('The global parameter estimates are invalid')

print(f'omega_hat: {sum_stats.omega_hat:.4f}')
print(f'sigma2_eta_hat: {sum_stats.sigma2_eta_hat:.4f}')
```

```
348 markers are on the X chromosome, for which the model is misspecified, and
are excluded from the global parameter inference.
omega_hat: 0.1492
sigma2_eta_hat: 1.2076
```

`converged` is `True` when $\hat{\omega}$ lies strictly between zero and one
and $\hat{\sigma}^2_\eta$ is positive and finite.
Here, $\hat{\omega}$ is close to the sample prevalence of 15%.

`fit_global_params` writes its estimates onto the `ScoreSumStats` object, and
the `ScoreEB` below reads them from there. If the global parameters are already
known from elsewhere, skip this step and set the attributes directly:

```py
sum_stats.omega_hat = 0.1492
sum_stats.sigma2_eta_hat = 1.2076
```

!!! note "When to fit the Gaussian mixture instead"

    The method of moments trusts every $A$. Here $A$ comes straight from
    `--af-cc`, so it is exact. If you suspect the estimates of $A$ are poor,
    fit a Gaussian mixture with `ScoreGMM` instead, which treats $A$ as
    unobserved. [The diagnostics vignette](gmm_diagnostics.md) shows how to check the fit.

## Fitting the covariate prior

A `ScoreEB` holds the prior on the per-carrier covariate values of one study.
`fit_simple_eb` sets a normal prior in closed form from the global parameters:

```py
eb = ScoreEB(sum_stats)
eb.fit_simple_eb()

rvlrs = ScoreRVLRS(eb)
print(rvlrs)
```

```
721 of 16789 genes have summary statistics that no assignment of covariate values
can reproduce. They are recorded in the eb_feasible attribute. Discard those
curves, or substitute log_likelihood_zero for them.
449 of 16789 genes are on the X chromosome, for which the EB likelihood is
misspecified. They are excluded from the EB fit and recorded in the eb_feasible
attribute. Substitute log_likelihood_zero for their curves.
ScoreRVLRS(n_studies=1, m=16789, R=[21, 43957], n_eb_feasible=16050)
```

`ScoreEB.fit_eb` fits a mixture of normals by expectation maximization instead.
It is far more expensive, and in our tests the closed-form prior works well enough.

The two messages name the genes the EB likelihood does not apply to. Replace them
with `log_likelihood_zero`. The [sampler diagnostics vignette](sampler_diagnostics.md#genes-the-eb-likelihood-does-not-apply-to)
explains both exclusions.

!!! note "Several studies"

    To analyze several studies together, prepare one `ScoreEB` per study as above
    and pass them all to one `ScoreRVLRS`, as in `ScoreRVLRS(eb_a, eb_b)`. Each gene then gets one
    curve, summed over the studies that report it, and everything below works
    unchanged, as long as genes are matched on `rvlrs.marker`. The [meta-analysis
    vignette](meta_analysis.md) explains this in detail.

## Evaluating and interpolating the curves

Evaluate the likelihood once on a grid that is dense near zero and sparse in the
tails, and interpolate with `LinearInterp`.

```py
beta_grid = jnp.concatenate((
    jnp.linspace(-50, -6, 45),
    jnp.linspace(-5, 5, 1001),
    jnp.linspace(6, 50, 45)
))

log_lik, (log_p, log_mid_p, beta_lb, beta_ub) = rvlrs.log_likelihood_zero(
    beta_grid, inference=True
)

interp = LinearInterp(beta_grid, log_lik)
interp.fit()
```

With `inference` set, the zeroth-order APLL also returns `(log_p, log_mid_p, beta_lb, beta_ub)`,
described [below](#testing-and-bounding-each-gene).

## The EB APLL

The EB APLL is the log-likelihood we recommend for a final analysis. Instead of one
mean covariate value per gene, it draws a covariate value for every carrier and
averages the log-likelihood over the draws. That makes it much slower than the
zeroth-order curve, so it is shown here on only the five most significant genes
it applies to. A full analysis would run it on every feasible gene and keep the
zeroth-order results for the rest:

```py
feasible = np.flatnonzero(np.asarray(rvlrs.eb_feasible))
top = jnp.asarray(np.sort(feasible[np.argsort(np.asarray(log_p)[feasible])[:5]]))

log_lik_eb, log_p_eb, log_mid_p_eb, beta_lb_eb, beta_ub_eb, summary = rvlrs.log_likelihood_eb(
    jax.random.PRNGKey(1), beta_grid, gene_mask=top
)
```

We can compare the results from the EB APLL against the results from the zeroth-order
APLL:

```
                    marker    R        p_zero          p_eb  beta_lb_zero  beta_lb_eb  beta_ub_zero  beta_ub_eb  accept_prob
0  ENSG00000121753.M2.0.01  205  1.205214e-05  3.694290e-06      0.421392    0.493270      1.068594    1.189605     0.909733
1  ENSG00000130559.M2.0.01  186  6.358238e-06  2.413515e-06      0.471582    0.532869      1.152506    1.255754     0.914966
2  ENSG00000140262.M2.0.01  135  1.716117e-07  4.100385e-08      0.654386    0.743680      1.399473    1.541028     0.891889
3  ENSG00000146830.M2.0.01  222  6.225851e-13  4.908133e-14      0.834296    0.935357      1.417220    1.558526     0.879013
4  ENSG00000099381.M2.0.01   74  1.326405e-06  2.624426e-07      0.795515    0.942989      1.811140    2.052608     0.873853
```

To use the EB curves, overwrite the zeroth-order APLL curves:

```py
log_lik = log_lik.at[top].set(log_lik_eb)
log_p = log_p.at[top].set(log_p_eb)

interp = LinearInterp(beta_grid, log_lik)
interp.fit()
```

The `summary` is three numbers per gene describing how the
sampler behaved. See [the sampler diagnostics vignette](sampler_diagnostics.md#the-summary-you-always-get).

The rest of this vignette uses the zeroth-order curves for every gene.

## Testing and bounding each gene

The four per-gene results test $\beta = 0$ and provide confidence intervals.

- `log_p` is the log p-value of the exact test, computed as twice the smaller
  tail of the count of cases among the carriers at the null. The test is
  conservative, so with few carriers it rejects less often than its level.
- `log_mid_p` is the log mid-p-value of the same test. Counts as likely as the
  observed one count by half, so it averages one half under the null and does not
  pile up at one for genes with few carriers. It is useful when the p-values are used to
  check for calibration or in a false discovery rate procedure.
- `beta_lb` and `beta_ub` bound the $1 - \alpha$ confidence interval of $\beta$,
  with $\alpha = 0.05$ by default. The interval inverts the two-tail test, so
  it excludes zero exactly when `log_p` is below $\log \alpha$.

```py
tests = pd.DataFrame({
    'marker': rvlrs.marker,
    'p': np.exp(np.asarray(log_p)),
    'mid_p': np.exp(np.asarray(log_mid_p)),
    'beta_lb': np.asarray(beta_lb),
    'beta_ub': np.asarray(beta_ub)
})

print((tests.p < 0.05 / rvlrs.m).sum(), 'genes pass a Bonferroni threshold')
tests.sort_values('p').head()
```

```
4 genes pass a Bonferroni threshold

                        marker             p         mid_p   beta_lb   beta_ub
16767  ENSG00000146830.M2.0.01  6.225851e-13  2.173406e-13  0.834296  1.417220
16753  ENSG00000140262.M2.0.01  1.716117e-07  9.914810e-08  0.654386  1.399473
16774  ENSG00000133142.M2.0.01  5.985818e-07  1.702239e-07  1.141263  2.708417
16785  ENSG00000099381.M2.0.01  1.326405e-06  4.158787e-07  0.795515  1.811140
4033   ENSG00000180815.M2.0.01  4.059528e-06  3.956117e-06 -0.262059 -0.102957
```

The rows are in the order of `rvlrs.marker`, which is sorted by the reported
effect, not the order of the input file. Merge on `marker` to bring in anything
else.

A gene with no cases among its carriers has `beta_lb` equal to $-\infty$, and a
gene whose carriers are all cases has `beta_ub` equal to $\infty$. Those are the
correct one-sided intervals, not failures, so keep them rather than filtering
them out. A NaN bound is a convergence error. This can occur if the root-finding
approach for the confidence interval fails.

Pass `alpha` to either likelihood for another confidence level:

```py
_, (_, _, beta_lb_99, beta_ub_99) = rvlrs.log_likelihood_zero(
    beta_grid, inference=True, alpha=0.01
)
```

For the EB likelihood, the p-values are averaged over the covariate value draws,
and the interval inverts the tails averaged over the same draws.

## Fitting the prior

`interp.log_likelihood` satisfies the `log_f` contract, so it can be handed
straight to a prior. A spike-and-slab is a good default for burden tests, where
most genes are expected to have no effect. The point mass lets the posterior put
explicit probability on exactly zero.

```py
prior = SpikeAndSlabGammaPrior(
    rvlrs.m, int_points=50_000, T=5
)

converged = prior.fit(
    interp.log_likelihood,
    batch_size=50, max_epochs=2000
)

if not converged:
    raise RuntimeError('prior fit did not converge')

print(f'Shape: {prior.alpha_hat:.4g} ± {2 * prior.alpha_se:.4g}')
print(f'Scale: {prior.theta_hat:.4g} ± {2 * prior.theta_se:.4g}')
print(f'P(positive | non-null): {prior.pi_pos_hat:.4g} ± {2 * prior.pi_pos_se:.4g}')
print(f'P(null): {prior.pi_0_hat:.4g} ± {2 * prior.pi_0_se:.4g}')
```

```
Shape: 0.7601 ± 0.5695
Scale: 0.3282 ± 0.17
P(positive | non-null): 0.9704 ± 0.0801
P(null): 0.9894 ± 0.009323
```

The fit converged after 75 epochs, in about four minutes. It puts about 99% of
genes at exactly zero. Nearly all of the rest raise the risk of type 2 diabetes,
with effects drawn from a gamma distribution whose mean is
$0.76 \times 0.33 \approx 0.25$ on the log odds scale.

To fit the prior on the latent liability scale rather than the log odds scale,
pass the prevalence at construction. This needs `omega_hat`, so [fit the global
parameters](#fitting-the-global-parameters) first, or set it directly. The fitted
parameters then describe the latent scale, while the posterior summaries stay on the log odds scale.

```py
prior = SpikeAndSlabGammaPrior(rvlrs.m, latent_omega=sum_stats.omega_hat, int_points=50_000)
```

## Posterior inference

The `posterior_info` property collects information from the `posterior_inference` function into a data frame, one row
per gene in the order the genes were given, and adds the q-value and the s-value
of each gene.

```py
prior.posterior_inference(
    interp.log_likelihood,
    batch_size=50, ci_coverage=0.95, ci_low=-5, ci_high=5, ci_points=50_000
)

results = pd.concat((pd.DataFrame({'marker': rvlrs.marker}), prior.posterior_info), axis=1)
results = results.merge(sum_stats.df, on='marker')
results.to_csv('examples/output/type_2_diabetes.rvlrs.csv', index=None)

print((results.beta_lfsr < 0.05).sum(), 'genes with an lfsr below 0.05')
results.sort_values('beta_lfsr')[['marker', 'chrom', 'R', 'beta_hat', 'beta_pm', 'beta_ci_lb', 'beta_ci_ub', 'beta_lfsr']].head(8)
```

```
6 genes with an lfsr below 0.05

                        marker chrom     R  beta_hat   beta_pm  beta_ci_lb  beta_ci_ub     beta_lfsr
16767  ENSG00000146830.M2.0.01     7   222  1.758030  1.057416    0.767149    1.339554  1.482676e-08
16753  ENSG00000140262.M2.0.01    15   135  1.528890  0.913236    0.535329    1.274876  1.642192e-03
16785  ENSG00000099381.M2.0.01    16    74  2.235190  1.081590    0.459395    1.588326  1.685006e-02
16774  ENSG00000133142.M2.0.01     X    31  1.920000  1.459857    0.527817    2.206051  1.965034e-02
16686  ENSG00000130559.M2.0.01     9   186  1.164650  0.692831    0.000000    1.043415  3.088101e-02
16640  ENSG00000121753.M2.0.01     1   205  1.064120  0.624540    0.000000    0.967810  4.853901e-02
16469  ENSG00000101745.M2.0.01    18   294  0.819250  0.507542    0.000000    0.799740  5.971111e-02
13978  ENSG00000129680.M2.0.01     X  1589  0.232397  0.241910    0.000000    0.389020  7.894466e-02
```

Because the rows of `posterior_info` follow the order of the genes, they line up
with `rvlrs.marker`, and the summary statistics are merged back on it.

Every posterior mean is shrunk well below the reported $\hat{\beta}$, since the
prior puts 99% of its mass at zero. A credible interval with a lower bound of
exactly zero has its spike inside the interval. For those genes the local false
discovery rate and the local false sign rate are nearly equal, because almost all
of the posterior mass on the wrong side of zero is the spike itself.

The `ci_low`, `ci_high`, and `ci_points` arguments define the grid on which the
posterior CDF is evaluated, so the credible interval bounds cannot fall outside
`[ci_low, ci_high]`.

## Shrinking toward gene-level covariates

The prior above shrinks every gene toward a single common distribution. The
covariate-dependent priors shrink each gene toward a prior that depends on
gene-level features instead. They take a design matrix of shape `(m, p)` whose
rows are in the same order as `rvlrs.marker`, and it must be passed to both `fit`
and `posterior_inference`. The [gene set vignette](gene_set_prior.md) builds one
from external gene sets and fits `GeneSetPrior` to these same curves.
