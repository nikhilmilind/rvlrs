# Diagnosing the global parameter fit

`ScoreSumStats.fit_global_params` estimates the prevalence $\omega$ and the
covariate value variance $\sigma^2_\eta$ from the scores $S$ of the low-MAC
markers. It uses the contingency counts $A$ set by
`ScoreSumStats.fit_contingency_counts`, and estimates by the method of moments
(MoM). MoM can describe the data poorly if $S$ disagrees with $A$ for certain markers.

If you suspect the estimates of $A$ are poor, `ScoreGMM` fits a Gaussian
mixture instead, which treats $A$ as unobserved. On real data the mixture can stop at its
starting point or wander to a degenerate solution, even when it reports
convergence. The checks below apply to either fit.

This vignette checks the fit on the type 2 diabetes example from the [end-to-end
vignette](regenie_to_inference.md). Everything below can be run from
[`examples/gmm_diagnostics.ipynb`](https://github.com/nikhilmilind/rvlrs/blob/main/examples/gmm_diagnostics.ipynb),
which takes under a minute.

```py
import matplotlib.pyplot as plt
import numpy as np
import scipy as sp

from rvlrs import ScoreSumStats

_, sum_stats = ScoreSumStats.from_regenie_output(
    'examples/type_2_diabetes_mellitus_all_of_us_20_or_more.regenie.gz', mask='M2.0.01'
)
sum_stats.fit_contingency_counts()
converged = sum_stats.fit_global_params()

print(converged, f'{sum_stats.omega_hat:.4f}', f'{sum_stats.sigma2_eta_hat:.4f}')
```

```
True 0.1492 1.2076
```

For MoM, `converged` only says that $\hat{\omega}$ lies strictly between zero
and one and $\hat{\sigma}^2_\eta$ is positive and finite. It says nothing about
the fit, which is what the checks below are for.

## Estimated global parameters

`omega_hat` should be close to the prevalence of the trait in the sample, which is the 
fraction of cases `regenie` reports. Here it is 0.149 against a prevalence of around 15%.
For the mixture, also check that neither estimate sits exactly at its
starting value, as described under [fitting the Gaussian
mixture](#fitting-the-gaussian-mixture).

## Visualizing the fitted model

The model describes the score of a gene. Among genes with $R$ carriers, 
$A$ of them cases, the score is

\[
    S = A - \sum_{i=1}^R \sigma ( \eta_i ) \,,
\]

and the model has one normal component for every possible $A$. Component $A$
is centred at $A - \omega R$ and has a variance of $\sigma^2_\eta R \, \omega^2 (1 - \omega)^2$. 
Its weight is the probability of $A$ cases among $R$ carriers in the sample.
These components are the mixture that `ScoreGMM` fits, and MoM estimates
the same two parameters from the genes whose $A$ is known. Either way, use the
following plot to diagnose the fit:

```py
omega, sigma2_eta, n = sum_stats.omega_hat, sum_stats.sigma2_eta_hat, sum_stats.n

def component_densities(S_grid, R):

    '''The weighted density of each mixture component over S_grid, one row per case count.'''

    # One component of the mixture per number of cases A, at beta = 0
    A = np.arange(R + 1)
    weight = sp.stats.nchypergeom_fisher.pmf(A, n, np.floor(n * omega), R, 1.0)
    scale = np.sqrt(sigma2_eta * R * omega**2 * (1 - omega)**2)

    return weight[:, None] * sp.stats.norm.pdf(S_grid[None, :], loc=(A - omega * R)[:, None], scale=scale)

# The X chromosome is left out of the fit, so it is left out here too
df = sum_stats.df.query('chrom != "X"')

# One color per case count, with the few genes above 6 cases pooled
colors = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
labels = [str(a) for a in range(7)] + ['7+']

fig, axes = plt.subplots(2, 3, figsize=(10, 6), sharey=True)

for R, ax in zip(range(21, 27), axes.flat):

    genes = df[df.R == R]
    A = genes.A.clip(upper=7).to_numpy()
    S = genes.S.to_numpy()

    bins = np.arange(np.floor(S.min()) - 0.5, S.max() + 0.75, 0.25)
    S_grid = np.linspace(bins[0] - 1, bins[-1] + 1, 1000)

    components = component_densities(S_grid, R)
    components = np.vstack((components[:7], components[7:].sum(axis=0)))

    # Each histogram is scaled to its share of the genes, like its curve
    for a in range(8):
        ax.hist(
            S[A == a], bins=bins, weights=np.full((A == a).sum(), 1 / (len(S) * 0.25)),
            histtype='stepfilled', color=colors[a], alpha=0.3
        )
        ax.plot(S_grid, components[a], color=colors[a], linewidth=1.5, label=labels[a])

    ax.set_title(f'R = {R} ({len(S)} genes)')
    ax.set_xlabel('S')

for ax in axes[:, 0]:
    ax.set_ylabel('Density')

fig.legend(*axes.flat[0].get_legend_handles_labels(), title='A', loc='center right', frameon=False)
fig.tight_layout(rect=(0, 0, 0.93, 1))
```

![Histograms of the score for genes with 21 to 26 carriers, one per number of cases among the carriers, each overlaid with its own component of the fitted mixture](../images/gmm_score_density_by_A.png)

**Location, which checks $\hat{\omega}$.** Each colored histogram should sit
under its own curve, centred at $A - \hat{\omega} R$. If $\hat{\omega}$ is too
large, every curve sits to the left of its genes, and if it is too small, to the
right. The offset is $R$ times the error, so it is the same for every color in a
panel and grows slightly from panel to panel. Here every color sits under its
own curve.

**Width, which checks $\hat{\sigma}^2_\eta$.** Each histogram should be about
as wide as its curve. A $\hat{\sigma}^2_\eta$ that is too small gives curves
narrower and taller than their genes, and one that is too large gives curves
wider and flatter, overlapping their neighbours more than the genes do. Here
the curves have a standard deviation of 0.64 to 0.71, a little wider than their
genes, which spread by 0.45 to 0.59.

**Height, which checks the weights.** The area under each curve is the share of
genes the null predicts with that many cases, and the area of each histogram is
the share observed. Most genes have no effect, so the two should agree for most
colors, peaking near $A = \hat{\omega} R$, which is three to four cases here.
Genes that raise risk add cases, so a modest excess at the largest $A$ is
expected. Here 32 genes across the six panels have seven or more cases, where the
null predicts about 24.

## Fitting the Gaussian mixture

MoM is the default because the contingency counts are usually trustworthy.
`regenie` run with `--af-cc` reports them exactly. Fit the mixture only if you
suspect the estimates of $A$ are poor:

```py
from rvlrs import ScoreGMM

gmm = ScoreGMM(sum_stats, inf_R=200)
converged = gmm.fit(
    init_omega=0.15, init_sigma2_eta=0.1,
    conv_rtol=1E-3, conv_atol=1E-3
)
```

`ScoreGMM` writes its estimates to `sum_stats` in place of those of
`fit_global_params`, and nothing downstream changes.

`ScoreGMM.fit(..., simple=True)` fits the simple normal instead of the mixture.
That is the mixture collapsed onto the known contingency counts, fit by maximum
likelihood rather than by matching moments. Like MoM, it takes every $A$ at
face value.

The mixture is fit by expectation maximization (EM), and it is sensitive to
where it starts, so `init_omega` and `init_sigma2_eta` are both required. Set
`init_omega` to the prevalence in the sample, which is the
fraction of cases `regenie` reports. `converged` only says that EM stopped
moving, so check that neither estimate sits exactly at its starting value, which
happens when the first step was too small. The plot
above checks the mixture the same way it checks MoM.

## If a check fails

A fit that fails any of these is worth looking into before anything downstream
is run. For the mixture, try another start first, keeping `init_omega` at the
prevalence. If no fit passes, and the global parameters are known, they can be
set directly on the `ScoreSumStats` object instead:

```py
sum_stats.omega_hat = 0.15
sum_stats.sigma2_eta_hat = 1.2
```
