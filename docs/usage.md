# Usage

`rvlrs` is a package that helps approximate the profile log-likelihood for
binary trait burden tests using score-based summary statistics. The tool
can be used to perform meta-analysis across studies, retrieve the various
log-likelihood approximations, and perform downstream hierarchical modeling
of the effects.

## The pipeline

![RVLRS workflow](images/rvlrs_workflow.svg)

**1. Standardize the summary statistics.**

[`ScoreSumStats`](sum_stats.md) holds the score effect size, its standard error,
and the number of LoF carriers $R$ for every marker. `ScoreSumStats.from_regenie_output` 
reads `regenie` output directly and reverts Firth correction where it detects it, 
returning both the raw and the corrected statistics.

!!! danger "Run `regenie` with no Firth correction and with `--af-cc`"

    The likelihood reconstruction assumes a score test at the null, and it needs
    the case allele frequencies to recover the contingency counts exactly. See
    [the end-to-end vignette](usage/regenie_to_inference.md) for
    why both matter.

**2. Fit the covariate value distribution.**

The covariate values are unobserved, but they shape the APLL. Our approximations for
the APLL require recovering some local (gene-level) and global (across all genes) 
parameters from the summary statistics. Fit them in this order:

1. **Local parameters.** `ScoreSumStats.fit_contingency_counts` recovers the
   contingency count $A$ of each gene and the mean covariate value
   $\bar{\eta}$ of its carriers. If `regenie` was run with `--af-cc`, $A$ is
   read from the output rather than estimated.
2. **Global parameters.** `ScoreSumStats.fit_global_params` estimates the
   prevalence $\omega$ and the covariate value variance $\sigma_\eta^2$ from
   the autosomes. It uses $A$ and closed-form method of moments estimators.
3. **Covariate value prior.** [`ScoreEB`](score.md) fits a prior on the
   carrier covariate values using the global parameters. It can fit a simple
   or a flexible distribution.

```py
from rvlrs import ScoreEB, ScoreSumStats

_, sum_stats = ScoreSumStats.from_regenie_output('data/pheno1.regenie.gz')
sum_stats.fit_contingency_counts()
assert sum_stats.fit_global_params()

eb = ScoreEB(sum_stats)
eb.fit_simple_eb()
```

!!! tip "Fit the Gaussian mixture only if you distrust $A$"

    MoM takes every contingency count at face value. If you suspect the
    estimates of $A$ are poor, fit a Gaussian mixture model (GMM) with
    [`ScoreGMM`](score.md) instead of calling `fit_global_params`. The mixture
    does not use $A$ and treats the number of cases among the carriers of each
    gene as latent. It is sensitive to its starting values, so
    it requires both `init_omega` and `init_sigma2_eta`. Set `init_omega` to the
    prevalence in the sample and check the fit as described in [diagnosing the
    global parameter fit](usage/gmm_diagnostics.md).

    ```py
    from rvlrs import ScoreGMM

    gmm = ScoreGMM(sum_stats, inf_R=200)
    assert gmm.fit(init_omega=0.15, init_sigma2_eta=0.1)
    ```

**3. Combine studies and reconstruct the log-likelihood.**

If you are analyzing a single study or multiple studies, the next step is to
construct a [`ScoreRVLRS`](score.md) object. Refer to the [meta-analysis 
vignette](usage/meta_analysis.md) for more details on analyzing multiple studies
jointly.

```py
from rvlrs import ScoreEB, ScoreRVLRS, ScoreSumStats

ebs = []

for path in ('data/cohort_a.regenie.gz', 'data/cohort_b.regenie.gz'):

    _, sum_stats = ScoreSumStats.from_regenie_output(path, mask='M2.0.01')
    sum_stats.fit_contingency_counts()
    assert sum_stats.fit_global_params()

    eb = ScoreEB(sum_stats)
    eb.fit_simple_eb()
    ebs.append(eb)

rvlrs = ScoreRVLRS(*ebs)
```

[`ScoreRVLRS`](score.md) provides `log_likelihood_rss`, `log_likelihood_zero`, and 
`log_likelihood_eb`, which represent the RSS likelihood, zeroth-order APLL, and 
EB APLL respectively.

These functions also perform basic inference tasks, such as testing the null hypothesis
of $\beta = 0$ and providing confidence intervals.

**4. Interpolate the curves.**

The log-likelihood curves evaluate on a grid of values. Use a grid that spans the
range of effect sizes you expect to see, and then interpolate it with
[`LinearInterp`](interp.md). It provides a `jax`-differentiable log-likelihood
function.

**5. Hierarchical modeling and empirical Bayes.**

The [`inference`](inference.md) module fits an effect size distribution across
genes and uses it to shrink each gene. Each class has the same pattern - fit the
distribution, and then perform posterior inference. This class can be used to 
perform gene set enrichment analysis or estimate posterior mean effects.

## The `log_f` contract

Every prior takes a callable

```py
log_f(beta_grid, gene_mask=None) -> jax.Array
```

where `beta_grid` is a one-dimensional grid of log odds ratios and `gene_mask`
selects genes. The output should have shape `(len(gene_mask), len(beta_grid))`.
The prior uses `gene_mask` to pick out each minibatch. Because `log_f` is called 
inside `jax.jit` and differentiated through, it must be written in `jax`. Curves 
only need to be correct up to a per-gene additive constant.

The `log_likelihood` method of [`LinearInterp`](interp.md) satisfies this contract
once it is fit. Anything else that produces per-gene likelihood curves can 
be plugged in the same way.

## Vignettes

| Vignette | What it covers |
| --- | --- |
| [End-to-end from `regenie`](usage/regenie_to_inference.md) | From `regenie` summary statistics to empirical Bayes for one study. |
| [Diagnosing the global parameter fit](usage/gmm_diagnostics.md) | Checking the estimates of the prevalence and the covariate value variance, and when to fit the GMM instead. |
| [Exporting log-likelihood curves](usage/exporting_likelihoods.md) | Writing curves to disk as values on a dense grid, and reloading them into `LinearInterp`. |
| [Using external log-likelihood curves](usage/external_likelihoods.md) | Using the inference machinery from curves produced by some other model. |
| [Diagnosing the covariate value sampler](usage/sampler_diagnostics.md) | Checking that the constrained HMC sampler for `log_likelihood_eb` actually mixed. |
| [Diagnosing a prior fit](usage/inference_diagnostics.md) | Diagnosing convergence issues when fitting the prior distribution. |
| [Meta-analyzing several studies](usage/meta_analysis.md) | Meta-analyzing studies. |
| [Fitting a gene set prior](usage/gene_set_prior.md) | Performing gene set enrichment analysis. |

## Installing from source

```sh
pip install -e .
```

Some functionality lives behind optional extras: `simulation` for
a simulator used by the test suite, and `gpu` for a CUDA build of
`jax`.

```sh
pip install -e '.[simulation,gpu]'
```

### Conda

We provide `conda` environments that install all the requirements for either a 
CPU or GPU workstation.

```sh
conda env create -n rvlrs -f envs/rvlrs.yml
conda env create -n rvlrs_gpu -f envs/rvlrs_gpu.yml
```

To install:

```sh
conda activate rvlrs
pip install -e .
```

The environments also contain additional requirements used for analysis.

## Running the tests

The test suite is written with `unittest` from the standard library. Run it from the 
repository root, where discovery will pick up everything under `tests/`:

```sh
python -m unittest discover -v
```

A single module, class, or test can be named directly:

```sh
python -m unittest tests.test_sum_stats
python -m unittest tests.test_sum_stats.TestScoreSumStats
python -m unittest tests.test_sum_stats.TestScoreSumStats.test_df
```

Some suites need more than the core dependencies:

| Suite | Needs |
| --- | --- |
| `test_simulation.py`, `test_score_eb.py`, `test_score_rvlrs.py`, `test_linear_interp.py` | the `simulation` extra to write `plink`-format files |
| `test_simulation.py` | `plink2` on `PATH`, for the one test that runs an association scan |

Anything that depends on `plink2` is skipped rather than failed when it is
unavailable, so a core install still gives a green run
with some tests reported as skipped. The suites that write files put them under
`data/test/` and remove it again when they finish.

Linting is separate from the tests and covers the package but not the suite:

```sh
ruff check rvlrs
```

[CI](https://github.com/nikhilmilind/rvlrs/actions/workflows/ci.yml) runs both
commands against Python 3.14 and is triggered manually.

## Measuring coverage

`coverage` comes with the `dev` extra. Measure the package rather than the suite,
since the suite is exercised by definition:

```sh
pip install -e '.[dev]'
coverage run --source=rvlrs -m unittest discover
coverage report -m --include='rvlrs/*'
```

`-m` lists the line numbers that were never executed. For a browsable version:

```sh
coverage html --include='rvlrs/*'
open htmlcov/index.html
```

## Double precision

`import rvlrs` enables 64-bit floating point in `jax`:

```py
jax.config.update('jax_enable_x64', True)
```

!!! warning "This is a process-wide setting"

    `jax.config.update` mutates the global state. Any other `jax` code in the same
    process will also default to `float64` after `rvlrs` is imported, which
    roughly doubles array memory and can noticeably slow down computation on
    GPUs and TPUs.

To opt out, set `RVLRS_DISABLE_X64=1` before the import:

```sh
RVLRS_DISABLE_X64=1 python my_script.py
```

```py
import os
os.environ['RVLRS_DISABLE_X64'] = '1'
import rvlrs
```

Results are not validated at `float32`. The setting takes effect at import time, so the environment variable has to be
set before `import rvlrs` runs. To scope precision more finely instead, leave the
default alone and use `jax.experimental.enable_x64` as a context manager around
your own code.
