# API

Our application user interface (API) is divided into the following sections.

1. [**Summary Statistics**](sum_stats.md): We provide an object that standardizes 
the summary statistics from logistic regression. The four key summary statistics 
are the score effect size, score standard error, the number of LoF-carrying cases 
$A$, and the number of total LoF-carriers $R$. These provide information about the 
underlying effect size.
2. [**Integrators**](integrator.md): Our fitting procedures depend on numerical 
integration. Often times, we need to take integrals with respect to probability 
measures, which can result in small values that are numerically zero. We provide 
tools to perform integration in log space, with the ability to take numerical 
derivatives through the integral using `jax`.
3. [**Score-based RVLRS**](score.md): The asymptotic profile log-likelihood (APLL) 
is reconstructed from score summary statistics. Each study is prepared using a 
`ScoreEB` object, and then these are passed to a unifying `ScoreRVLRS` object that 
performs meta-analysis.
4. [**Interpolation**](interp.md): We provide a tool to linearly interpolate
log-likelihoods that are evaluated pointwise over a finite grid. This allows for arbitrary
evaluation of the log-likelihood for downstream numerical integration.
5. [**Inference**](inference.md): We provide some tools to perform empirical Bayes 
using the likelihood functions. These tools can be used with any likelihood function.
6. [**Covariate Values**](covariates.md): This is the toolkit to perform empirical
Bayes to sample from the posterior distribution of covariate values for a gene given
its observed score statistics. This is used to estimate the EB APLL.
7. [**Utilities**](util.md): Miscellaneous functions used throughout the package.
