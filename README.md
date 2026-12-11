[![CI Tests](https://github.com/nikhilmilind/rvlrs/actions/workflows/ci.yml/badge.svg)](https://github.com/nikhilmilind/rvlrs/actions/workflows/ci.yml)

# RVLRS

<img src="https://raw.githubusercontent.com/nikhilmilind/rvlrs/refs/heads/main/docs/images/rvlrs_icon.svg" alt="RVLRS logo" align="right" width="180">

Rare variant logistic regression from summaries (RVLRS) is a package
that provides a toolkit to estimate asymptotic profile log-likelihoods (APPLs)
for binary trait burden tests.

Most burden testing software run and report estimates from score tests. Using the popular
Gaussian approximation introduces various biases into downstream inference. We provide 
approximations to the individual-level profile log-likelihood, which helps with
inference in this regime.

We also provide various tools for inference. This includes fitting distributions to the
unobserved effect sizes, which can be used for parameter inference in hierarchical models
and Bayesian inference with empirical Bayes machinery.

Please refer to [Usage](https://nikhilmilind.dev/rvlrs/usage/) for instructions and vignettes.

## Installation

Install using `pip`:

```
pip install rvlrs
```

## LLM Usage

Code, documentation, and tests were written with the assistance of [Claude](https://claude.com/). 
Key algorithms were implemented by hand first, and then tested using LLM assistance.

## Bug Reports

Please report bugs using the issue tracker on the GitHub repository, or contribute a fix directly using
a pull request. [Contact the maintainers](https://nikhilmilind.dev/contact.html) separately to have 
your pull request considered.

## Citation

Milind N, Zhu H, Pritchard JK, Spence JP. Approximating full sample likelihoods from case-control 
rare variant summary statistics. *medRxiv*. 2026.12.08.26369872 (2026).
DOI: [10.64898/2026.12.08.26369872](https://doi.org/10.64898/2026.12.08.26369872)
