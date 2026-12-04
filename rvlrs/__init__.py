r'''Rare variant logistic regression from summaries (REV-uh-luhrz).

Reconstructs logistic regression likelihood curves for rare variant burden tests from
summary statistics, and fits priors on the effect sizes by empirical Bayes.
'''

__version__ = '0.1.0'

import os

import jax

# The likelihood reconstruction works with contingency counts and
# log-likelihoods whose dynamic range exceeds what float32 can represent, so
# double precision is enabled process-wide on import. Set RVLRS_DISABLE_X64=1
# before importing to opt out.
if os.environ.get('RVLRS_DISABLE_X64', '') != '1':
    jax.config.update('jax_enable_x64', True)

from .covariates import EBDiagnostics, EBOptions, EBSummary, HMCOptions
from .integrator import SinhTrapezoidInfIntegrator
from .interp import LinearInterp
from .score import ScoreEB, ScoreGMM, ScoreRVLRS
from .sum_stats import ScoreSumStats

__all__ = [
    'EBDiagnostics',
    'EBOptions',
    'EBSummary',
    'HMCOptions',
    'LinearInterp',
    'ScoreEB',
    'ScoreGMM',
    'ScoreRVLRS',
    'ScoreSumStats',
    'SinhTrapezoidInfIntegrator'
]
