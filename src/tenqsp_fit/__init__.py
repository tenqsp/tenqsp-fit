# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""tenqsp-fit: fitting TenQSP models to data, with diagnosis of what the data determine.

>>> import tenqsp_fit as tf
>>> problem = tf.load("theoph_pop.tq")      # a TenQSP model followed by its fit part
>>> print(problem.summary())
"""

from . import _jax_setup  # noqa: F401 - first: XLA's threads, before JAX starts
from .designs import compare_designs, design
from .distributions import (
    Distribution,
    ErrorModel,
    additive,
    beta,
    boxcox,
    combined,
    combined1,
    exponential,
    fix,
    gamma,
    logitnormal,
    lognormal,
    logstudent,
    normal,
    power,
    proportional,
    student,
    uniform,
    weibull,
)
from .errors import FitTextError, ProblemError
from .fit import fit
from .identifiability import identifiability
from .laplace import Laplace
from .likelihood import Objective, objective
from .optimize import Result
from .problem import Problem
from .results import prior_predictive
from .summaries import summary
from .text import load
from .units import Observations, Unit

__version__ = "0.8.1.dev0"

__all__ = [
    "__version__",
    "Distribution",
    "ErrorModel",
    "FitTextError",
    "Laplace",
    "Objective",
    "Observations",
    "Problem",
    "ProblemError",
    "Result",
    "Unit",
    "additive",
    "beta",
    "boxcox",
    "combined",
    "combined1",
    "exponential",
    "fit",
    "fix",
    "gamma",
    "compare_designs",
    "design",
    "identifiability",
    "load",
    "logitnormal",
    "lognormal",
    "logstudent",
    "normal",
    "objective",
    "power",
    "prior_predictive",
    "proportional",
    "student",
    "summary",
    "uniform",
    "weibull",
]
