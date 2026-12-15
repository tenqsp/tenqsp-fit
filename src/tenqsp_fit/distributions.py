# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""Distributions (of a parameter between units, or as a prior) and residual error models.

The names and keyword combinations are TenQSP's (``normal(mean, sd)``, ``lognormal(median,
sdlog)``, ...), so a distribution reads the same in a model and in a fit. An argument is a
number (the start of an estimated quantity), ``fix(number)`` (held), or, for a parameter that
varies between units, a formula of estimated quantities and data columns (a covariate model).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import tenqsp as tq

from .errors import nearest

_Formula = type(tq.formula("x"))  # TenQSP's formula class

__all__ = [
    "Distribution",
    "ErrorModel",
    "Fixed",
    "additive",
    "combined",
    "combined1",
    "exponential",
    "fix",
    "gamma",
    "beta",
    "boxcox",
    "logitnormal",
    "logstudent",
    "lognormal",
    "normal",
    "power",
    "proportional",
    "student",
    "uniform",
    "weibull",
]


@dataclass(frozen=True)
class Fixed:
    """A value held fixed, written ``fix(value)``."""

    value: float

    def __str__(self) -> str:
        return f"fix({_num(self.value)})"


def fix(value: float) -> Fixed:
    """Hold one argument of a distribution or an error model at ``value``:
    ``tf.lognormal(median=1.5, sdlog=tf.fix(0.5))``."""
    return Fixed(_as_float(value, "fix"))


def _num(x: float) -> str:
    """A number as it would be written: 0.5, 1e-6, 30."""
    text = repr(float(x))
    if "e" in text:
        mant, exp = text.split("e")
        return f"{mant.removesuffix('.0')}e{int(exp)}"
    return text.removesuffix(".0")


def _as_float(x, what: str) -> float:
    if isinstance(x, bool) or not isinstance(x, int | float):
        raise TypeError(f"{what}: expected a number, got {x!r}.")
    if not math.isfinite(x):
        raise ValueError(f"{what}: the value must be finite, got {x!r}.")
    return float(x)


# ----------------------------------------------------------------------------- distributions
# Accepted keyword combinations (as TenQSP's), in the order they are written.
_COMBOS: dict[str, list[tuple[str, ...]]] = {
    "normal": [("mean", "sd"), ("mean", "var"), ("mean", "cv")],
    "lognormal": [
        ("median", "sdlog"),
        ("median", "cv"),
        ("meanlog", "sdlog"),
        ("meanlog", "cv"),
        ("mean", "cv"),
        ("mean", "sdlog"),
    ],
    "exponential": [("mean",), ("rate",)],
    "logitnormal": [("median", "sdlogit")],
    "weibull": [("shape", "scale")],
    "gamma": [
        ("shape", "rate"),
        ("shape", "scale"),
        ("mean", "sd"),
        ("mean", "var"),
        ("mean", "cv"),
    ],
    "beta": [("alpha", "beta"), ("mean", "concentration"), ("mean", "var"), ("mean", "sd")],
    "boxcox": [("median", "sdlog", "power")],
    "student": [("mean", "sd", "df")],
    "logstudent": [("median", "sdlog", "df")],
    "uniform": [("lower", "upper")],
}
# Usable for a parameter that varies between units
BETWEEN_UNITS = (
    "normal", "lognormal", "exponential", "logitnormal", "weibull", "gamma", "beta", "boxcox",
    "student", "logstudent",
)  # fmt: skip
_LATER = {
    "uniform": "uniform is a prior, not a distribution between units",
}
# Usable as a prior (priors.log_density); the others are distributions between units only
PRIORS = ("normal", "lognormal", "exponential", "logitnormal", "weibull", "gamma", "beta",
          "uniform")  # fmt: skip
# the shape a family adds to its location and spread (estimated, or held with fix())
SHAPES = {"boxcox": "power", "student": "df", "logstudent": "df"}
# a spread of 0 means "does not vary" (estimate x ~ normal(mean=0.75, sd=0)), for the families
# that are normal on some scale and have a one-value form
SPREADS = ("sd", "var", "cv", "sdlog", "sdlogit")
SPREAD_ZERO_FAMILIES = ("normal", "lognormal", "logitnormal")
# the spread between occasions, written after the spread between units with "_occasion"
# (lognormal(median=0.13, sdlog=0.3, sdlog_occasion=0.1)); normal on the same scale as the
# spread between units, so for the families that are normal on a transformed scale
OCCASION = "_occasion"
_LEVEL = re.compile(r"[a-z][a-z0-9_]*")  # a level: occasion, or a group column in lower case
OCCASION_SPREADS = {
    "normal": ("sd", "var"),
    "lognormal": ("sdlog", "cv"),
    "logitnormal": ("sdlogit",),
    "boxcox": ("sdlog",),
}
_POSITIVE = {
    "sd", "var", "cv", "sdlog", "sdlogit", "rate", "shape", "scale", "alpha", "beta",
    "concentration", "df",
}  # fmt: skip


@dataclass(frozen=True)
class Distribution:
    """A distribution with its arguments as written, e.g. ``lognormal(median=1.5, sdlog=0.5)``.
    Each argument is a number, a ``Fixed`` value, or a formula (text)."""

    name: str
    args: tuple[tuple[str, float | Fixed | str], ...] = field(default=())

    def __str__(self) -> str:
        return f"{self.name}(" + ", ".join(f"{k}={_arg_text(v)}" for k, v in self.args) + ")"

    def __repr__(self) -> str:
        return f"tf.{self}"

    @property
    def keywords(self) -> tuple[str, ...]:
        return tuple(k for k, _ in self.args)


def _arg_text(v) -> str:
    return _num(v) if isinstance(v, float) else str(v)


def _make(name: str, kwargs: dict, *, formulas: bool = True) -> Distribution:
    combos = _COMBOS[name]
    known = sorted({k for c in combos for k in c})
    kwargs = dict(kwargs)
    by_level: dict[str, list[str]] = {}  # spreads between occasions and groups, per level
    for k in kwargs:
        level = level_of(k)
        if level is not None:
            by_level.setdefault(level, []).append(k)
    extra = [_level_arg(name, level, keys, kwargs) for level, keys in by_level.items()]
    for keys in by_level.values():
        for k in keys:
            del kwargs[k]
    if any(level != OCCASION[1:] for level in by_level):
        # a spread between groups: a quantity may vary between groups only (its spread
        # between units held at 0)
        unit = [k for k in kwargs if k in SPREADS]
        if not unit:
            kwargs[OCCASION_SPREADS[name][0]] = Fixed(0.0)
        elif not isinstance(kwargs[unit[0]], Fixed | str | _Formula):
            v = _as_float(kwargs[unit[0]], f"{name}: '{unit[0]}'")
            if v == 0:
                kwargs[unit[0]] = Fixed(0.0)
    for k in kwargs:
        if k not in known:
            raise TypeError(
                f"{name}: unknown argument '{k}'.{nearest(k, known)} Accepted: {_accepted(name)}."
            )
    combo = next((c for c in combos if set(c) == set(kwargs)), None)
    if combo is None:
        raise TypeError(
            f"{name}: the arguments {sorted(kwargs) or '(none)'} are not a valid combination. "
            f"Accepted: {_accepted(name)}."
        )
    args = []
    for k in combo:  # written order: location first, then spread
        v = kwargs[k]
        if isinstance(v, Fixed):
            num = v.value
        elif isinstance(v, str | _Formula):
            if not formulas:
                raise TypeError(f"{name}: '{k}' must be a number here, got the formula {v!s}.")
            v = _formula_text(v, f"{name}: '{k}'")
            args.append((k, v))
            continue
        else:
            v = num = _as_float(v, f"{name}: '{k}'")
        _check(name, k, num)
        args.append((k, v))
    _check_together(name, {k: (v.value if isinstance(v, Fixed) else v) for k, v in args})
    args += sorted(extra, key=lambda a: level_of(a[0]) != OCCASION[1:])  # occasion first
    return Distribution(name, tuple(args))


def level_of(key: str) -> str | None:
    """The level a spread keyword is for: ``sdlog_occasion`` -> occasion, ``cv_site`` ->
    site; None for any other keyword."""
    head, sep, level = key.partition("_")
    if sep and head in SPREADS and _LEVEL.fullmatch(level):
        return level
    return None


def _level_arg(name: str, level: str, keys: list, kwargs: dict):
    """A spread between occasions (``sdlog_occasion=0.1``) or between the groups of a level
    (``sdlog_study=0.2``): one per level, a number or fix(number), for a family that is
    normal on some scale."""
    what = "occasions" if level == OCCASION[1:] else f"groups ({level})"
    allowed = OCCASION_SPREADS.get(name)
    if allowed is None:
        raise TypeError(
            f"{name}: a spread between {what} is for normal, lognormal, logitnormal and "
            f"boxcox (normal on their scale); {name} takes none."
        )
    written = [f"{a}_{level}" for a in allowed]
    for k in keys:
        if k not in written:
            raise TypeError(
                f"{name}: unknown argument '{k}'.{nearest(k, written)} The spread between "
                f"{what}: {' or '.join(written)}."
            )
    if len(keys) > 1:
        raise TypeError(f"{name}: give one spread between {what}, not {' and '.join(keys)}.")
    k = keys[0]
    v = kwargs[k]
    if isinstance(v, str | _Formula):
        raise TypeError(f"{name}: '{k}' is a number or fix(number), not a formula.")
    num = v.value if isinstance(v, Fixed) else _as_float(v, f"{name}: '{k}'")
    if not num > 0:
        raise ValueError(
            f"{name}: '{k}' must be > 0 (got {_num(num)}); leave it out for a quantity that "
            f"does not vary between {what}."
        )
    return (k, v if isinstance(v, Fixed) else num)


def occasion_arg(dist: Distribution):
    """A distribution's spread between occasions as ``(keyword, value)``, or None."""
    return next(((k, v) for k, v in dist.args if k.endswith(OCCASION)), None)


def level_args(dist: Distribution) -> list[tuple[str, str, object]]:
    """A distribution's spreads between groups as ``(level, keyword, value)`` (not the one
    between occasions)."""
    out = []
    for k, v in dist.args:
        level = level_of(k)
        if level is not None and level != OCCASION[1:]:
            out.append((level, k, v))
    return out


def between_units_only(dist: Distribution) -> Distribution:
    """The distribution without its spreads between occasions and groups."""
    return Distribution(dist.name, tuple((k, v) for k, v in dist.args if level_of(k) is None))


def occasion_sd(key: str, value):
    """The SD between occasions on the family's normal scale, from its keyword and value (a
    number or a JAX array): ``sdlog``, ``sd`` and ``sdlogit`` as given; a ``cv`` of the
    lognormal as sqrt(log(1 + cv^2)); a ``var`` as its root."""
    import jax.numpy as jnp

    base = key.partition("_")[0]
    if base == "cv":
        return jnp.sqrt(jnp.log1p(value**2))
    if base == "var":
        return jnp.sqrt(value)
    return value


def _check_together(name: str, a: dict) -> None:
    """Arguments that are each valid but not together (formulas are not checked)."""
    num = {k: v for k, v in a.items() if isinstance(v, int | float)}
    if name == "normal" and "cv" in num and num.get("mean") == 0 and num["cv"] != 0:
        raise ValueError("normal: a cv of a mean of 0 is an sd of 0; give normal(mean=0, sd=...).")
    if name == "beta" and "mean" in num and ("sd" in num or "var" in num):
        m = num["mean"]
        var = num["sd"] ** 2 if "sd" in num else num["var"]
        if not var < m * (1 - m):
            raise ValueError(
                f"beta: with mean {_num(m)} the variance must be below mean*(1 - mean) = "
                f"{_num(m * (1 - m))} (an sd below {_num(math.sqrt(m * (1 - m)))}); got "
                f"{_num(var)}."
            )


def _formula_text(v, what: str) -> str:
    from .entries import formula

    text = str(v).strip()
    try:
        formula(text)
    except (ValueError, TypeError) as e:
        raise ValueError(f"{what}: {e}") from None
    return text


def _check(name: str, key: str, v: float) -> None:
    if name in SPREAD_ZERO_FAMILIES and key in SPREADS and v == 0:
        return  # does not vary
    if key in _POSITIVE and not v > 0:
        raise ValueError(f"{name}: '{key}' must be > 0 (got {_num(v)}).")
    if (
        name in ("lognormal", "exponential", "gamma", "boxcox", "logstudent")
        and key in ("mean", "median")
        and not v > 0
    ):
        raise ValueError(f"{name}: '{key}' must be > 0 (got {_num(v)}).")
    if name in ("logitnormal", "beta") and key in ("median", "mean") and not 0 < v < 1:
        raise ValueError(f"{name}: '{key}' must be between 0 and 1 (got {_num(v)}).")


def _accepted(name: str) -> str:
    return "; ".join(f"{name}(" + ", ".join(f"{k}=..." for k in c) + ")" for c in _COMBOS[name])


def make_distribution(name: str, kwargs: dict, *, between_units: bool) -> Distribution:
    """A distribution by name (as the text reader finds it), checked for its use."""
    if name not in _COMBOS:
        raise ValueError(f"unknown distribution '{name}'.{nearest(name, _COMBOS)}")
    if between_units and name not in BETWEEN_UNITS:
        raise ValueError(_LATER[name] + ".")
    if not between_units and name not in PRIORS:
        raise ValueError(not_a_prior(name))
    return _make(name, kwargs, formulas=between_units)


def not_a_prior(name: str) -> str:
    """Why a family is not a prior."""
    return (
        f"{name} is a distribution between units, not a prior; priors are "
        + ", ".join(PRIORS[:-1])
        + f" and {PRIORS[-1]}."
    )


def normal(**kwargs) -> Distribution:
    """``normal(mean=, sd=)``, or ``(mean, var)``, ``(mean, cv)``."""
    return _make("normal", kwargs)


def lognormal(**kwargs) -> Distribution:
    """``lognormal(median=, sdlog=)``, or ``(median, cv)``, ``(meanlog, sdlog)``,
    ``(meanlog, cv)``, ``(mean, cv)``, ``(mean, sdlog)``. ``median`` is the typical value
    (NONMEM's THETA, Monolix's _pop); ``mean`` is the arithmetic mean, higher by
    exp(sdlog^2/2)."""
    return _make("lognormal", kwargs)


def exponential(**kwargs) -> Distribution:
    """``exponential(mean=)`` or ``(rate=)``: one number, so the spread is set by the mean
    (CV 100 %)."""
    return _make("exponential", kwargs)


def logitnormal(**kwargs) -> Distribution:
    """``logitnormal(median=, sdlogit=)``: a value in (0, 1), normal on the logit scale."""
    return _make("logitnormal", kwargs)


def weibull(**kwargs) -> Distribution:
    """``weibull(shape=, scale=)``."""
    return _make("weibull", kwargs)


def gamma(**kwargs) -> Distribution:
    """``gamma(shape=, rate=)``, or ``(shape, scale)``, ``(mean, sd)``, ``(mean, var)``,
    ``(mean, cv)``: positive, skewed to the right. ``gamma(mean, cv=1)`` is the exponential;
    as the CV falls it approaches the normal."""
    return _make("gamma", kwargs)


def beta(**kwargs) -> Distribution:
    """``beta(alpha=, beta=)``, or ``(mean, concentration)``, ``(mean, var)``, ``(mean, sd)``:
    a value in (0, 1). ``concentration`` is alpha + beta (larger: less spread)."""
    return _make("beta", kwargs)


def boxcox(**kwargs) -> Distribution:
    """``boxcox(median=, sdlog=, power=)``: a lognormal whose log-scale effect is Box-Cox
    transformed (Petersson et al. 2009, as in NONMEM): ``median * exp(((e^eta)^power - 1) /
    power)`` with ``eta ~ normal(0, sdlog)``. ``power=0`` is the lognormal; a positive power
    skews further to the right, a negative one to the left. ``median`` stays the median."""
    return _make("boxcox", kwargs)


def student(**kwargs) -> Distribution:
    """``student(mean=, sd=, df=)``: a Student-t with ``df`` degrees of freedom, centred at
    ``mean``, ``sd`` its scale (the SD of the normal it approaches as ``df`` grows; its own
    SD is ``sd * sqrt(df / (df - 2))``). Heavier tails than the normal: a few units far from
    the rest pull the population values less."""
    return _make("student", kwargs)


def logstudent(**kwargs) -> Distribution:
    """``logstudent(median=, sdlog=, df=)``: positive, a Student-t on the log scale (the
    lognormal with heavier tails); ``sdlog`` is the t's scale on the log scale."""
    return _make("logstudent", kwargs)


def uniform(**kwargs) -> Distribution:
    """``uniform(lower=, upper=)``, a prior."""
    d = _make("uniform", kwargs, formulas=False)
    lo, hi = (v.value if isinstance(v, Fixed) else v for _, v in d.args)
    if not lo < hi:
        raise ValueError(f"uniform: 'lower' must be below 'upper' (got {_num(lo)}, {_num(hi)}).")
    return d


# ----------------------------------------------------------------------------- residual error
_ERRORS: dict[str, tuple[str, ...]] = {
    # model: names of its quantities (after the observable: conc.additive, ...)
    "additive": ("additive",),
    "proportional": ("proportional",),
    "combined": ("additive", "proportional"),
    "combined1": ("additive", "proportional"),
    "power": ("proportional", "exponent"),
}
ERROR_FORMS = {
    "additive": "sd = a",
    "proportional": "sd = b*f",
    "combined": "sd = sqrt(a^2 + (b*f)^2)",
    "combined1": "sd = a + b*f",
    "power": "sd = b*f^k",
}


@dataclass(frozen=True)
class ErrorModel:
    """A residual error model with its starts (or fixed values), e.g. ``additive(0.7)``. An
    argument may also name a quantity declared by estimate or fix (``additive("s_shared")``),
    so links that name it share one value."""

    name: str
    args: tuple[float | Fixed | str, ...]

    def __str__(self) -> str:
        return f"{self.name}(" + ", ".join(_arg_text(v) for v in self.args) + ")"

    def __repr__(self) -> str:
        return f"tf.{self}"

    @property
    def quantities(self) -> tuple[str, ...]:
        return _ERRORS[self.name]


def make_error(name: str, args: list) -> ErrorModel:
    if name not in _ERRORS:
        raise ValueError(
            f"unknown error model '{name}'.{nearest(name, _ERRORS)} Error models: "
            "additive(a), proportional(b), combined(a, b), combined1(a, b), power(b, k)."
        )
    need = _ERRORS[name]
    if len(args) != len(need):
        sig = {"additive": "a", "proportional": "b", "combined": "a, b", "combined1": "a, b",
               "power": "b, k"}[name]  # fmt: skip
        raise TypeError(f"{name}({sig}) takes {len(need)} number(s), got {len(args)}.")
    out = []
    for q, v in zip(need, args, strict=True):
        if isinstance(v, str):  # a quantity declared by estimate or fix, shared by name
            if not v.isidentifier():
                raise ValueError(
                    f"{name}: an argument is a number, fix(number) or the name of an estimated "
                    f"or fixed quantity (e.g. {name}(s_shared)), got {v!r}."
                )
            out.append(v)
            continue
        num = v.value if isinstance(v, Fixed) else _as_float(v, name)
        if q != "exponent" and not num > 0:
            raise ValueError(f"{name}: the {q} part must be > 0 (got {_num(num)}).")
        out.append(v if isinstance(v, Fixed) else num)
    return ErrorModel(name, tuple(out))


def additive(a) -> ErrorModel:
    """Additive residual error: the SD is ``a`` whatever the prediction. ``a`` is a start, a
    ``fix(value)``, or the name of an estimated or fixed quantity, shared by every link that
    names it: ``tf.additive("s_shared")`` with ``p.estimate("s_shared", 0.1)``."""
    return make_error("additive", [a])


def proportional(b) -> ErrorModel:
    """Proportional residual error: the SD is ``b`` times the prediction."""
    return make_error("proportional", [b])


def combined(a, b) -> ErrorModel:
    """Combined residual error: SD = sqrt(a^2 + (b*prediction)^2) (variances add, as
    NONMEM's ``Y = F + F*EPS(1) + EPS(2)``)."""
    return make_error("combined", [a, b])


def combined1(a, b) -> ErrorModel:
    """Combined residual error with the SDs added: SD = a + b*prediction (Monolix's
    ``combined1``, its default; ``combined`` is Monolix's ``combined2``)."""
    return make_error("combined1", [a, b])


def power(b, k) -> ErrorModel:
    """Power residual error: SD = b * prediction^k (k = 1 is proportional)."""
    return make_error("power", [b, k])


# ----------------------------------------------------------------------------- normal scores
def quantile(name: str, args: dict, z, shift=None):
    """A unit's value from its normal score ``z`` (standard normal between units): the
    distribution's quantile function at Phi(z) (gamma, beta and Student-t: ``special``, with
    exact derivatives by the score and the shapes). ``args`` maps each keyword to a value (a
    JAX array, one per unit or one for all). ``shift``: an occasion's effect, added on the
    scale where the family is normal (normal, lognormal, logitnormal, boxcox only)."""
    import jax.numpy as jnp
    from jax.scipy.special import logit
    from jax.scipy.stats import norm

    a = args
    if name == "normal":
        mean = a["mean"]
        sd = a["sd"] if "sd" in a else jnp.sqrt(a["var"]) if "var" in a else a["cv"] * jnp.abs(mean)
        return mean + sd * z + (0.0 if shift is None else shift)
    if name == "lognormal":
        if "sdlog" in a:
            sdlog = a["sdlog"]
        else:
            sdlog = jnp.sqrt(jnp.log1p(a["cv"] ** 2))
        if "median" in a:
            log_median = jnp.log(a["median"])
        elif "meanlog" in a:
            log_median = a["meanlog"]
        else:  # the arithmetic mean
            log_median = jnp.log(a["mean"]) - 0.5 * sdlog**2
        return jnp.exp(log_median + sdlog * z + (0.0 if shift is None else shift))
    if name == "exponential":
        mean = a["mean"] if "mean" in a else 1.0 / a["rate"]
        return -mean * norm.logcdf(-z)  # -mean log(1 - Phi(z))
    if name == "logitnormal":
        eta = logit(a["median"]) + a["sdlogit"] * z + (0.0 if shift is None else shift)
        return 1.0 / (1.0 + jnp.exp(-eta))
    if name == "weibull":
        return a["scale"] * (-norm.logcdf(-z)) ** (1.0 / a["shape"])
    from . import special

    if name == "gamma":
        shape, rate = gamma_shape_rate(a)
        return special.gamma_quantile(z, shape) / rate
    if name == "beta":
        al, be = beta_shapes(a)
        return special.beta_quantile(z, al, be)
    if name == "boxcox":
        eta = a["sdlog"] * z + (0.0 if shift is None else shift)
        return a["median"] * jnp.exp(boxcox_effect(eta, a["power"]))
    if name == "student":
        return a["mean"] + a["sd"] * special.student_quantile(z, a["df"])
    if name == "logstudent":
        return a["median"] * jnp.exp(a["sdlog"] * special.student_quantile(z, a["df"]))
    raise ValueError(f"{name} between units is not available.")  # pragma: no cover


def boxcox_effect(eta, power):
    """``((e^eta)^power - 1) / power``, ``eta`` at power 0, smooth through 0 (near 0 the
    series eta + power eta^2/2 + power^2 eta^3/6 keeps the derivatives in the power)."""
    import jax.numpy as jnp

    small = jnp.abs(power * eta) < 1e-5
    safe = jnp.where(small, 1.0, power)
    u = power * eta
    series = eta * (1.0 + u / 2.0 + u * u / 6.0)
    return jnp.where(small, series, jnp.expm1(safe * eta) / safe)


def gamma_shape_rate(a: dict):
    """A gamma's shape and rate from any of its keyword pairs (numbers or JAX arrays)."""
    if "shape" in a:
        return a["shape"], (a["rate"] if "rate" in a else 1.0 / a["scale"])
    mean = a["mean"]
    if "cv" in a:
        shape = 1.0 / a["cv"] ** 2
    else:
        var = a["var"] if "var" in a else a["sd"] ** 2
        shape = mean**2 / var
    return shape, shape / mean


def beta_shapes(a: dict):
    """A beta's alpha and beta from any of its keyword pairs (numbers or JAX arrays)."""
    if "alpha" in a:
        return a["alpha"], a["beta"]
    m = a["mean"]
    if "concentration" in a:
        c = a["concentration"]
    else:
        var = a["var"] if "var" in a else a["sd"] ** 2
        c = m * (1.0 - m) / var - 1.0
    return m * c, (1.0 - m) * c


def spreads(name: str, args: dict) -> dict:
    """The other usual ways of stating a distribution's spread, from its arguments (numbers):
    for a lognormal, sdlog, CV and the variance on the log scale (NONMEM's OMEGA)."""
    a = args
    occ = next((k for k in a if level_of(k) is not None), None)
    if occ is not None:  # the spreads between occasions and groups in the same ways
        base, _, level = occ.partition("_")
        rest = {k: v for k, v in a.items() if k != occ}
        both = spreads(name, rest)
        other = {k: v for k, v in rest.items() if k not in SPREADS and level_of(k) is None}
        within = spreads(name, {**other, base: a[occ]})
        return {**both, **{f"{k}_{level}": v for k, v in within.items()}}
    if name == "lognormal":
        sdlog = a["sdlog"] if "sdlog" in a else math.sqrt(math.log1p(a["cv"] ** 2))
        return {"sdlog": sdlog, "cv": math.sqrt(math.expm1(sdlog**2)), "var": sdlog**2}
    if name == "normal":
        sd = a["sd"] if "sd" in a else math.sqrt(a["var"]) if "var" in a else None
        return {"sd": sd, "var": sd**2} if sd is not None else {}
    if name == "logitnormal":
        return {"sdlogit": a["sdlogit"], "var": a["sdlogit"] ** 2}
    if name == "boxcox":
        return {"sdlog": a["sdlog"], "var": a["sdlog"] ** 2}
    if name == "gamma":
        shape, rate = gamma_shape_rate(a)
        return {"shape": shape, "cv": 1 / math.sqrt(shape), "sd": math.sqrt(shape) / rate}
    if name == "beta":
        al, be = beta_shapes(a)
        c = al + be
        m = al / c
        return {"concentration": c, "sd": math.sqrt(m * (1 - m) / (c + 1))}
    return {}
