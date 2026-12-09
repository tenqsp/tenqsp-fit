# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""Quantile functions of the gamma, beta and Student-t distributions at a normal score, with
derivatives of every order by the score and by the shapes.

A unit's value of a parameter that varies between units is ``T(z)``, the distribution's
quantile at ``Phi(z)`` (``distributions.quantile``). JAX has the regularized incomplete gamma
and beta functions but neither their inverses nor their derivatives by the shapes (and no
second derivatives at all by the gamma's shape), and the fits differentiate ``T`` twice
(``method laplace``: the curvature by the scores and its derivative by the estimates).

**The distribution functions** are written here in plain JAX, so that JAX differentiates
them to any order: the gamma's lower tail ``P`` by its power series, summed in log space over
a fixed number of terms (``N_TERMS``), its far upper tail by Legendre's continued fraction;
the beta's by its continued fraction (with the symmetry ``I_x(a, b) = 1 - I_{1-x}(b, a)``
where it would converge slowly); the Student-t's from the beta, and near 0 by its series.
Each continued fraction is evaluated from a fixed depth up.

**The quantile** solves ``log P(y) = log Phi(z)`` (``z < 0``) or ``log Q(y) = log Phi(-z)``
(``z >= 0``) by Newton's method on a scale where the solution is unbounded (``y = log x``
for the gamma, ``logit x`` for the beta, ``asinh t`` for the Student-t), with the iterations
outside differentiation (a while loop: a few iterations from a good start). Its derivative
is the implicit function theorem on that equation (``custom_jvp``):
``dy = (d log Phi(z) - d_theta log P . dtheta) / d_y log P``, every term a derivative of the
plain functions above, so the rule is itself differentiable and the second derivatives are
exact too.

Accuracy: to about 1e-11 relative for gamma and beta shapes from 0.05 to 1000 and Student-t
degrees of freedom from 0.7 to 1000, at scores up to 8 (the tests check against SciPy).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.scipy.special import gammaln, log_ndtr, logsumexp

__all__ = ["beta_quantile", "gamma_quantile", "student_quantile"]

N_TERMS = 1024  # terms of the gamma's power series
N_CF = 200  # depth of the gamma's continued fraction
N_CF_BETA = 400  # depth of the beta's
N_NEWTON = 60  # Newton iterations of a quantile (each step at most MAX_STEP on its scale)
MAX_STEP = 2.0
_TINY = 1e-300


def betaln(a, b):
    """log B(a, b) from log-gammas (JAX's betaln is off by up to 1e-8, e.g. at (20, 30))."""
    return gammaln(a) + gammaln(b) - gammaln(a + b)


def _log1mexp(lp):
    """log(1 - exp(lp)) for lp <= 0, accurate at both ends."""
    lp = jnp.minimum(lp, -_TINY)
    return jnp.where(lp > -0.6931471805599453, jnp.log(-jnp.expm1(lp)), jnp.log1p(-jnp.exp(lp)))


# ----------------------------------------------------------------------------- gamma
def _gamma_logp(x, a):
    """log P(a, x), the lower regularized incomplete gamma, by its series
    P = x^a e^-x / Gamma(a + 1) * sum_k x^k / ((a+1)...(a+k))."""
    j = jnp.arange(1, N_TERMS + 1, dtype=x.dtype)
    lx = jnp.log(x)
    steps = lx[..., None] - jnp.log(a[..., None] + j)
    terms = jnp.concatenate([jnp.zeros_like(lx)[..., None], jnp.cumsum(steps, axis=-1)], -1)
    return a * lx - x - gammaln(a + 1.0) + logsumexp(terms, axis=-1)


def _gamma_logq_cf(x, a):
    """log Q(a, x), the upper tail, by Legendre's continued fraction (evaluated from depth
    N_CF up): Q = x^a e^-x / Gamma(a) / (x + 1 - a - 1(1-a)/(x + 3 - a - 2(2-a)/(...)))."""

    def back(k, f):
        i = N_CF - k
        return i * (i - a) / (x + 2.0 * i + 1.0 - a - f)

    f = jax.lax.fori_loop(0, N_CF, back, jnp.zeros_like(x))
    return a * jnp.log(x) - x - gammaln(a) - jnp.log(x + 1.0 - a - f)


def _gamma_tails(y, a):
    """(log P, log Q, log density) of the unit gamma at x = e^y, the density by y. Far in
    the upper tail (x past a + 1 + 4 sqrt(a)) Q comes from the continued fraction, where
    1 - P would have lost its digits."""
    x = jnp.exp(y)
    upper = x > a + 1.0 + 4.0 * jnp.sqrt(a)
    xl = jnp.where(upper, a, x)  # each branch at a harmless point where it is not used
    xu = jnp.where(upper, x, a + 1.0 + 5.0 * jnp.sqrt(a))
    lp_series = jnp.minimum(_gamma_logp(xl, a), 0.0)
    lq_cf = jnp.minimum(_gamma_logq_cf(xu, a), 0.0)
    lp = jnp.where(upper, _log1mexp(lq_cf), lp_series)
    lq = jnp.where(upper, lq_cf, _log1mexp(lp_series))
    ld = a * y - x - gammaln(a)  # x f(x)
    return lp, lq, ld


def _gamma_start(z, a):
    """Wilson-Hilferty, or for small shapes the lower-tail limit P ~ x^a / Gamma(a + 1)."""
    c = 1.0 - 1.0 / (9.0 * a) + z / (3.0 * jnp.sqrt(a))
    wh = jnp.log(a) + 3.0 * jnp.log(jnp.maximum(c, 1e-3))
    small = (log_ndtr(z) + gammaln(a + 1.0)) / a
    return jnp.where(c > 0.2, wh, jnp.minimum(small, wh))


# ----------------------------------------------------------------------------- beta
def _beta_cf(x, x1, a, b):
    """log I_x(a, b) by its continued fraction (Numerical Recipes' betacf, evaluated from
    depth N_CF_BETA up), I = x^a (1-x)^b / (a B(a, b)) / (1 + d1/(1 + d2/(1 + ...))) with
    d_{2m+1} = -(a+m)(a+b+m) x / ((a+2m)(a+2m+1)), d_{2m} = m(b-m) x / ((a+2m-1)(a+2m)):
    fast where x < (a+1)/(a+b+2). ``x1`` is 1 - x, given separately."""

    def back(k, f):
        i = N_CF_BETA - k  # the coefficient d_i, from the deepest up
        m = jnp.floor(i / 2.0)
        odd = (i % 2) == 1
        d_odd = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))
        d_even = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m))
        return jnp.where(odd, d_odd, d_even) / (1.0 + f)

    f = jax.lax.fori_loop(0, N_CF_BETA, back, jnp.zeros_like(x))
    return a * jnp.log(x) + b * jnp.log(x1) - jnp.log(a) - betaln(a, b) - jnp.log1p(f)


def _beta_logs(x, x1, a, b):
    """(log I_x(a, b), log (1 - I_x(a, b))) with x1 = 1 - x given separately (accurate where
    x is near 1): the continued fraction on x below (a+1)/(a+b+2), else on 1 - x with the
    shapes swapped; the other tail as the complement (neither tail is small there)."""
    lower = x < (a + 1.0) / (a + b + 2.0)
    mid = (a + 1.0) / (a + b + 2.0)
    xs = jnp.where(lower, x, 0.5 * mid)  # each branch at a harmless point where unused
    xs1 = jnp.where(lower, x1, 1.0 - 0.5 * mid)
    ys = jnp.where(lower, 1.0 - 0.5 * (1.0 - mid), x)
    ys1 = jnp.where(lower, 0.5 * (1.0 - mid), x1)
    direct = jnp.minimum(_beta_cf(xs, xs1, a, b), 0.0)
    swapped = jnp.minimum(_beta_cf(ys1, ys, b, a), 0.0)
    lp = jnp.where(lower, direct, _log1mexp(swapped))
    lq = jnp.where(lower, _log1mexp(direct), swapped)
    return lp, lq


def _beta_tails(y, a, b):
    """(log P, log Q, log density by y) of the beta at x = logistic(y)."""
    x = jax.nn.sigmoid(y)
    x1 = jax.nn.sigmoid(-y)
    lp, lq = _beta_logs(x, x1, a, b)
    ld = a * jnp.log(x) + b * jnp.log(x1) - betaln(a, b)  # x (1 - x) f(x)
    return lp, lq, ld


def _beta_start(z, a, b):
    """The normal approximation on the logit scale (mean and variance of logit x)."""
    m = jax.scipy.special.digamma(a) - jax.scipy.special.digamma(b)
    s = jnp.sqrt(jax.scipy.special.polygamma(1, a) + jax.scipy.special.polygamma(1, b))
    return m + s * z


# ----------------------------------------------------------------------------- Student-t
N_SMALL_T = 80  # terms of the series of the Student-t near 0


def _student_tails(y, nu):
    """(log P, log Q, log density by y) of the Student-t with nu degrees of freedom at
    t = sinh(y). Away from 0 from the beta, P(t < 0) = I_{nu/(nu+t^2)}(nu/2, 1/2) / 2; near
    0 (t^2 below min(1, nu/2)), where that form has a log |t|, from the series
    P = 1/2 + t f(0) 2F1(1/2, (nu+1)/2; 3/2; -t^2/nu)."""
    t = jnp.sinh(y)
    t2 = t * t
    s2 = jnp.minimum(1.0, 0.5 * nu)
    small = t2 < s2
    # near 0: the hypergeometric series in w = -t^2/nu, term by term (smooth at t = 0)
    ts = jnp.where(small, t, 0.0)
    w = -ts * ts / nu

    def term(k, c):
        tn, acc = c
        n = k + 1.0
        tn = tn * (n - 0.5) * (0.5 * (nu + 1.0) + n - 1.0) / ((n + 0.5) * n) * w
        return tn, acc + tn

    _, hyp = jax.lax.fori_loop(0, N_SMALL_T, term, (jnp.ones_like(t), jnp.ones_like(t)))
    f0 = jnp.exp(gammaln(0.5 * (nu + 1.0)) - gammaln(0.5 * nu) - 0.5 * jnp.log(nu * jnp.pi))
    half = ts * f0 * hyp  # P - 1/2
    lp_small = jnp.log(0.5 + half)
    lq_small = jnp.log(0.5 - half)
    # away from 0: the tail beyond |t| from the beta
    tb2 = jnp.where(small, 4.0 * s2, t2)
    x = nu / (nu + tb2)
    x1 = tb2 / (nu + tb2)
    lt, lrest = _beta_logs(x, x1, 0.5 * nu, jnp.full_like(nu, 0.5))
    tail = lt - jnp.log(2.0)
    body = jnp.logaddexp(jnp.log(0.5), lrest - jnp.log(2.0))
    lp = jnp.where(small, lp_small, jnp.where(t < 0, tail, body))
    lq = jnp.where(small, lq_small, jnp.where(t < 0, body, tail))
    ld = (
        jnp.log(f0) - 0.5 * (nu + 1.0) * jnp.log1p(t2 / nu) + jnp.log(jnp.cosh(y))  # dt/dy
    )
    return lp, lq, ld


def _student_start(z, nu):
    """Cornish-Fisher in 1/nu, its correction capped for small nu, on the asinh scale."""
    z3 = z**3
    return jnp.arcsinh(z + jnp.clip((z3 + z) / (4.0 * nu), -20.0, 20.0))


# ----------------------------------------------------------------------------- the quantile
def _make_quantile(tails, start):
    """The quantile on scale y at score z of a family with shapes ``theta``: Newton's method
    on the tail the score points to, differentiated by the implicit function theorem."""

    def solve(z, *theta):
        lpz, lqz = log_ndtr(z), log_ndtr(-z)
        low = z < 0

        def step(c):
            k, y, _ = c
            lp, lq, ld = tails(y, *theta)
            r = jnp.where(low, lp - lpz, lq - lqz)
            slope = jnp.where(low, jnp.exp(ld - lp), -jnp.exp(ld - lq))
            dy = jnp.clip(r / slope, -MAX_STEP, MAX_STEP)
            dy = jnp.where(jnp.isfinite(dy), dy, 0.0)
            return k + 1, y - dy, jnp.max(jnp.abs(dy))

        def going(c):
            k, _, big = c
            return (k < N_NEWTON) & (big > 1e-13)

        y0 = start(z, *theta)
        return jax.lax.while_loop(going, step, (0, y0, jnp.inf))[1]

    @jax.custom_jvp
    def q(z, *theta):
        return solve(z, *theta)

    @q.defjvp
    def q_jvp(primals, tangents):
        z, *theta = primals
        dz, *dtheta = tangents
        y = q(z, *theta)
        low = z < 0

        def logs(yy, *th):
            lp, lq, _ = tails(yy, *th)
            return jnp.where(low, lp, lq)

        # d log(tail)/d theta along dtheta, and d log(tail)/dy
        _, dth = jax.jvp(lambda *th: logs(y, *th), tuple(theta), tuple(dtheta))
        _, _, ld = tails(y, *theta)
        lp, lq, _ = tails(y, *theta)
        slope = jnp.where(low, jnp.exp(ld - lp), -jnp.exp(ld - lq))
        # d log Phi(z) (lower) or d log Phi(-z) (upper)
        mills_lo = jnp.exp(-0.5 * z * z - 0.5 * jnp.log(2 * jnp.pi) - log_ndtr(z))
        mills_hi = -jnp.exp(-0.5 * z * z - 0.5 * jnp.log(2 * jnp.pi) - log_ndtr(-z))
        dlog_phi = jnp.where(low, mills_lo, mills_hi) * dz
        return y, (dlog_phi - dth) / slope

    return q


_gamma_q = _make_quantile(_gamma_tails, _gamma_start)
_beta_q = _make_quantile(_beta_tails, _beta_start)
_student_q = _make_quantile(_student_tails, _student_start)


def _bcast(*xs):
    xs = [jnp.asarray(x, dtype=jnp.result_type(float)) for x in xs]
    return jnp.broadcast_arrays(*xs)


def gamma_quantile(z, shape):
    """The unit-rate gamma's quantile at Phi(z) (divide by the rate)."""
    z, shape = _bcast(z, shape)
    return jnp.exp(_gamma_q(z, shape))


def beta_quantile(z, alpha, beta):
    """The beta's quantile at Phi(z)."""
    z, alpha, beta = _bcast(z, alpha, beta)
    return jax.nn.sigmoid(_beta_q(z, alpha, beta))


def student_quantile(z, df):
    """The standard Student-t's quantile at Phi(z) (``df`` degrees of freedom)."""
    z, df = _bcast(z, df)
    return jnp.sinh(_student_q(z, df))
