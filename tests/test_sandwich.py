# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""The sandwich covariance (``options se=sandwich``): ``H^-1 S H^-1``, S the sum of the outer
products of each unit's gradient of its term of -2LL. Oracle: the linear model of
test_laplace, where the Laplace approximation is exact, so each unit's term of -2LL is its
measurements' normal log-density (differentiated by central differences); NONMEM's default
``$COV`` on validation/occasions (slow)."""

import numpy as np
import pandas as pd
import pytest
from test_laplace import as_oracle, exact_m2ll, lin_problem, lin_table

import tenqsp_fit as tf
from tenqsp_fit.errors import ProblemError
from tenqsp_fit.optimize import to_u, to_x


def _exact_unit_gradients(obj, u, df, h=1e-5):
    """Each unit's gradient of its exact term of -2LL by u (estimation scale)."""
    units = [d for _, d in df.groupby("ID")]
    E = np.eye(len(u))

    def per_unit(w):
        v = as_oracle(obj, np.asarray(to_x(w, obj.scales)))
        return np.array([exact_m2ll(v, d) for d in units])

    return np.stack([(per_unit(u + h * E[i]) - per_unit(u - h * E[i])) / (2 * h)
                     for i in range(len(u))], axis=1)  # fmt: skip


@pytest.mark.parametrize("quadratic", [True, False])
def test_each_units_gradient_is_its_term_of_m2ll(tmp_path, quadratic):
    p = lin_problem(tmp_path, options="backend=jax" if quadratic else "")
    obj = tf.objective(p)
    obj._quadratic = quadratic
    u = to_u(np.array([10.5, 1.8, 1.2, 0.6, 0.31, 0.3, 0.35]), obj.scales)
    _, Z, g, _ = obj.evaluate(u)
    G = obj.unit_gradients(u, Z)
    assert G.shape == (8, len(u))
    np.testing.assert_allclose(G.sum(axis=0), g, rtol=1e-8, atol=1e-8)  # the total's parts
    np.testing.assert_allclose(G, _exact_unit_gradients(obj, u, lin_table()), rtol=1e-4,
                               atol=1e-5)  # fmt: skip


def test_the_sandwich_against_the_exact_likelihood(tmp_path):
    r = tf.fit(lin_problem(tmp_path, correlate=False, options="se=sandwich"))
    obj = r.objective
    u = to_u(np.asarray(r.x, float), obj.scales)
    df = lin_table()
    G = _exact_unit_gradients(obj, u, df)
    h, E = 1e-4, np.eye(len(u))

    def total(w):
        return exact_m2ll(as_oracle(obj, np.asarray(to_x(w, obj.scales))), df)

    H = np.array([[(total(u + h * (E[i] + E[j])) - total(u + h * (E[i] - E[j]))
                    - total(u - h * (E[i] - E[j])) + total(u - h * (E[i] + E[j]))) / (4 * h * h)
                   for j in range(len(u))] for i in range(len(u))])  # fmt: skip
    Hinv = np.linalg.inv(0.5 * (H + H.T))
    sandwich = Hinv @ G.T @ G @ Hinv
    np.testing.assert_allclose(r.cov_u, sandwich, rtol=2e-3, atol=1e-8)
    assert "sandwich" in str(r)
    hessian = tf.fit(lin_problem(tmp_path, correlate=False))
    np.testing.assert_allclose(hessian.cov_u, 2 * Hinv, rtol=2e-3, atol=1e-8)
    assert not np.allclose(r.cov_u, hessian.cov_u, rtol=0.05)  # they differ here


def test_the_option_is_checked(tmp_path):
    with pytest.raises(ValueError, match="se is 'hessian' or 'sandwich'"):
        lin_problem(tmp_path, options="se=robust")
    p = lin_problem(tmp_path, options="se=sandwich")
    assert "se=sandwich" in p.to_text()
    p._method = None  # the same problem, method nuts
    p.method("nuts")
    with pytest.raises(ProblemError, match="se=sandwich: for method laplace or saem"):
        p.check()


@pytest.mark.slow
@pytest.mark.timeout(1800)
def test_foce_i_sandwich_agrees_with_nonmem():
    """FOCE-I with se=sandwich on validation/occasions against NONMEM's default $COV: every
    standard error within 1 % (the spreads' through the delta method, var -> sdlog)."""
    from test_occasions import FIT, HERE, _problem

    ref = pd.read_csv(HERE / "reference_nonmem.csv").set_index("quantity")
    se_s = ref["se_sandwich"]
    p = _problem(FIT.replace(" checks=quick", " se=sandwich"),
                 data=pd.read_csv(HERE / "iov.csv"))  # fmt: skip
    t = tf.fit(p).table().set_index("quantity")
    for q in ("ka.median", "CL.median", "V.median"):
        assert t.SE[q] == pytest.approx(se_s[q], rel=0.01)
    for q, k in [("ka.sdlog", "ka.var"), ("CL.sdlog", "CL.var"), ("V.sdlog", "V.var"),
                 ("CL.sdlog_occasion", "CL.var_occasion"),
                 ("Cp.proportional", "Cp.var")]:  # fmt: skip
        assert t.SE[q] == pytest.approx(se_s[k] / (2 * np.sqrt(ref.estimate[k])), rel=0.01)


@pytest.mark.slow
@pytest.mark.timeout(3600)
def test_saem_sandwich_agrees_with_nonmem():
    """SAEM with se=sandwich (H by Louis' formula, the units' scores from the same importance
    draws) on validation/occasions against NONMEM's default $COV after FOCE-I: within 10 %
    (seen within 3 %; SAEM's estimates differ a little from FOCE-I's)."""
    from test_occasions import FIT, HERE, _problem

    ref = pd.read_csv(HERE / "reference_nonmem.csv").set_index("quantity")
    se_s = ref["se_sandwich"]
    text = FIT.replace("method laplace", "method saem replicates=1")
    p = _problem(text.replace(" checks=quick", " checks=quick se=sandwich"),
                 data=pd.read_csv(HERE / "iov.csv"))  # fmt: skip
    r = tf.fit(p)
    assert "sandwich" in str(r)
    t = r.table().set_index("quantity")
    for q in ("ka.median", "CL.median", "V.median"):
        assert t.SE[q] == pytest.approx(se_s[q], rel=0.1)
    for q, k in [("ka.sdlog", "ka.var"), ("CL.sdlog", "CL.var"), ("V.sdlog", "V.var"),
                 ("CL.sdlog_occasion", "CL.var_occasion"),
                 ("Cp.proportional", "Cp.var")]:  # fmt: skip
        assert t.SE[q] == pytest.approx(se_s[k] / (2 * np.sqrt(ref.estimate[k])), rel=0.1)
