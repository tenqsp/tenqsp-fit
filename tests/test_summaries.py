# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""Named predictions: ``predict`` lines, ``tf.summary``, ``result.predict(summaries=)``."""

import math

import numpy as np
import pandas as pd
import pytest
import tenqsp as tq

import tenqsp_fit as tf
from tenqsp_fit.errors import FitTextError, ProblemError
from tenqsp_fit.summaries import PROFILE

IV = tq.Model.from_text("""
model iv
param k = 0.2, V = 10
d_t(A) = -k*A
observable C = A/V
""")
TIMES = (0.5, 1, 2, 4, 8, 12, 24)


def _data(dose=100.0, k=0.2, V=10.0, seed=0):
    rng = np.random.default_rng(seed)
    rows = [dict(ID=1, TIME=0.0, DV=0.0, EVID=1, AMT=dose)]
    rows += [dict(ID=1, TIME=t, DV=dose / V * math.exp(-k * t) * (1 + 0.05 * rng.normal()),
                  EVID=0, AMT=0.0) for t in TIMES]  # fmt: skip
    return pd.DataFrame(rows)


FIT = """fit iv
unit ID
doses into A
observe C = DV
estimate k = 0.3
estimate V = 8
error C ~ proportional(0.1)
predict cmax = max(C) from 0 to 24 with dose 100
predict auc24 = auc(C) from 0 to 24 with dose 100
predict c12 = at(C, 12) with dose 100
predict below1 = time_below(C, 1) from 0 to 24 with dose 100
predict ratio = max(C) / at(C, 12) with dose 100
method optimize
options progress=none checks=quick
"""


def _problem(text=FIT):
    p = tf.Problem.from_text(text, model=IV)
    p.data(_data())
    return p


@pytest.fixture(scope="module")
def fitted():
    return tf.fit(_problem())


def test_the_values_are_the_curves_values(fitted):
    """At the estimates (the first draw), each named prediction is its closed form."""
    s = fitted.predict(summaries=True, n=20)
    k, V = fitted.estimates["k"], fitted.estimates["V"]
    c0 = 100 / V
    first = s.draws.iloc[0]
    assert first["cmax"] == pytest.approx(c0, rel=1e-5)
    assert first["auc24"] == pytest.approx(c0 / k * (1 - math.exp(-24 * k)), rel=1e-4)
    assert first["c12"] == pytest.approx(c0 * math.exp(-12 * k), rel=1e-5)
    assert first["below1"] == pytest.approx(24 - math.log(c0) / k, rel=1e-4)
    assert first["ratio"] == pytest.approx(math.exp(12 * k), rel=1e-5)
    assert list(s.table.name) == ["cmax", "auc24", "c12", "below1", "ratio"]
    assert s.kind.startswith("approximate")


def test_the_data_narrow_the_priors(fitted):
    s = fitted.predict(summaries=["cmax", "c12"], n=100)
    t = s.table.set_index("name")
    assert (t["contraction"] > 0.5).all() and (t["contraction"] <= 1).all()
    assert (t["prior 2.5 %"] < t["2.5 %"]).all() and (t["prior 97.5 %"] > t["97.5 %"]).all()
    assert "contraction" in str(s)


def test_from_the_priors():
    s = tf.prior_predictive(_problem(), summaries=["cmax"], n=50)
    assert s.kind == "prior" and s.draws.shape == (50, 1)
    assert s.table["2.5 %"][0] < s.table["97.5 %"][0]


def test_confidence_bounds_along_the_profiles(fitted):
    b = fitted.predict(summaries=["cmax", "c12"], bounds="profile")
    assert b.kind == PROFILE and b.draws is None
    t = b.table.set_index("name")
    assert {"median", "2.5 %"}.isdisjoint(t.columns)  # bounds, not quantiles
    assert (t["lower"] < t["estimate"]).all() and (t["estimate"] < t["upper"]).all()
    assert set(fitted._profiles) == {"k", "V"}  # profiled on demand
    assert "bounds, not quantiles" in str(b)


def test_the_text_round_trips_and_python_agrees():
    p = _problem()
    again = tf.Problem.from_text(p.to_text(), model=IV)
    again.data(_data())
    assert again == p
    q = tf.Problem.from_text(FIT.split("predict")[0] + "method optimize\n", model=IV)
    q.predict("cmax", "max(C)", times=(0, 24), dose=100)
    assert "predict cmax = max(C) from 0 to 24 with dose 100" in q.to_text()


def test_a_tf_summary_with_its_own_regimen(fitted):
    two = tq.bolus("A", 100.0, times=[0, 12])
    s = fitted.predict(summaries=[tf.summary("peak2", "max(C)", times=(12, 24), regimen=two)],
                       n=10)  # fmt: skip
    k, V = fitted.estimates["k"], fitted.estimates["V"]
    assert s.draws.iloc[0]["peak2"] == pytest.approx(100 / V * (1 + math.exp(-12 * k)), rel=1e-5)


def test_mistakes_are_named():
    for line, message in (
        ("predict x = C from 0 to 24", "stands alone"),
        ("predict x = min(C, 2)", "write min"),
        ("predict x = median(C)", "cannot read"),
        ("predict x = max(C) from 24 to 0", "ends"),
        ("predict 2x = max(C)", "one word"),
    ):
        with pytest.raises(FitTextError, match=message):
            tf.Problem.from_text(FIT.replace("method optimize", line + "\nmethod optimize"),
                                 model=IV)  # fmt: skip
    p = tf.Problem.from_text(FIT.replace("method optimize", "predict y = max(Cp)\nmethod "
                                         "optimize"), model=IV)  # fmt: skip
    p.data(_data())
    with pytest.raises(ProblemError, match="'Cp' is not an observable"):
        p.check()
    p = tf.Problem.from_text(FIT.replace(" with dose 100", ""), model=IV)
    p.data(_data())
    with pytest.raises(ValueError, match="the doses come from the data"):
        tf.prior_predictive(p, summaries=["cmax"], n=5)
    with pytest.raises(ValueError, match="no predict line named 'cmx'"):
        tf.prior_predictive(_problem(), summaries=["cmx"], n=5)


def test_the_passport_lists_them():
    fitted = tf.fit(_problem())
    fitted.predict(summaries=["cmax"], n=20)
    lines = dict(fitted.passport().sections)["Named predictions"]
    assert any(line.startswith("cmax = max(C)") for line in lines)
    assert any(line.startswith("predict auc24") and "not computed" in line for line in lines)
