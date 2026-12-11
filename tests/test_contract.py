# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""The likelihood contract: each observed output's sampling unit, dependence, likelihood and
effective sample size, and the whole problem's line in the passport. Oracles: the counts of
the data tables (rows measured, censored, left out by ignore) and the problem as written."""

import numpy as np
import pytest
from test_laplace import lin_problem
from test_likelihood import PK, TIGHT, m3_problem, make, table
from test_occasions import _problem as occasions_problem

import tenqsp_fit as tf
from tenqsp_fit.contract import METHODS


@pytest.fixture
def data_file(tmp_path):
    f = tmp_path / "pk.csv"
    table().to_csv(f, index=False)
    return f


EST = "estimate ka = 1.4, CL = 0.05, ke = 0.07\n"


def test_a_pooled_link(data_file):
    c = make(data_file, "observe conc = DV\n" + EST + "error conc ~ additive(0.3)")
    lc = c.likelihood_contract()
    (d,) = lc.links
    assert d["link"] == "conc = DV" and d["sampling unit"].startswith("observation")
    assert d["measurements"] == 18 and d["units"] == 3 and d["censored"] == 0
    assert d["effective sample size"] == "18 measurements in 3 units"
    assert d["dependence"] == "residuals independent"
    assert d["likelihood"] == "normal residuals, additive (sd = a); exact"
    assert lc.whole is None and "whole problem" not in repr(lc)
    assert repr(lc).startswith("Likelihood contract\nconc = DV: sampling unit observation")
    assert lc.to_dict()["links"][0]["measurements"] == 18


def test_rows_left_out_by_ignore_are_not_counted(data_file):
    p = make(data_file, "observe conc = DV\nignore DV where TIME == 24\n" + EST
             + "error conc ~ additive(0.3)")  # fmt: skip
    assert p.likelihood_contract().links[0]["measurements"] == 15


def test_censored_measurements(tmp_path):
    df = table().assign(CENS=0)
    low = (df.DV < 2.0).to_numpy()
    df["CENS"] = low.astype(int)
    df["DV"] = np.where(low, 2.0, df.DV)
    p = m3_problem(tmp_path, df, "censor conc where CENS == 1 below 2")
    (d,) = p.likelihood_contract().links
    assert d["censored"] == low.sum() >= 2
    assert d["effective sample size"] == f"18 measurements in 3 units, {low.sum()} censored"
    assert "censored measurements below the limit by the normal CDF (M3)" in d["likelihood"]
    p = m3_problem(tmp_path, df, "censor conc where CENS == 1 below 2 above 0")
    (d,) = p.likelihood_contract().links
    assert "censored measurements between two limits by the normal CDF" in d["likelihood"]


def test_the_scale_and_the_smooth_floor(tmp_path, data_file):
    df = table()
    df["logDV"] = np.log10(np.abs(df.pop("DV")) + 1e-3)
    f = tmp_path / "log.csv"
    df.to_csv(f, index=False)
    p = tf.Problem.from_text(
        PK + f'fit pk\ndata "{f}" with DV=logDV\nunit ID\ndoses Dose at t=0 into depot\n'
        "observe log10(conc) = DV\n" + EST + "error log10(conc) ~ additive(0.2)\n"
        "method optimize\n" + TIGHT
    )
    (d,) = p.likelihood_contract().links
    assert d["likelihood"] == ("normal residuals on the scale of log10(conc), additive (sd = a); "
                               "predictions kept above 0 by a smooth floor; exact")  # fmt: skip
    # an error model that reads the prediction keeps it above 0 too
    p = make(data_file, "observe conc = DV\n" + EST + "error conc ~ proportional(0.1)")
    (d,) = p.likelihood_contract().links
    assert "proportional (sd = b*f); predictions kept above 0" in d["likelihood"]


def test_a_written_likelihood(data_file):
    p = make(data_file, "observe conc = DV\nestimate ka = 1.4, CL = 0.05, ke = 0.07, s = 0.3\n"
             "likelihood conc: -0.5*(DV - conc)^2/s^2 - log(s)")  # fmt: skip
    (d,) = p.likelihood_contract().links
    assert d["likelihood"].startswith("the log-density written (likelihood conc)")
    assert "not checked" in d["likelihood"] and "not checked" in d["dependence"]


def test_values_between_units_and_occasions(tmp_path):
    (d,) = lin_problem(tmp_path).likelihood_contract().links
    assert d["dependence"] == ("residuals independent given the unit's values; within a unit, "
                               "correlated through its values (A, B)")  # fmt: skip
    assert d["likelihood"].endswith("exact given the units' values")
    (d,) = occasions_problem().likelihood_contract().links
    assert d["dependence"].endswith("(ka, CL, V), and within an occasion through (CL)")


def test_the_passport_has_the_contract(tmp_path):
    r = tf.fit(lin_problem(tmp_path, correlate=False, options="checks=quick"))
    pp = r.passport()
    text = repr(pp)
    assert "Likelihood contract" in text
    assert "y = DV: sampling unit observation (one row of the data); effective sample size 40 " \
           "measurements in 8 units" in text  # fmt: skip
    assert f"whole problem: {METHODS['laplace']}" in text
    assert text.index("Likelihood contract") < text.index("Each quantity")
    data = pp.to_dict()["likelihood"]
    assert data["whole problem"] == METHODS["laplace"]
    assert data["links"][0]["measurements"] == 40
