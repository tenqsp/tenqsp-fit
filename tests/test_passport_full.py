# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""The passport's remedies, model checking and grid audit, and the identifiability panels
(``result.plot_diagnostics(panels="identifiability")``)."""

import json

import matplotlib
import numpy as np
import pytest

import tenqsp_fit as tf

matplotlib.use("Agg")


def _section(passport, title):
    return dict(passport.sections)[title]


@pytest.fixture(scope="module")
def ridge(tmp_path_factory):
    """y = a b^2 e^{-kt}: only a b^2 is determined."""
    from test_doctor import prod_problem

    return tf.fit(prod_problem(tmp_path_factory.mktemp("ridge")))


def test_remedies_and_model_checking_in_the_passport(ridge, tmp_path):
    pp = ridge.passport()
    rem = _section(pp, "Remedies and their consequences")
    assert "a, b: a prior on a (sdlog 0.5): a 50 %, b 25 %" in rem
    assert "one more sampling time: not computed (result.remedies())" in rem[-1]
    checks = _section(pp, "Model checking")
    assert "VPC: not computed (result.vpc(), or result.vpc(corrected=True))" in checks
    assert "NPDE: not computed (result.npde())" in checks
    assert "Grid audit" not in dict(pp.sections)  # no continuous axis

    ridge.vpc(n=30)
    ridge.remedies(grid=10)
    pp = ridge.passport()
    rem = _section(pp, "Remedies and their consequences")
    assert rem[0].startswith("remedies for the ridges")
    assert any("the ridge is structural for this design" in s for s in rem)
    vpc = [s for s in _section(pp, "Model checking") if s.startswith("VPC")][0]
    assert "data percentiles outside the simulated intervals (30 simulations)" in vpc
    d = pp.to_dict()
    assert d["model checking"]["vpc"]["simulations"] == 30
    assert d["remedies"][0]["quantities"] == ["a", "b"]
    pp.save(tmp_path / "p.json")
    json.loads((tmp_path / "p.json").read_text(encoding="utf-8"))


def test_a_ridge_of_one_quantity_shows_the_others(tmp_path):
    """With one quantity in the ridge, its remedies give every quantity's RSE."""
    import pandas as pd

    t = np.array([0.5, 1.0])
    df = pd.DataFrame({"ID": 1, "TIME": t, "DV": 9 * np.exp(-0.25 * t) + 1.2})
    f = tmp_path / "two.csv"
    df.to_csv(f, index=False)
    p = tf.Problem.from_text(
        "model lin\nparam A=10, B=1, k=0.3\nd_t(e) = -k*e\ne(0) = 1\nobservable y = A*e + B\n"
        f'fit two\ndata "{f}"\nunit ID\nobserve y = DV\nestimate A = 9, B = 1.2, k = 0.25\n'
        "error y ~ additive(fix(0.05))\nmethod optimize\n"
        "options rtol=1e-10 atol=1e-12 progress=none checks=quick\n"
    )
    r = tf.fit(p)
    (ridge,) = [f for f in r.doctor().findings if f.check == "ridge"]
    assert ridge.evidence["quantities"] == ["B"]
    fix, prior = ridge.evidence["remedies"]
    assert fix.startswith("fix B: A ") and ", k " in fix
    assert prior.startswith("a prior on B (sdlog 0.5): A ") and "B 50 %" in prior


def test_the_identifiability_panels(ridge):
    ridge.profile("a", points=4, scan=False)
    ridge.identifiability(points=2)
    fig = ridge.plot_diagnostics(panels="identifiability")
    prof, spec, dirs, contr = fig.axes[:4]
    assert prof.get_lines() and prof.get_legend().get_texts()[0].get_text() == "a"
    # the spectrum is the doctor's curvature ratio: the ridge's below the line
    (finding,) = [f for f in ridge.doctor().findings if f.check == "ridge"]
    assert finding.evidence["ratio"] < 1e-6  # exact: round-off
    ratio = spec.get_lines()[0].get_ydata()
    assert ratio[0] == 1.0 and ratio[-1] == pytest.approx(1e-6)  # drawn at the floor ...
    assert "flat (ratio 0)" in [t.get_text() for t in spec.get_legend().get_texts()]
    # the rank check's direction among a and b
    labels = [t.get_text() for t in dirs.get_xticklabels()]
    assert {"a", "b"} <= set(labels) and dirs.patches
    assert "for methods nuts and vi" in contr.texts[0].get_text()
    with pytest.raises(ValueError, match="'fit' or 'identifiability'"):
        ridge.plot_diagnostics(panels="all")


def test_after_nuts():
    from test_sensitivity import _fit

    r = _fit(estimate="estimate kb = 0.1", extra="predict c2 = at(C, 2) with dose 100")
    r.predict(summaries=True)
    pp = r.passport()
    q = _section(pp, "Each quantity").set_index("quantity")
    assert q.loc["kb", "prior sensitivity"].endswith("the prior decides it (weak likelihood)")
    assert q.loc["k", "prior sensitivity"].startswith("prior 0.0")
    fig = r.plot_diagnostics(panels="identifiability")
    contr = fig.axes[3]
    names = [t.get_text() for t in contr.get_yticklabels()]
    assert names[-1] == "c2" and "kb" in names
    widths = {n: p.get_width() for n, p in zip(names[::-1], contr.patches, strict=True)}
    assert widths["kb"] > 0.8 and widths["c2"] < 0.05


def test_the_grid_audit_in_the_passport(tmp_path):
    import tenqsp as tq
    from test_gridaudit import SLAB, _data

    p = tf.Problem.from_text(
        "fit slab\nobserve Cm = DV\nestimate De = 6000, kr = 0.6\nerror Cm ~ additive(0.01)\n"
        "method optimize\noptions progress=none checks=quick\n",
        model=tq.Model.from_text(SLAB.format(n=8)),
    )
    p.data(_data())
    r = tf.fit(p)
    (line,) = _section(r.passport(), "Grid audit")
    assert line.startswith("not run: z 8 cells; result.grid_audit()")
    r.grid_audit(draws=2)
    lines = _section(r.passport(), "Grid audit")
    assert lines[0].startswith("grid audit: z 8 -> 16 cells")
    assert r.passport().to_dict()["grid audit"]["refined"] == {"z": 16}
