# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""The numerical rank check: ``tf.identifiability`` and ``result.identifiability()``."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tenqsp as tq

import tenqsp_fit as tf

EXAMPLES = Path(__file__).parents[1] / "docs" / "examples"

ORAL = tq.Model.from_text("""
model oral
param ka = 1, CL = 2, V = 20, F = 1
d_t(depot) = -ka*depot
d_t(centr) = ka*F*depot - CL/V*centr
observable Cp = centr/V
""")


def _oral(estimates: str) -> tf.Problem:
    rows = [dict(ID=1, TIME=0.0, DV=0.0, EVID=1, AMT=100.0)]
    rows += [dict(ID=1, TIME=t, DV=1.0, EVID=0, AMT=0.0) for t in (0.5, 1, 2, 4, 8, 12, 24)]
    p = tf.Problem.from_text("fit oral\nunit ID\ndoses into depot\nobserve Cp = DV\n"
                             + estimates + "error Cp ~ proportional(0.1)\nmethod optimize\n",
                             model=ORAL)  # fmt: skip
    p.data(pd.DataFrame(rows))
    return p


def test_a_direction_no_data_can_determine():
    """F, V and CL scale together: the curves stay the same."""
    p = _oral("estimate ka = 1\nestimate CL = 2\nestimate V = 20\nestimate F = 0.8\n")
    r = tf.identifiability(p, points=2)
    assert (r.rank, r.q) == (3, 4)
    (d,) = r.directions
    assert d.confirmed and set(d.quantities) == {"F", "V", "CL"}
    v = np.array([d.loadings[n] for n in ("F", "V", "CL")])
    assert np.allclose(np.abs(v), 1 / np.sqrt(3), atol=1e-6)
    assert max(d.ratio) < 1e-10 and max(d.change) < 1e-6
    assert "not determined by any data of this design" in str(r)
    assert "not a proof" in str(r)
    assert r.status("ka") == "determined"
    assert r.status("F").startswith("not determined")
    assert p._identifiability is r


def test_every_direction_determined():
    r = tf.identifiability(_oral("estimate ka = 1\nestimate CL = 2\nestimate V = 20\n"),
                           points=2)  # fmt: skip
    assert (r.rank, r.q) == (3, 3) and not r.directions and not r.weak
    assert "not a proof" not in str(r)


def test_a_sloppy_direction_is_not_called_structural():
    """Michaelis-Menten far below Km: only Vmax / Km is well determined, but not exactly, and
    the direction does not shrink with the solver's tolerance."""
    m = tq.Model.from_text("""
model mm
param Vmax = 1, Km = 1e6, V = 10
d_t(A) = -Vmax*(A/V)/(Km + A/V)*V
A(0) = 100
observable C = A/V
""")
    p = tf.Problem.from_text(
        "fit mm\nunit ID\nobserve C = DV\n"
        "estimate Vmax ~ lognormal(median=1e5, sdlog=0)\n"
        "estimate Km ~ lognormal(median=1e6, sdlog=0)\n"
        "prior Vmax ~ lognormal(median=1e5, sdlog=0.3)\n"
        "prior Km ~ lognormal(median=1e6, sdlog=0.3)\n"
        "error C ~ proportional(0.1)\nmethod optimize\n", model=m)  # fmt: skip
    p.data(pd.DataFrame(dict(ID=1, TIME=[1.0, 2, 4, 8], DV=1.0)))
    r = tf.identifiability(p, points=2)
    assert r.rank == r.q == 2 and not r.directions
    assert len(r.weak) == 1 and set(r.weak[0].quantities) == {"Vmax", "Km"}
    assert "sloppy" in r.status("Km")


def test_a_covariate_needs_its_spread_in_the_data():
    """A weight exponent is determined when the weights differ, and not at all when every
    unit weighs the same."""
    m = tq.Model.from_text("model iv\nparam CL = 2, V = 20\nd_t(A) = -CL/V*A\n"
                           "observable C = A/V\n")  # fmt: skip
    rows = []
    for i, wt in enumerate([50, 60, 70, 80, 90]):
        rows.append(dict(ID=i, TIME=0.0, DV=0.0, EVID=1, AMT=100.0, WT=wt))
        rows += [dict(ID=i, TIME=t, DV=1.0, EVID=0, AMT=0.0, WT=wt) for t in (1.0, 4, 12)]
    df = pd.DataFrame(rows)
    text = ("fit iv\nunit ID\ndoses into A\nobserve C = DV\n"
            "estimate CLp ~ lognormal(median=2, sdlog=0.3)\nestimate b = 0.75\n"
            "CL = CLp*(WT/70)^b\nestimate V = 20\nerror C ~ proportional(0.1)\n"
            "method laplace\n")  # fmt: skip
    p = tf.Problem.from_text(text, model=m)
    p.data(df)
    r = tf.identifiability(p, points=2)
    assert r.names == ["CLp.median", "b", "V"] and r.rank == 3
    p = tf.Problem.from_text(text, model=m)
    p.data(df.assign(WT=70))
    r = tf.identifiability(p, points=2)
    assert r.rank == 2 and r.directions[0].quantities == ["b"]


def test_after_a_fit_and_in_the_passport():
    p = tf.load(EXAMPLES / "theoph_pop.tq")
    p.options(progress="none", checks="quick")
    r = tf.fit(p)
    table = r.passport().sections[2][1]
    assert set(table.structural) == {"not checked"}
    ident = r.identifiability(points=2)
    assert ident.at_estimates and len(ident.points) == 3
    assert np.allclose(ident.points.iloc[0][["CL.median", "ke"]],
                       [r.estimates["CL.median"], r.estimates["ke"]])  # fmt: skip
    pp = r.passport()
    table = pp.sections[2][1].set_index("quantity").structural
    assert table["ka.median"] == "determined" and table["ka.sdlog"] == "-"
    assert any("numerical rank check" in line for line in pp.sections[3][1])
    assert pp.to_dict()["rank check"]["rank"] == 3


def test_arguments_are_checked():
    p = _oral("estimate ka = 1\nestimate CL = 2\nestimate V = 20\n")
    with pytest.raises(ValueError, match="points is a whole number"):
        tf.identifiability(p, points=0)
    with pytest.raises(ValueError, match="times is a whole number"):
        tf.identifiability(p, times=3)


def test_several_experiments():
    """Intravenous and oral data together determine F; each unit counts for its own link."""
    r = tf.identifiability(tf.load(EXAMPLES / "iv_oral.tq"), points=2)
    assert r.names == ["CL.median", "V.median", "ka@oral.median", "F@oral"]
    assert r.rank == 4 and "conc@iv, conc@oral" in r.design
