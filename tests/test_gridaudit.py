# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""The grid audit (``result.grid_audit()``): a drug diffusing into a slab and broken down
there, its mean concentration measured. Diffusion is smooth: 4 cells are too coarse for
measurements with an SD of 0.01, 40 are not."""

import numpy as np
import pandas as pd
import pytest
import tenqsp as tq

import tenqsp_fit as tf

SLAB = """model slab
axis z in [0, 200] n={n} kind=spatial
param De=6000, kr=0.6, Cb=1
field C(z)
d_t(C) = d_z(De*d_z(C)) - kr*C
    at z=0: d_z(C) = 0
    at z=200: C = Cb
observable Cm = int_z(C)/200
"""
TIMES = (1, 2, 4, 8, 15, 30)


def _data():
    fine = tq.Model.from_text(SLAB.format(n=400))
    y = np.asarray(fine.solve((0, 30), times=TIMES, rtol=1e-10, atol=1e-12)["Cm"])
    rng = np.random.default_rng(0)
    return pd.DataFrame({"TIME": TIMES, "DV": y + 0.01 * rng.normal(size=len(TIMES))})


def _fit(n, data):
    p = tf.Problem.from_text(
        "fit slab\nobserve Cm = DV\nestimate De = 5000, kr = 0.5\nerror Cm ~ additive(0.01)\n"
        "method optimize\noptions rtol=1e-8 atol=1e-10 progress=none checks=quick\n",
        model=tq.Model.from_text(SLAB.format(n=n)),
    )
    p.data(data)
    return tf.fit(p)


@pytest.fixture(scope="module")
def data():
    return _data()


def test_a_coarse_grid_is_flagged(data):
    r = _fit(4, data)
    a = r.grid_audit(draws=4)
    assert a.cells == {"z": 4} and a.refined == {"z": 8}
    ((link, worst, _, at_estimates),) = a.links
    assert link == "Cm" and worst > 0.2 and worst >= at_estimates > 0
    assert a.flagged and "too coarse" in repr(a)
    assert r._grid_audit is a


def test_a_fine_grid_passes_and_the_refit_does_not_move(data):
    r = _fit(40, data)
    a = r.grid_audit(draws=4, refit=True)
    assert a.links[0][1] < 0.2
    assert abs(a.m2ll[1] - a.m2ll[0]) < 0.2
    assert all(abs(m) < 1 for _, _, _, m in a.moves)
    # the Newton step with the fit's curvature predicts the refit's move
    worst = max(abs(m) for _, _, _, m in a.moves)
    assert a.gradient == pytest.approx(worst, rel=0.2)
    assert not a.flagged and "the working grid is fine" in repr(a)


def test_a_model_without_axes_and_a_builder(data, tmp_path):
    from test_laplace import lin_problem

    r = tf.fit(lin_problem(tmp_path))
    with pytest.raises(ValueError, match="no continuous axis"):
        r.grid_audit()
    p = tf.Problem.from_text(
        "fit slab\nobserve Cm = DV\nestimate De = 6000, kr = 0.6\nerror Cm ~ additive(0.01)\n"
        "method optimize\noptions maxiter=2 progress=none checks=quick\n",
        model=tq.Model.from_text(SLAB.format(n=4)),
    )
    p.data(data)
    asked = []

    def build(cells):
        asked.append(dict(cells))
        return tq.Model.from_text(SLAB.format(n=cells["z"]))

    p.refine(build)
    tf.fit(p).grid_audit(draws=1, factor=3)
    assert asked == [{"z": 12}]
    with pytest.raises(TypeError, match="function of the cell counts"):
        p.refine(3)


def test_estimates_that_stand_on_a_grid_flagged():
    """Predictions flagged, the refitted estimates not moving: the report says both."""
    from tenqsp_fit.gridaudit import GridAudit

    a = GridAudit(
        {"a": 100},
        {"a": 200},
        21,
        links=[("y", 2.0, "draw 7, measurement 10", 0.1)],
        m2ll=(-34.54, -34.88),
        moves=[("g", 0.98, 0.9811, 0.002), ("k", 1.0, 1.0, 0.09)],
    )
    text = repr(a)
    assert "too coarse: y: predictions move by up to 2 residual SD" in text
    assert "at the estimates 0.1" in text
    assert "the refitted estimates move by at most 0.09 SE: the estimates stand" in text
