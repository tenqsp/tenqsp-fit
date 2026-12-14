# SPDX-FileCopyrightText: 2026 Yonsei University Health System
# SPDX-License-Identifier: Apache-2.0
"""The VPC's prediction correction, strata, bins and censored panels. Oracle: the R package
vpc on the same measurements and simulated studies (``validation/vpc``)."""

import importlib.util
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest
from test_optimize import problem, table

import tenqsp_fit as tf

matplotlib.use("Agg")

REF = Path(__file__).parents[1] / "validation" / "vpc"


def _make():
    spec = importlib.util.spec_from_file_location("vpc_make", REF / "make.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PAIRS = [("obs p5", "obs5"), ("obs p50", "obs50"), ("obs p95", "obs95")] + [
    (f"sim p{p}{a}", f"q{p}.{b}")
    for p in ("5", "50", "95")
    for a, b in ((" lo", "low"), ("", "med"), (" hi", "up"))
]


def _same(ours, ref, pairs):
    ours = ours.sort_values(["GROUP", "bin"]).reset_index(drop=True)
    assert len(ours) == len(ref)
    np.testing.assert_array_equal(ours.GROUP, ref.GROUP)
    for a, b in pairs:
        x, y = ours[a].to_numpy(float), ref[b].to_numpy(float)
        np.testing.assert_array_equal(np.isnan(x), np.isnan(y), err_msg=a)  # not drawn alike
        np.testing.assert_allclose(x, y, rtol=1e-6, atol=1e-9, err_msg=a)


@pytest.fixture(scope="module")
def fits(tmp_path_factory):
    m = _make()
    d = tmp_path_factory.mktemp("vpcref")
    return m, {w: tf.fit(m.problem(d, w)) for w in ("conc", "lnconc")}


def test_censored_vpc_matches_the_r_package(fits):
    m, r = fits
    v = r["conc"].vpc(n=m.N, seed=m.SEED, by="GROUP")
    _same(v.table, pd.read_csv(REF / "reference_conc.csv"), PAIRS)
    # percentiles below the limit are not drawn, here in every group's last bins
    assert v.table["obs p5"].isna().any() and not v.corrected
    blq = pd.read_csv(REF / "reference_blq_conc.csv")
    _same(v.table, blq, [("obs below", "obs50"), ("sim below lo", "q50.low"),
                         ("sim below", "q50.med"), ("sim below hi", "q50.up")])  # fmt: skip
    # a panel of the fraction below the limit next to each group's VPC
    assert len(v.figure.axes) == 2 * 3
    assert "below the limit" in v.figure.axes[1].get_title()
    off = r["conc"].vpc(n=20, seed=1, by="GROUP", blq=False)
    assert len(off.figure.axes) == 3 and "obs below" not in off.table


def test_prediction_corrected_vpc_matches_the_r_package(fits):
    m, r = fits
    v = r["conc"].vpc(n=m.N, seed=m.SEED, by="GROUP", corrected=True)
    _same(v.table, pd.read_csv(REF / "reference_pc_conc.csv"), PAIRS)
    assert v.corrected and "prediction-corrected" in repr(v)
    assert "prediction-corrected" in v.figure._suptitle.get_text()
    # on the log scale the correction adds
    v = r["lnconc"].vpc(n=m.N, seed=m.SEED, by="GROUP", corrected=True)
    _same(v.table, pd.read_csv(REF / "reference_pc_lnconc.csv"), PAIRS)


def test_correction_lines_the_dose_groups_up(fits):
    """Three dose groups, a 10-fold range, in one panel: uncorrected, each bin's data span
    the doses; corrected, they sit on one curve, the 5th to 95th percentile ratio far
    smaller in every bin."""
    _, r = fits
    edges = [0, 1.5, 5, 10, 30]
    raw = r["conc"].vpc(n=50, seed=2, bins=edges, blq=False).table
    pc = r["conc"].vpc(n=50, seed=2, bins=edges, blq=False, corrected=True).table
    assert len(raw) == len(pc) == 4
    first = slice(0, 2)  # the early bins, above the limit
    ratio_raw = (raw["obs p95"] / raw["obs p5"])[first]
    ratio_pc = (pc["obs p95"] / pc["obs p5"])[first]
    assert (ratio_raw > 5).all() and (ratio_pc < ratio_raw / 3).all()


@pytest.fixture(scope="module")
def pooled(tmp_path_factory):
    return tf.fit(problem(tmp_path_factory.mktemp("pooled"), options="starts=1"))


def test_strata_of_several_columns_and_cut_points(pooled):
    t = pooled.vpc(n=20, seed=1, by=["Dose", "ID"]).table
    assert list(t.columns[:4]) == ["link", "Dose", "ID", "bin"]
    assert len(t.groupby(["Dose", "ID"])) == 3
    v = pooled.vpc(n=20, seed=1, by={"Dose": [4.5, 5.5]})
    assert list(dict.fromkeys(v.table.Dose)) == ["< 4.5", "4.5-5.5", ">= 5.5"]
    assert v.figure.axes[0].get_title().startswith("Dose < 4.5")
    assert v.figure.axes[1].get_title().startswith("Dose 4.5-5.5")
    g = pooled.vpc(n=20, seed=1, by="Dose", groups=2).table
    assert g.Dose.nunique() == 2 and (g.n >= 1).all()


def test_bins(pooled):
    times = sorted(set(table().TIME))
    assert len(pooled.vpc(n=10, bins="distinct").table) == len(times)
    assert len(pooled.vpc(n=10, bins=3).table) == 3
    t = pooled.vpc(n=10, bins=[0, 1, 5, 30]).table
    assert list(t.n) == [6, 9, 9]  # 0.25, 0.5 | 1, 2, 4 | 8, 12, 24 (1 on an edge: above)


@pytest.mark.parametrize(
    "kw, message",
    [
        ({"groups": 3}, "give by= as well"),
        ({"by": "Dose", "groups": 1}, "2 at least"),
        ({"by": {"Dose": [5, 4]}}, "increasing"),
        ({"by": {"Dose": [5]}, "groups": 2}, "not both"),
        ({"by": ["Dose", "Dose"]}, "each once"),
        ({"by": ["Dose", "TIME"]}, "strata on the measurements"),
        ({"bins": [3, 1]}, "increasing bin edges"),
        ({"bins": "jenks"}, "increasing bin edges"),
        ({"corrected": 1}, "corrected is True or False"),
        ({"blq": "yes"}, "blq is True, False or None"),
    ],
)
def test_vpc_mistakes(pooled, kw, message):
    with pytest.raises(ValueError, match=message):
        pooled.vpc(n=5, **kw)


def test_prior_predictive_by_groups(tmp_path):
    p = problem(tmp_path, options="starts=1", extra="prior ka ~ lognormal(median=1.5, sdlog=0.3)\n")
    v = tf.prior_predictive(p, n=30, seed=1, by="Dose", groups=2, bins="distinct")
    assert v.table.Dose.nunique() == 2
