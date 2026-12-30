"""`method auto`: does each kind of problem get the route it deserves?

Every problem here is one whose right answer is known by construction -- a posterior with two
hills, a ridge where only a product is determined, a fit that answers its data -- so the test
is whether the routing reaches that answer, and on evidence it can show. The decision itself
is also tested directly, with findings made by hand, because the routes that need a slow fit
to provoke (a misspecified model, a disagreeing FOCE-I) are not worth minutes of CI to reach.
"""

import numpy as np
import pandas as pd
import pytest

import tenqsp_fit as tf
from tenqsp_fit import routing as R
from tenqsp_fit.contract import contract
from tenqsp_fit.doctor import Finding

# --- problems whose answer is known ----------------------------------------

QUAD = "model quad\nparam A=4\nd_t(z) = 0\nz(0) = 0\nobservable y = (A - 5)^2"
RIDGE = "model ridge\nparam a=1, b=1\nd_t(z) = 0\nz(0) = 0\nobservable y = a*b^2"
LINE = "model line\nparam E0=40\nd_t(z) = 0\nz(0) = 0\nobservable y = E0 + 2*t"


def _problem(folder, model, lines, rows, name, method="method auto\n"):
    f = folder / f"{name}.csv"
    pd.DataFrame(rows).to_csv(f, index=False)
    return tf.Problem.from_text(
        f'{model}\n\nfit {name}\ndata "{f}"\nunit ID\n{lines}\n{method}'
        "options progress=none, checks=quick, pilot=false\n"
    )


def quad_problem(folder, **kw):
    """y = (A - 5)^2 observed at 4: A is 3 or 7, equally well. Two hills, same -2LL."""
    return _problem(
        folder, QUAD,
        "observe y = DV\nestimate A = 4\nprior A ~ lognormal(median=5, sdlog=0.5)\n"
        "error y ~ additive(fix(0.3))\noptions starts=6\n",
        {"ID": 1, "TIME": np.linspace(0, 5, 6), "DV": 4.0}, "quad", **kw)  # fmt: skip


def ridge_problem(folder, **kw):
    """y = a*b^2: only the product is determined. One hill, infinitely long."""
    return _problem(
        folder, RIDGE,
        "observe y = DV\nestimate a = 1, b = 1\nerror y ~ additive(fix(0.1))\noptions starts=4\n",
        {"ID": 1, "TIME": np.linspace(0, 5, 6), "DV": 4.0}, "ridge", **kw)  # fmt: skip


def line_problem(folder, starts=4, **kw):
    """y = E0 + 2t: one hill, well determined."""
    t = np.linspace(0, 5, 6)
    return _problem(
        folder, LINE,
        f"observe y = DV\nestimate E0 = 38\nprior E0 ~ lognormal(median=40, sdlog=0.5)\n"
        f"error y ~ additive(fix(0.3))\noptions starts={starts}\n",
        {"ID": 1, "TIME": t, "DV": 40.0 + 2 * t + np.array([0.2, -0.1, 0.35, -0.3, 0.1, 0.0])},
        "line", **kw)  # fmt: skip


@pytest.fixture(scope="module")
def line_fit(tmp_path_factory):
    return tf.fit(line_problem(tmp_path_factory.mktemp("line")))


# --- the grammar ------------------------------------------------------------


def test_auto_is_a_method_with_no_options_of_its_own():
    from tenqsp_fit.problem import METHOD_DEFAULTS, METHODS

    assert METHODS["auto"][1] == ()
    assert "auto" not in METHOD_DEFAULTS


def test_budget_and_pilot_are_options(tmp_path):
    p = line_problem(tmp_path)
    assert p._options["pilot"] is False
    p2 = tf.Problem.from_text(
        f'{LINE}\n\nfit line\ndata "{tmp_path / "line.csv"}"\nunit ID\nobserve y = DV\n'
        "estimate E0 = 38\nerror y ~ additive(fix(0.3))\nmethod auto\n"
        "options progress=none, pilot=true, budget=2\n"
    )
    assert p2._options["pilot"] is True
    assert p2._options["budget"] == 2


@pytest.mark.parametrize(
    "bad, says",
    [("pilot=maybe", "pilot is true or false"), ("budget=0", "must be > 0")],
)
def test_bad_options_say_what_is_allowed(tmp_path, bad, says):
    (tmp_path / "line.csv").write_text("ID,TIME,DV\n1,0,40\n", "utf-8")
    with pytest.raises(ValueError, match=says):
        tf.Problem.from_text(
            f'{LINE}\n\nfit line\ndata "{tmp_path / "line.csv"}"\nunit ID\nobserve y = DV\n'
            f"estimate E0 = 38\nerror y ~ additive(fix(0.3))\nmethod auto\noptions {bad}\n"
        )


def test_the_contract_says_a_recommendation_is_not_a_fit(tmp_path):
    whole = contract(line_problem(tmp_path), method="auto").whole
    assert "recommendation" in whole and "not a fit" in whole


# --- the route each problem deserves ---------------------------------------


def test_a_fit_that_answers_its_data_needs_nothing_more(line_fit):
    r = line_fit
    assert r.routing.recommend == "stage 1 sufficient"
    assert r.routing.method is None
    assert r.routing.stage1 == "optimize"
    assert bool(r.routing.checks["passed"].all())


def test_two_hills_go_to_smc(tmp_path):
    r = tf.fit(quad_problem(tmp_path))
    assert r.routing.recommend == "smc"
    row = r.routing.checks.set_index("check").loc["one optimum"]
    assert row["passed"] == False  # noqa: E712 -- np.False_, not the singleton
    assert "barrier" in row["value"]


def test_a_ridge_goes_to_nuts_not_smc(tmp_path):
    """The starts end spread out with the same -2LL, as they do with two hills. What tells
    the cases apart is the midpoint: along a ridge it is as good as the ends."""
    r = tf.fit(ridge_problem(tmp_path))
    assert r.routing.recommend == "nuts"
    assert "no barrier" in r.routing.checks.set_index("check").loc["one optimum"]["value"]


def test_a_singular_curvature_fails_the_condition_check_instead_of_going_quiet(tmp_path):
    """A fit with no standard errors is the clearest case of needing a sampler, so the check
    must fail. Reported as "unknown" it would let the worst fits pass as sufficient."""
    r = tf.fit(ridge_problem(tmp_path))
    row = r.routing.checks.set_index("check").loc["condition number"]
    assert row["passed"] == False  # noqa: E712 -- np.False_, not the singleton
    assert "singular" in row["value"]


def test_one_start_cannot_speak_to_the_optima_so_it_abstains(tmp_path):
    r = tf.fit(line_problem(tmp_path, starts=1))
    assert r.routing.recommend == "abstain"
    assert "unknown" in r.routing.why
    assert r.routing.checks.set_index("check").loc["one optimum"]["passed"] is None
    assert any("starts=" in t for t in r.routing.remedies)


# --- the structure probe ----------------------------------------------------


def test_the_midpoint_tells_two_hills_from_one_ridge(tmp_path):
    two = tf.fit(quad_problem(tmp_path))
    ridge = tf.fit(ridge_problem(tmp_path))
    assert R._structure(two) == (2, True)
    places, separated = R._structure(ridge)
    assert places > 1 and not separated


def test_starts_in_one_place_are_one_place(line_fit):
    places, separated = R._structure(line_fit)
    assert (places, separated) == (1, False)


# --- the cost model ---------------------------------------------------------


@pytest.mark.parametrize(
    "seconds, says",
    [(1, "under two minutes"), (89, "under two minutes"), (600, "about 10 minutes"),
     (3600, "about 60 minutes"), (7200, "about 2.0 hours"), (86400 * 3, "about 3.0 days"),
     (float("nan"), "unknown"), (None, "unknown")],
)  # fmt: skip
def test_the_time_is_an_order_of_magnitude_not_a_figure(seconds, says):
    assert R._about(seconds) == says


def test_the_estimate_scales_with_the_measured_cost_of_a_gradient(tmp_path):
    p = line_problem(tmp_path)
    one = R._estimate(p, 1e-3, [])
    ten = R._estimate(p, 1e-2, [])
    assert set(one) == {"nuts", "smc"}  # no saem: nothing varies
    assert ten["nuts"] == pytest.approx(10 * one["nuts"])
    assert one["smc"] > one["nuts"]  # smc is the expensive one, and is said to be


def test_an_unmeasured_gradient_gives_no_estimate(tmp_path):
    assert R._estimate(line_problem(tmp_path), float("nan"), []) == {}


def test_the_estimate_is_on_the_result(line_fit):
    assert line_fit.routing.estimate["nuts"] > 0
    assert np.isfinite(line_fit.routing.seconds_per_gradient)


def test_nuts_and_smc_lengths_are_nominal_without_pilot_chains(line_fit):
    assert line_fit.routing.nominal == {"nuts", "smc"}


# --- the decision, with the evidence made by hand ---------------------------


def _checks(**passed):
    return pd.DataFrame([{"check": k, "passed": v, "value": "", "threshold": ""}
                         for k, v in passed.items()])  # fmt: skip


ALL_PASS = dict.fromkeys(
    ["one optimum", "condition number", "shrinkage", "FOCE-I against exact"], True
)


def test_misspecification_beats_every_other_route():
    """A model that does not describe its data is not a method choice. Even with every other
    check passing, the pipeline must not say "stage 1 sufficient" (B10's criterion)."""
    patterns = Finding("residual patterns", "warning", "the residuals drift with time.",
                       "add a peripheral compartment.")  # fmt: skip
    out, why, remedies = R._decide({"residual patterns": patterns}, _checks(**ALL_PASS),
                                   set(), None, "optimize", [])  # fmt: skip
    assert out == "misspecification"
    assert "no method choice fixes that" in why.lower() or "No method choice" in why
    assert remedies == ["add a peripheral compartment."]


def test_a_note_about_the_residuals_is_not_misspecification():
    ok = Finding("residual patterns", "note", "no pattern in the residuals.")
    out, _, _ = R._decide({"residual patterns": ok}, _checks(**ALL_PASS), set(), None,
                          "optimize", [])  # fmt: skip
    assert out == "stage 1 sufficient"


def test_disagreeing_pilot_chains_send_a_unimodal_looking_fit_to_smc():
    pilot = {"apart": 1.4, "together": False, "steps_per_draw": 12.0}
    out, why, _ = R._decide({}, _checks(**ALL_PASS), set(), pilot, "laplace", ["CL"])
    assert out == "smc"
    assert "1.40 SD apart" in why


def test_foce_disagreeing_with_the_exact_likelihood_sends_a_population_fit_to_saem():
    out, why, _ = R._decide({}, _checks(**ALL_PASS), {"FOCE-I against exact"}, None,
                            "laplace", ["CL"])  # fmt: skip
    assert out == "saem"
    assert "approximation" in why


def test_the_same_disagreement_cannot_arise_without_varying_parameters():
    """There is no FOCE-I to disagree when nothing varies: the route must not be taken."""
    out, _, _ = R._decide({}, _checks(**ALL_PASS), {"FOCE-I against exact"}, None,
                          "optimize", [])  # fmt: skip
    assert out != "saem"


def test_weakly_determined_quantities_are_enough_for_nuts():
    weak = Finding("weakly determined", "warning", "ka spans a factor of 40.")
    out, why, _ = R._decide({"weakly determined": weak}, _checks(**ALL_PASS), set(), None,
                            "optimize", [])  # fmt: skip
    assert out == "nuts"
    assert "weakly determined" in why


def test_an_unknown_check_abstains_rather_than_guessing():
    checks = _checks(**{**ALL_PASS, "condition number": None})
    out, why, remedies = R._decide({}, checks, set(), None, "optimize", [])
    assert out == "abstain"
    assert "condition number is unknown" in why
    assert remedies


def test_a_failing_check_with_no_route_abstains_with_a_remedy():
    out, why, remedies = R._decide({}, _checks(**ALL_PASS), {"shrinkage"}, None, "laplace",
                                   ["CL"])  # fmt: skip
    assert out == "abstain"
    assert "shrinkage" in why
    assert remedies


# --- proceeding -------------------------------------------------------------


def test_proceed_runs_nothing_when_there_is_nothing_honest_to_run(line_fit):
    """Stage 1 was enough, so proceed() returns the same result rather than running a
    sampler for the sake of having run one."""
    assert line_fit.proceed() is line_fit


def test_proceed_is_only_for_a_routed_result(tmp_path):
    r = tf.fit(line_problem(tmp_path), method="optimize")
    with pytest.raises(ValueError, match="method auto"):
        r.proceed()


def test_proceed_runs_what_was_recommended_and_keeps_the_reason(tmp_path):
    routed = tf.fit(quad_problem(tmp_path))
    assert routed.routing.recommend == "smc"
    out = routed.proceed()
    assert out.method == "smc"
    assert out.routing.recommend == "smc"
    assert out.routing.how == "auto"  # it was run, not merely recommended


def test_proceeding_to_smc_leaves_behind_the_starts_that_found_the_modes(tmp_path):
    """Several optima is what recommends smc, several starts is how they are found, and smc
    refuses options starts=. Proceeding must not fail on the one route that needed them."""
    from tenqsp_fit.routing import for_method

    p = quad_problem(tmp_path)
    assert p._options["starts"] == 6
    stripped = for_method(p, "smc")
    assert "starts" not in stripped._options
    assert "starts" in p._options  # the original is untouched
    assert any("left behind" in t for t in stripped._notes)


def test_auto_true_routes_and_runs_in_one_call(tmp_path):
    out = tf.fit(quad_problem(tmp_path), auto=True)
    assert out.method == "smc"
    assert out.routing.how == "auto"


def test_auto_true_on_a_sufficient_fit_keeps_the_cheap_answer(tmp_path):
    out = tf.fit(line_problem(tmp_path), auto=True)
    assert out.method == "optimize"
    assert out.routing.recommend == "stage 1 sufficient"


# --- what it prints ---------------------------------------------------------


def test_the_printout_carries_the_recommendation_and_its_evidence(line_fit):
    text = repr(line_fit)
    assert "routing: stage 1 sufficient" in text
    assert "one optimum" in text  # the evidence table, not just the verdict


def test_a_recommendation_prints_its_estimated_time(tmp_path):
    text = repr(tf.fit(quad_problem(tmp_path)).routing)
    assert "estimated time for method smc" in text
    assert "nominal" in text  # and says the length is not knowable in advance
