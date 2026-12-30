"""Registered d = 5..31 threshold analysis: plan pin, fits, averaging rule, gates."""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from adaptiverg_qec import planar_fss as S
from adaptiverg_qec.planar_ml import DecoderCell

PC, NU = 0.1092, 1.527


def _design(which: str = "ml"):
    lo, hi = S.PLAN["window"][which]
    ps = [q for q in S.PLAN["ps"] if lo <= q <= hi]
    p = np.array([q for _ in S.PLAN["ds"] for q in ps])
    d = np.array([float(x) for x in S.PLAN["ds"] for _ in ps])
    n = np.array([S.PLAN["shots"][str(int(x))] for x in d])
    return p, d, n


def _truth(p, d, b=0.0, w=1.0, pc=PC):
    x = (p - pc) * d ** (1 / NU)
    return 0.23 + 1.45 * x + 1.2 * x**2 - 3 * x**3 + b * (d / 5.0) ** -w * (1 + 2 * x)


def test_registered_plan_is_pinned() -> None:
    """Pinned before the first shot; editing the plan after the run must turn this red."""
    assert (
        S.plan_fingerprint() == "b21b09985dbe0bb0da2f1f22f0c17b277996c7f2288faf471d2d575646e472a2"
    )
    edited = copy.deepcopy(S.PLAN)
    edited["shots"]["31"] += 1
    assert S.plan_fingerprint(edited) != S.plan_fingerprint()


@pytest.mark.parametrize(
    ("b", "w", "omega"), [(0.0, 1.0, None), (0.02, 1.0, 1.0), (-0.02, 2.0, 2.0)]
)
def test_noise_free_planted_parameters_are_recovered(b, w, omega) -> None:
    p, d, n = _design()
    y = _truth(p, d, b, w)
    sig = np.sqrt(y * (1 - y) / n)
    f = S.fit_scaling(p, d, y, sig, omega=omega)
    assert f["reason"] is None and f["chi2"] < 1e-6
    assert f["pc"] == pytest.approx(PC, abs=1e-6) and f["nu"] == pytest.approx(NU, abs=1e-3)
    if omega is not None:  # negative control: the leading form cannot absorb the correction
        lead = S.fit_scaling(p, d, y, sig)
        assert abs(lead["pc"] - PC) > 5e-4 and lead["chi2_p_value"] < 1e-6


def test_fit_refuses_data_without_threshold() -> None:
    p, d, n = _design()
    sig = np.full(p.size, 1e-3)
    assert S.fit_scaling(p, d, np.full(p.size, 0.2), sig)["reason"] == "not_identifiable"
    out = S.fit_scaling(p, d, _truth(p, d, pc=0.125), sig)  # threshold outside the window
    assert out["reason"] == "at_parameter_bound" and math.isnan(out["pc"])
    single = np.where(np.arange(p.size) == 60, 1e-5, 0.0)
    assert S.fit_scaling(p, d, single, sig)["reason"] is not None
    with pytest.raises(ValueError):
        S.fit_scaling(p, d, single, 0 * sig)
    with pytest.raises(ValueError):
        S.fit_scaling(p, d, single, sig, omega=-1.0)


def test_averaging_rule() -> None:
    def fit(pc, chi2, n_par, dof, pv=0.5, reason=None):
        return dict(pc=pc, nu=1.5, chi2=chi2, n_par=n_par, dof=dof, chi2_p_value=pv, reason=reason)

    # equal AIC: B cuts 2 points (+4) but has a chi^2 smaller by 4
    avg = S.average_models({"A": fit(0.10, 14.0, 6, 14), "B": fit(0.12, 10.0, 6, 12)}, 20, 0.01)
    assert avg["weights"] == pytest.approx({"A": 0.5, "B": 0.5})
    assert avg["pc"] == pytest.approx(0.11) and avg["pc_sys"] == pytest.approx(0.01)
    # refused fits carry no weight; without any acceptable model there is no estimate
    fits = {"A": fit(0.10, 14.0, 6, 14), "C": fit(math.nan, 0.0, 6, 14, reason="x")}
    assert S.average_models(fits, 20, 0.01)["weights"] == {"A": 1.0}
    assert S.average_models({"A": fit(0.10, 99.0, 6, 14, pv=1e-9)}, 20, 0.01) is None


def test_average_covers_where_leading_order_fails() -> None:
    """Small version of the calibration run (300 data sets per scenario before registration)."""
    p, d, n = _design()
    r = S.coverage_study(p, d, n, _truth(p, d, 0.01, 1.0), PC, n_outer=40, seed=3)
    assert r["average"]["coverage"] >= 0.80  # 0.96 expected; P(<0.80) < 1e-3
    assert r["leading_order"]["coverage"] == 0.0


def _synthetic_report(monkeypatch) -> dict:
    """Small registered plan with planted counts (MWPM = ML + extra failures)."""
    plan = copy.deepcopy(S.PLAN)
    plan["n_boot"] = 12
    plan["models"] = [[None, 5], [None, 7], [1.0, 5]]
    monkeypatch.setattr(S, "PLAN", plan)
    rng, rows = np.random.default_rng(5), []
    for d in plan["ds"]:
        for p in plan["ps"]:
            n = plan["shots"][str(d)]
            ml = int(rng.binomial(n, _truth(np.array(p), float(d))))
            mw = int(rng.binomial(n, _truth(np.array(p), float(d), pc=0.103)))
            both = int(0.95 * ml)
            rows.append(S._row(DecoderCell(d, p, n, float(ml), 0, float(mw), float(both), 0.0)))
    return S._json_safe(
        {
            "plan": plan,
            "plan_fingerprint": S.plan_fingerprint(plan),
            "cells": rows,
            "analysis": S._analyse(S._cells(rows), plan),
        }
    )


def test_gates_pass_on_consistent_and_fail_on_edited_reports(monkeypatch) -> None:
    monkeypatch.setattr(S, "_engines_agree", lambda: True)
    rep = _synthetic_report(monkeypatch)
    assert all(S.reanalyse(rep).values()), S.reanalyse(rep)
    bad = copy.deepcopy(rep)
    bad["analysis"]["ml"]["pc"] += 1e-3
    assert S.reanalyse(bad)["P3_reproduces"] is False
    bad = copy.deepcopy(rep)
    bad["cells"][7]["ml_fail"] += 200.0
    assert S.reanalyse(bad)["P3_reproduces"] is False
    bad = copy.deepcopy(rep)
    bad["cells"][7]["both_fail"] = bad["cells"][7]["ml_fail"] + 1.0
    assert S.reanalyse(bad)["P2_counts_feasible"] is False
    bad = copy.deepcopy(rep)
    bad["plan"]["window"]["ml"] = [0.103, 0.118]
    bad["plan_fingerprint"] = S.plan_fingerprint(bad["plan"])  # self-consistent edit
    assert S.reanalyse(bad)["P1_registered_plan"] is False


class _ReachedEstimation(Exception):
    pass


@pytest.mark.parametrize(
    "edit",
    [
        {"ml_tie_mwpm_fail": 1},  # an MWPM failure on a tie, in a cell without ties
        {"both_fail": 37418.5},  # half a joint failure without a tie
        {"ml_ties": 2, "both_fail": 45488.0},  # exceeds the 45487 whole ML failures
        {"mwpm_fail": None},  # NaN of an ML-only run, as stored
    ],
)
def test_impossible_stored_counts_stop_before_any_estimate(edit, monkeypatch) -> None:
    """The marginals and Frechet bounds of the first three edits are fine; before the joint
    table was checked they reached the fits (cross-family review of PR #81)."""
    import json
    from pathlib import Path

    def reached(*_, **__):
        raise _ReachedEstimation

    monkeypatch.setattr(S, "_analyse", reached)
    monkeypatch.setattr(S, "ProcessPoolExecutor", reached)
    path = Path(__file__).resolve().parents[1] / "results" / "planar-fss-d31.json"
    rep = json.loads(path.read_text(encoding="utf-8"))

    def outcome(entry):
        try:
            return entry(rep)
        except (_ReachedEstimation, TypeError, ValueError) as exc:
            return type(exc)

    # positive control: the real counts pass
    assert outcome(S.reanalyse) is outcome(S.robustness) is _ReachedEstimation
    rep["cells"][0].update(edit)
    assert outcome(S.reanalyse) == {"P1_registered_plan": True, "P2_counts_feasible": False}
    assert outcome(S.robustness) is ValueError


@pytest.mark.parametrize("slope", [0.0, 2.0])
def test_data_without_threshold_is_undetermined(slope: float) -> None:
    """PR #81 review: a failure rate that does not depend on d has no crossing. Before the
    fix ``slope = 0`` gave p_c = 0.104 +- 0.003 although most refits were refused."""
    plan = copy.deepcopy(S.PLAN)
    plan["n_boot"], plan["models"] = 40, [[None, 5], [None, 9], [1.0, 5]]
    reasons = []
    for seed in range(5):
        rng = np.random.default_rng([seed, 1])
        cells = [
            DecoderCell(
                d, p, n, float(rng.binomial(n, 0.3 + slope * (p - 0.109))), 0, 1.0, 0.0, 0.0
            )
            for d in plan["ds"]
            for p in plan["ps"]
            for n in [plan["shots"][str(d)]]
        ]
        r = S.analyse_threshold(cells, which="ml", plan=plan, seed=seed)
        assert r["status"] == "undetermined" and "pc" not in r and "pc_err_total" not in r
        reasons.append(r["undetermined_reason"])
    assert "refits_refused" in reasons  # not only the point-fit gates


def test_reproduction_gate_compares_every_derived_field(monkeypatch) -> None:
    """Codex P2 (PR #81): only headline fields were compared, so an edited error budget or an
    edited model-rejection p-value passed."""
    monkeypatch.setattr(S, "_engines_agree", lambda: True)
    rep = _synthetic_report(monkeypatch)
    seen = 0

    def leaves(node, path=()):
        items = node.items() if isinstance(node, dict) else enumerate(node)
        for k, v in items:
            if isinstance(v, (dict, list)):
                yield from leaves(v, (*path, k))
            else:
                yield (*path, k), v

    fresh = copy.deepcopy(rep["analysis"])
    monkeypatch.setattr(S, "_analyse", lambda *_: fresh)  # deterministic; avoids refitting
    assert S.reanalyse(rep)["P3_reproduces"] is True
    for path, v in list(leaves(rep["analysis"])):
        bad = copy.deepcopy(rep)
        node = bad["analysis"]
        for k in path[:-1]:
            node = node[k]
        numeric = isinstance(v, (int, float)) and not isinstance(v, bool)
        node[path[-1]] = v * 1.001 + 1e-3 if numeric else "edited"
        assert S.reanalyse(bad)["P3_reproduces"] is False, path
        seen += 1
    assert seen > 100


@pytest.mark.parametrize("mode", ["--reanalyse", "--robustness"])
def test_cli_never_overwrites_its_source_report(mode, monkeypatch, tmp_path) -> None:
    """Codex P1 (PR #81): the default output path was the report itself."""
    import json

    monkeypatch.setattr(S, "_engines_agree", lambda: True)
    monkeypatch.setattr(S, "robustness", lambda rep, **_: {"ok": True})
    (tmp_path / "results").mkdir()
    src = tmp_path / "results" / "planar-fss-d31.json"
    src.write_text(json.dumps(_synthetic_report(monkeypatch)), encoding="utf-8")
    before = src.read_bytes()
    monkeypatch.chdir(tmp_path)
    assert S._main([mode, "results/planar-fss-d31.json"]) == 0
    assert src.read_bytes() == before
    suffix = "ci" if mode == "--reanalyse" else "robustness"
    assert (tmp_path / "results" / f"planar-fss-d31-{suffix}.json").is_file()
    with pytest.raises(SystemExit) as e:  # same file, spelled differently
        S._main([mode, str(src), "--json", "results/../results/planar-fss-d31.json"])
    assert e.value.code == 2 and src.read_bytes() == before
    new = tmp_path / "new" / "dir" / "out.json"
    seen = []
    monkeypatch.setattr(S, "robustness", lambda rep, **_: seen.append(new.parent.is_dir()) or {})
    assert S._main([mode, str(src), "--json", str(new)]) == 0 and new.is_file()
    assert seen == ([True] if mode == "--robustness" else [])  # created before the computation
    link = tmp_path / "results" / "link.json"
    link.hardlink_to(src)
    with pytest.raises(SystemExit) as e:  # another path, the same file
        S._main([mode, str(src), "--json", str(link)])
    assert e.value.code == 2 and src.read_bytes() == before


def test_each_gate_can_fail(monkeypatch) -> None:
    """P1 (grid), P4-P7: every gate has an input that turns exactly this kind of claim red."""
    monkeypatch.setattr(S, "_engines_agree", lambda: True)
    rep = _synthetic_report(monkeypatch)

    def gates(change=lambda r: None, analysis=None):
        r = copy.deepcopy(rep)
        change(r)
        with monkeypatch.context() as m:
            if analysis is not None:
                fresh = copy.deepcopy(rep["analysis"])
                analysis(fresh)
                m.setattr(S, "_analyse", lambda *_: fresh)
            return S.reanalyse(r)

    assert all(gates().values())

    def fewer_shots(r):  # fingerprint untouched, count table still feasible
        r["cells"][0]["shots"] -= 1

    assert gates(fewer_shots)["P1_registered_plan"] is False
    assert gates(lambda r: r["cells"].pop())["P1_registered_plan"] is False

    def tie_one_cell(r):  # both decoders fail on exactly the same samples
        c = r["cells"][3]
        c["mwpm_fail"] = c["both_fail"] = c["ml_fail"]

    assert gates(tie_one_cell)["P4_ml_beats_mwpm"] is False

    def far(a):
        a["ml"]["minus_literature_over_error"] = -3.1

    g = gates(analysis=far)
    assert g["P5_ml_literature"] is False and g["P6_mwpm_below_ml"] is True

    def close(a):  # MWPM below ML, but by less than three of its errors
        a["mwpm"]["pc"] = a["ml"]["pc"] - 2.9 * a["mwpm"]["pc_err_total"]

    g = gates(analysis=close)
    assert g["P6_mwpm_below_ml"] is False and g["P5_ml_literature"] is True

    def no_threshold(a):
        a["ml"] = {"status": "undetermined", "undetermined_reason": "refits_refused"}

    g = gates(analysis=no_threshold)
    assert g["P3_reproduces"] is g["P5_ml_literature"] is g["P6_mwpm_below_ml"] is False

    monkeypatch.setattr(S, "_engines_agree", lambda: False)
    assert gates()["P7_engines_agree"] is False


@pytest.mark.parametrize("engine", ["ml_decode_fails", "ml_decode_fails_fermion"])
@pytest.mark.parametrize("exchange", [False, True])
def test_engine_comparison_notices_deviating_samples(engine, exchange, monkeypatch) -> None:
    """One other outcome, or two exchanged ones, which leave the number of failures as it is."""
    real = getattr(S, engine)

    def deviating(code, errors, p):
        out = real(code, errors, p).copy()
        if (code.d, p) == (9, 0.109):
            i, j = np.flatnonzero(out == 0.0)[0], np.flatnonzero(out == 1.0)[0]
            out[i] = 1.0
            if exchange:
                out[j] = 0.0
                assert out.sum() == real(code, errors, p).sum()
        return out

    monkeypatch.setattr(S, engine, deviating)
    assert S._engines_agree() is False


@pytest.mark.parametrize(("a", "b"), [(0, False), (False, 0), (1.0, True), (True, 1.0)])
def test_a_truth_value_is_not_a_number(a, b) -> None:
    assert S._max_rel_diff({"x": a}, {"x": b}) == np.inf
    assert S._max_rel_diff({"x": a}, {"x": a}) == 0.0


@pytest.mark.parametrize("value", [math.inf, -math.inf, math.nan, pytest.param(10**400, id="huge")])
def test_a_non_finite_number_never_matches(value) -> None:
    """Codex P2 (PR #81): inf / inf is NaN, and ``max`` over the tree dropped it."""
    good = {"a": 1.0, "x": 0.1, "z": [2.0]}
    assert S._max_rel_diff(good, good) == 0.0
    assert S._max_rel_diff(good, {**good, "x": value}) == math.inf
    assert S._max_rel_diff({**good, "x": float("inf")}, {**good, "x": float("inf")}) == math.inf


def test_non_converged_fit_is_a_coverage_refusal(monkeypatch) -> None:
    """Codex P2 (PR #81): one failed leading fit raised KeyError and ended the whole study."""
    p, d, n = _design()
    truth = _truth(p, d)
    with monkeypatch.context() as m:
        real = S.optimize.least_squares

        def failed(*a, **k):
            r = real(*a, **k)
            r.success = False
            return r

        m.setattr(S.optimize, "least_squares", failed)
        bad = S.fit_scaling(p, d, truth, np.full(p.size, 1e-3))
    good = S.fit_scaling(p, d, truth, np.full(p.size, 1e-3))
    assert bad["reason"] == "optimizer_not_converged" and bad.keys() == good.keys()
    real_fit = S.fit_scaling

    calls = []

    def first_leading_fit_fails(*a, omega=None, **k):
        calls.append(omega)
        return bad if calls == [None] else real_fit(*a, omega=omega, **k)

    monkeypatch.setattr(S, "fit_scaling", first_leading_fit_fails)
    plan = {**S.PLAN, "models": [[None, 5], [1.0, 5]]}
    r = S.coverage_study(p, d, n, truth, PC, plan=plan, n_outer=4, seed=1)
    assert r["leading_order"]["refused"] == 1 and r["leading_order"]["coverage"] <= 0.75
    assert r["average"]["refused"] == 0


def test_engines_agree_sample_by_sample() -> None:
    assert S._engines_agree()


def test_committed_report_supports_the_published_numbers() -> None:
    """README/ROADMAP quote these numbers; an exchanged artefact must turn this red."""
    import json
    from pathlib import Path

    res = Path(__file__).resolve().parents[1] / "results"
    rep = json.loads((res / "planar-fss-d31.json").read_text(encoding="utf-8"))
    assert rep["plan_fingerprint"] == S.plan_fingerprint() and all(rep["gates"].values())
    ml, mw = rep["analysis"]["ml"], rep["analysis"]["mwpm"]
    assert (round(ml["pc"], 5), round(ml["pc_err_total"], 5)) == (0.10929, 0.00018)
    assert (round(mw["pc"], 5), round(mw["pc_err_total"], 5)) == (0.10288, 0.00011)
    lead = ml["models"]["M0(d>=5)"]
    assert lead["chi2_p_value"] < 0.01  # leading order is rejected by the data
    rob = json.loads((res / "planar-fss-d31-robustness.json").read_text(encoding="utf-8"))
    assert rob["plan_fingerprint"] == rep["plan_fingerprint"]
    v = [r["pc"] for r in rob["variants"] if r["decoder"] == "ml"]
    assert len(v) == 7 and max(abs(x - ml["pc"]) for x in v) < 2 * ml["pc_err_total"]


@pytest.mark.parametrize(
    "shift", [(0.0, 0.0), (0.002, 0.0), (-0.002, 0.0), (0.0, 0.5), (0.0, -0.5)]
)
def test_average_outside_its_own_interval_is_undetermined(shift, monkeypatch) -> None:
    """Issue #77: the bootstrap of the weighted mean must contain the weighted mean."""
    plan = copy.deepcopy(S.PLAN)
    plan["n_boot"], plan["models"] = 12, [[None, 5], [1.0, 5]]
    rng = np.random.default_rng(5)
    cells = [
        DecoderCell(
            d, p, n, float(rng.binomial(n, _truth(np.array(p), float(d)))), 0, 1.0, 0.0, 0.0
        )
        for d in plan["ds"]
        for p in plan["ps"]
        for n in [plan["shots"][str(d)]]
    ]
    real = S._bootstrap

    def shifted(*args):
        pcs, nus = real(*args)
        return pcs + shift[0], nus + shift[1]

    monkeypatch.setattr(S, "_bootstrap", shifted)
    r = S.analyse_threshold(cells, which="ml", plan=plan, seed=1)
    if shift == (0.0, 0.0):
        assert r["status"] == "estimated" and abs(r["pc"] - PC) < 0.002
    else:
        assert (r["status"], r["undetermined_reason"]) == ("undetermined", "point_outside_interval")
        assert "pc" not in r and "pc_err_total" not in r and "nu" not in r
