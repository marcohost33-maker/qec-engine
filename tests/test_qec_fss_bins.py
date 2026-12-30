"""Distanz-Bins + Leave-one-distance-out: Drift sichtbar machen (ohne Extras)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from adaptiverg_qec import qec_fss as f
from adaptiverg_qec import qec_fss_bins as b

_DS = (9, 15, 21, 27, 33)
_PS = tuple(float(x) for x in np.linspace(0.47, 0.53, 7))
_RESULTS = Path(__file__).resolve().parents[1] / "results"


def test_bins_are_nested_and_first_bin_is_the_full_fit():
    cells = f.repetition_fss_dataset(_DS, _PS, 50_000, 1)
    seq = b.distance_bin_sequence(cells, n_boot=60, seed=2)
    assert [x["d_min"] for x in seq["bins"]] == [9, 15, 21]
    assert [x["distances"] for x in seq["bins"]] == [
        [9, 15, 21, 27, 33],
        [15, 21, 27, 33],
        [21, 27, 33],
    ]
    assert [x["n_cells"] for x in seq["bins"]] == [35, 28, 21]
    full = f.fss_fit(cells)
    assert seq["bins"][0]["p_th"] == full["p_th"] and seq["bins"][0]["nu"] == full["nu"]
    assert all(x["determined"] for x in seq["bins"])
    assert seq["trend"]["delta"] == pytest.approx(seq["bins"][-1]["p_th"] - seq["bins"][0]["p_th"])


def test_bins_are_deterministic_in_the_seed():
    cells = f.repetition_fss_dataset(_DS, _PS, 50_000, 1)
    one = b.distance_bin_sequence(cells, n_boot=60, seed=2)
    two = b.distance_bin_sequence(cells, n_boot=60, seed=2)
    other = b.distance_bin_sequence(cells, n_boot=60, seed=3)
    assert json.dumps(one, sort_keys=True) == json.dumps(two, sort_keys=True)
    assert one["trend"]["ci"] != other["trend"]["ci"]


def test_known_drift_gives_a_significant_positive_trend_and_clean_data_does_not():
    """Beide Richtungen. Vorzeichen: Kurven durch 1/2 bei 1/2 + c/d mit Steigung ~ sqrt(d)
    kreuzen sich bei 1/2 - c/sqrt(d1 d2), die Kreuzungen steigen also mit d Richtung 1/2."""
    drifted = f.drifted_repetition_dataset(_DS, _PS, 50_000, 4, c=0.3)
    t = b.distance_bin_sequence(drifted, n_boot=100, seed=5)["trend"]
    assert t["determined"] and t["significant"] and t["delta"] > 0 and t["ci"][0] > 0
    alarms = 0
    for s in range(6):
        clean = f.repetition_fss_dataset(_DS, _PS, 50_000, 100 + s)
        alarms += bool(b.distance_bin_sequence(clean, n_boot=100, seed=5)["trend"]["significant"])
    assert alarms <= 2  # nominal 5 %; 3 von 6 waere p < 0.003


def test_paired_trend_ci_is_narrower_than_the_unpaired_combination():
    """Die Bins teilen Zellen; die gepaarte Differenz nutzt diese Korrelation."""
    cells = f.repetition_fss_dataset(_DS, _PS, 50_000, 1)
    seq = b.distance_bin_sequence(cells, n_boot=200, seed=2)
    first, last = seq["bins"][0], seq["bins"][-1]
    unpaired = float(
        np.hypot(first["p_th_ci"][1] - first["p_th_ci"][0], last["p_th_ci"][1] - last["p_th_ci"][0])
    )
    assert seq["trend"]["ci"][1] - seq["trend"]["ci"][0] < unpaired


def test_undetermined_trend_is_never_reported_as_not_significant():
    """Konstante Rate: kein Threshold bestimmbar -> significant ist None, nicht False."""
    cells = [f.Cell(d, p, 5_000, 50_000) for d in _DS for p in _PS]
    seq = b.distance_bin_sequence(cells, n_boot=50, seed=1)
    assert seq["trend"]["determined"] is False
    assert seq["trend"]["significant"] is None and seq["trend"]["ci"] is None
    assert seq["monotone_point_estimates"] == "undetermined"
    assert not any(x["determined"] for x in seq["bins"])


@pytest.mark.parametrize(
    "kwargs,needle",
    [
        ({"n_boot": 10}, "n_boot"),
        ({"min_distances": 1}, "min_distances"),
        ({"alpha": 0.0}, "alpha"),
        ({"min_distances": 5}, "distinct distances"),
    ],
)
def test_bin_sequence_rejects_bad_arguments(kwargs, needle):
    cells = f.repetition_fss_dataset(_DS, _PS, 1_000, 1)
    with pytest.raises(ValueError, match=needle):
        b.distance_bin_sequence(cells, **kwargs)


def test_leave_one_distance_out_matches_explicit_fits():
    cells = f.repetition_fss_dataset(_DS, _PS, 50_000, 1)
    loo = b.leave_one_distance_out(cells)
    assert [x["left_out_d"] for x in loo["fits"]] == list(_DS)
    for row in loo["fits"]:
        ref = f.fss_fit([c for c in cells if c.d != row["left_out_d"]])
        assert row["p_th"] == ref["p_th"]
    vals = [x["p_th"] for x in loo["fits"]]
    assert loo["complete"] and loo["half_range"] == pytest.approx((max(vals) - min(vals)) / 2)
    with pytest.raises(ValueError, match="3 distances"):
        b.leave_one_distance_out([c for c in cells if c.d in (9, 15)])


def test_incomplete_jackknife_reports_no_half_range():
    """Ein fehlgeschlagener Teilfit darf die Streuung nicht still verkleinern."""
    cells = f.repetition_fss_dataset(_DS, _PS, 50_000, 1)
    broken = [f.Cell(c.d, c.p, 5_000, c.n) if c.d != 9 else c for c in cells]
    loo = b.leave_one_distance_out(broken)
    assert not loo["complete"] and loo["half_range"] is None


def test_planar_loader_refuses_ties_and_non_integer_counts(tmp_path):
    good = {
        "cells": [{"d": 5, "p": 0.1, "shots": 100, "ml_fail": 7.0, "ml_ties": 0, "mwpm_fail": 9}]
    }
    path = tmp_path / "planar.json"
    path.write_text(json.dumps(good), encoding="utf-8")
    cells = b.load_planar_cells(path)
    assert cells["ml"] == [f.Cell(5, 0.1, 7, 100)] and cells["mwpm"] == [f.Cell(5, 0.1, 9, 100)]
    assert isinstance(cells["ml"][0].k, int)
    for patch in ({"ml_ties": 1}, {"ml_fail": 7.5}):
        bad = {"cells": [{**good["cells"][0], **patch}]}
        path.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(ValueError):
            b.load_planar_cells(path)


def test_committed_distance_bin_evidence_is_consistent_with_its_inputs():
    """Gate-Log zeigt auf genau die committeten Eingaben und alle Gates stehen auf PASS."""
    import hashlib

    path = _RESULTS / "qec-fss-distance-bins.json"
    if not path.is_file():
        pytest.skip("evidence artefact not present")
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert all(g["status"] == "PASS" for g in doc["gates"])
    assert {g["id"] for g in doc["gates"]} == {"B1", "B2", "B3", "B4", "B5", "B6"}
    for key, name in (("planar_ml", "planar-ml-threshold.json"), ("sweep", "qec-sweep-fss.json")):
        digest = hashlib.sha256((_RESULTS / name).read_bytes()).hexdigest()
        assert doc["inputs"][key]["sha256"] == digest
    # Die Punktschaetzer der Bins sind deterministisch: aus den Eingaben neu gerechnet.
    ml = b.load_planar_cells(_RESULTS / "planar-ml-threshold.json")["ml"]
    for row in doc["datasets"]["planar_ml"]["distance_bins"]["bins"]:
        fit = f.fss_fit([c for c in ml if c.d >= row["d_min"]])
        assert row["p_th"] == pytest.approx(fit["p_th"], abs=1e-9)


# --- Issue #77: Rand, Fenster und Punkt-im-Intervall gelten auch je Bin -----------------------


def test_single_event_never_determines_a_bin():
    ds, ps = (5, 7, 9, 11), (0.010, 0.015, 0.020, 0.025, 0.030)
    for event in ((5, 0.03), (9, 0.02), (11, 0.01)):
        cells = [f.Cell(d, p, int((d, p) == event), 1000) for d in ds for p in ps]
        seq = b.distance_bin_sequence(cells, n_boot=50, seed=1)
        assert all(x["p_th"] is None and not x["determined"] for x in seq["bins"])
        assert not seq["trend"]["determined"] and seq["trend"]["significant"] is None
        loo = b.leave_one_distance_out(cells)
        assert not loo["complete"] and loo["half_range"] is None and loo["p_th_min"] is None
        block = b._dataset_block(cells, n_boot=50, seed=1)  # ohne stat. CI: kein Absturz
        assert math.isnan(block["one_step_shifts"]["combined_half_width"])
        assert not b._analysis_valid(block)


@pytest.mark.parametrize("shift", [(0.0, 0.0), (0.01, 0.0), (0.0, 0.5)])
def test_bin_with_the_point_outside_its_interval_is_not_determined(monkeypatch, shift):
    cells = f.repetition_fss_dataset(_DS, _PS, 50_000, 21)
    real = b._refit

    def shifted(*args):
        res = real(*args)
        res.x = res.x + np.array(shift)
        return res

    monkeypatch.setattr(b, "_refit", shifted)
    seq = b.distance_bin_sequence(cells, n_boot=50, seed=1)
    assert all(x["determined"] == (shift == (0.0, 0.0)) for x in seq["bins"])


def test_cli_writes_strict_json_for_a_refused_threshold(monkeypatch, tmp_path):
    nan = float("nan")
    monkeypatch.setattr(b, "build_evidence", lambda *a, **k: {"gates": [], "p_th": nan, "ok": 0.5})
    path = tmp_path / "out.json"
    assert b.main(["--json", str(path)]) == 0
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["p_th"] is None and doc["ok"] == 0.5
