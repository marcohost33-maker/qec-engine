"""Inkrement 3.4: vorregistrierter Sweep-Plan (ohne Extras) + Stim-Pfad (mit [surface])."""

from __future__ import annotations

import functools
import json

import pytest

from adaptiverg_qec import qec_sweep as qs
from adaptiverg_qec import surface_decoder as sd

requires_surface = pytest.mark.skipif(
    not sd.HAVE_SURFACE, reason="needs the [surface] extras (stim + pymatching)"
)


def test_plan_roundtrip_and_fingerprint_stable():
    plan = qs.SweepPlan()
    again = qs.SweepPlan.from_dict(json.loads(json.dumps(plan.to_dict())))
    assert again == plan and again.fingerprint() == plan.fingerprint()


def test_cell_seeds_unique_and_bound_to_plan():
    plan = qs.SweepPlan()
    seeds = {plan.cell_seed(d, p) for d in plan.distances for p in plan.p_grid}
    assert len(seeds) == len(plan.distances) * len(plan.p_grid)
    other = qs.SweepPlan(shots_per_cell=plan.shots_per_cell + 1)
    assert other.cell_seed(5, 0.024) != plan.cell_seed(5, 0.024)
    with pytest.raises(ValueError):
        plan.cell_seed(13, 0.024)  # nicht registriert
    with pytest.raises(ValueError):
        plan.cell_seed(5, 0.025)


@pytest.mark.parametrize(
    "kw",
    [
        {"distances": (5,)},
        {"distances": (7, 5)},
        {"distances": (4, 6)},
        {"p_grid": (0.01, 0.02)},
        {"p_grid": (0.03, 0.02, 0.04)},
        {"p_grid": (0.0, 0.02, 0.04)},
        {"p_grid": (0.01, 0.02, float("nan"))},
        {"shots_per_cell": 0},
        {"stopping_rule": "sequential"},
        {"noise_model": "circuit"},
        {"n_boot": 10},
        {"base_seed": -1},
        {"alpha": 1.0},
        {"distances": (5, 7), "p_grid": (0.01, 0.02)},
    ],
)
def test_plan_validation_fail_closed(kw):
    with pytest.raises((TypeError, ValueError)):
        qs.SweepPlan(**kw)


def test_from_dict_requires_exact_keys():
    d = qs.SweepPlan().to_dict()
    with pytest.raises(ValueError):
        qs.SweepPlan.from_dict({k: v for k, v in d.items() if k != "shots_per_cell"})
    with pytest.raises(ValueError):
        qs.SweepPlan.from_dict({**d, "sneaky": 1})


def _fake_result(plan: qs.SweepPlan) -> dict:
    rows = [
        {"d": d, "p": p, "seed": plan.cell_seed(d, p), "k": 1, "n": plan.shots_per_cell}
        for d in plan.distances
        for p in plan.p_grid
    ]
    return {"plan": plan.to_dict(), "plan_fingerprint": plan.fingerprint(), "rows": rows}


def test_verify_result_detects_post_hoc_edits():
    plan = qs.SweepPlan()
    good = _fake_result(plan)
    assert qs.verify_result(good) == []

    edited = json.loads(json.dumps(good))
    edited["plan"]["p_grid"] = edited["plan"]["p_grid"][1:]
    assert qs.verify_result(edited)  # Fingerprint + Zellmenge

    dropped = json.loads(json.dumps(good))
    dropped["rows"] = dropped["rows"][1:]
    assert any("missing" in m for m in qs.verify_result(dropped))

    shots = json.loads(json.dumps(good))
    shots["rows"][0]["n"] += 1
    assert any("n=" in m for m in qs.verify_result(shots))

    seed = json.loads(json.dumps(good))
    seed["rows"][0]["seed"] += 1
    assert any("seed" in m for m in qs.verify_result(seed))

    assert qs.verify_result({"plan": {}})  # nicht rekonstruierbar


def test_verify_result_rejects_out_of_range_counts():
    plan = qs.SweepPlan()
    bad = _fake_result(plan)
    bad["rows"][0]["k"] = plan.shots_per_cell + 1
    assert any("outside" in m for m in qs.verify_result(bad))
    bad["rows"][0]["k"] = True  # bool ist kein Zaehler
    assert any("outside" in m for m in qs.verify_result(bad))


def test_verify_result_refits_stored_point_estimate():
    good = _smooth_fss_result()  # glatte FSS-Kurve mit p_th = 0.029, nu = 1.2
    assert qs.verify_result(good) == []
    edited = json.loads(json.dumps(good))
    edited["rows"][3]["k"] += 400  # Zaehler geschoent, Punktschaetzung nicht nachgezogen
    assert any("refit" in m for m in qs.verify_result(edited))
    nudged = json.loads(json.dumps(good))
    nudged["fss"]["point"]["p_th"] += 1e-4  # p_th geschoent
    assert any("refit" in m for m in qs.verify_result(nudged))


def _full_fss(plan: qs.SweepPlan, rows: list[dict]) -> dict:
    """Der FSS-Block so, wie run_sweep ihn schreibt (Seed, n_boot, alpha aus dem Plan)."""
    from adaptiverg_qec.qec_fss import Cell, fss_bootstrap

    return fss_bootstrap(
        [Cell(r["d"], r["p"], r["k"], r["n"]) for r in rows],
        n_boot=plan.n_boot,
        seed=plan.bootstrap_seed(),
        alpha=plan.alpha,
    )


@functools.cache
def _smooth_fss_result_json() -> str:
    import numpy as np

    plan = qs.SweepPlan()
    good = _fake_result(plan)
    rng = np.random.Generator(np.random.Philox(3))
    for r in good["rows"]:
        x = (r["p"] - 0.029) * r["d"] ** (1 / 1.2)
        r["k"] = int(rng.binomial(r["n"], 0.1 + 0.5 * x))
    good["fss"] = _full_fss(plan, good["rows"])
    return json.dumps(good)


def _smooth_fss_result() -> dict:
    return json.loads(_smooth_fss_result_json())


@pytest.mark.parametrize(
    "key,value",
    [
        ("p_th", float("nan")),
        ("p_th", float("inf")),
        ("p_th", None),
        ("p_th", "AS_STRING"),  # exakt der richtige Wert, aber als Text
        ("p_th", True),
        ("nu", float("nan")),
        ("nu", "AS_STRING"),
    ],
)
def test_verify_result_non_finite_or_foreign_estimate_fails_closed(key, value):
    # Frueher: `abs(refit - nan) > tol` ist False -> ein p_th=NaN bestand still.
    good = _smooth_fss_result()
    assert qs.verify_result(good) == []  # Positivkontrolle: dieselbe Datei ohne Eingriff
    bad = json.loads(json.dumps(good))
    if value == "AS_STRING":  # staerkster Faelscher: ein float()-Coercer liesse ihn durch
        value = repr(good["fss"]["point"][key])
    bad["fss"]["point"][key] = value
    assert any("refit" in m and key in m for m in qs.verify_result(bad))


@pytest.mark.parametrize("drop", ["p_th", "nu"])
def test_verify_result_missing_estimate_key_fails_closed(drop):
    good = _smooth_fss_result()
    bad = json.loads(json.dumps(good))
    del bad["fss"]["point"][drop]
    assert any("refit" in m and drop in m for m in qs.verify_result(bad))


def test_verify_result_fss_block_without_point_fails_closed():
    good = _smooth_fss_result()
    bad = json.loads(json.dumps(good))
    del bad["fss"]["point"]
    assert any("point estimate is missing" in m for m in qs.verify_result(bad))
    # Kein fss-Block = keine FSS-Behauptung: nur Zellen werden geprueft (unveraendert).
    del bad["fss"]
    assert qs.verify_result(bad) == []


@pytest.mark.parametrize("rows", [None, "x", [{"d": 5, "p": 0.024}], [42], {"d": 5}])
def test_verify_result_malformed_rows_fail_closed_without_crash(rows):
    bad = _fake_result(qs.SweepPlan())
    bad["rows"] = rows
    problems = qs.verify_result(bad)
    assert any("rows malformed" in m for m in problems)


def test_verify_result_rejects_non_object():
    assert qs.verify_result([]) == ["result is not a JSON object"]


def test_committed_sweep_artifact_passes_hardened_verify():
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "results" / "qec-sweep-fss.json"
    sweep = json.loads(path.read_text(encoding="utf-8"))["sweep"]
    strict = {"registered_fingerprint": qs.REGISTERED_PLAN_FINGERPRINT, "require_fss": True}
    assert qs.verify_result(sweep, **strict) == []
    nan = json.loads(json.dumps(sweep))
    nan["fss"]["point"]["p_th"] = float("nan")
    assert qs.verify_result(nan) != []


def _committed_sweep_without_intervals() -> dict:
    """Das committete Artefakt OHNE die gespeicherten Zell-Intervalle. Deren Pruefung ist
    exakte Gleichheit auf scipy-Quantilen und weicht auf Windows um wenige ulp ab (gemessen
    2026-12-04: jeffreys 0.058868554202582586 vs. gespeichert ...565); sie endet vor dem
    CI-Block. Die Tests hier zielen nur auf die CI-Pruefung."""
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "results" / "qec-sweep-fss.json"
    sweep = json.loads(path.read_text(encoding="utf-8"))["sweep"]
    for r in sweep["rows"]:
        r.pop("intervals")
    return sweep


@pytest.mark.parametrize("key", ["p_th_ci", "nu_ci"])
@pytest.mark.parametrize(("factor", "accepted"), [(0.9, True), (1.1, False)])
def test_ci_tolerance_upper_bound_is_pinned(key, factor, accepted):
    """Pflichttest 6: eine Abweichung knapp UEBER der CI-Toleranz ist ein Befund, knapp
    darunter nicht. Der gemessene Rundungsboden (nu_ci 1.6e-8, p_th_ci 2.9e-12) liegt weit
    unter den 10 % Abstand zur Grenze; ein 1000x lockerer Wert faellt hier auf. Die Grenze
    steht bewusst hier im Test und wird NICHT aus ``qs._CI_TOL`` gelesen -- sonst wanderte
    der Test mit jeder Lockerung mit und waere blind."""
    sweep = _committed_sweep_without_intervals()
    rtol, atol = {"p_th_ci": (3e-8, 1e-12), "nu_ci": (1e-6, 1e-12)}[key]
    lo = sweep["fss"][key][0]
    sweep["fss"][key][0] = lo + factor * (atol + rtol * abs(lo))
    problems = qs.verify_result(sweep, require_fss=True)
    if accepted:
        assert problems == []
    else:
        assert len(problems) == 1 and problems[0].startswith(f"stored {key}=")


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_ci_check_rejects_non_finite_endpoints(bad):
    sweep = _committed_sweep_without_intervals()
    sweep["fss"]["nu_ci"][1] = bad
    problems = qs.verify_result(sweep, require_fss=True)
    assert len(problems) == 1 and problems[0].startswith("stored nu_ci=")


def test_matches_fails_closed_on_non_finite_operands():
    inf, nan = float("inf"), float("nan")
    assert qs._matches(1.0, 1.0 + 1e-7, 0.0, rtol=1e-6)  # Positivkontrolle
    assert not qs._matches(1.0, 1.0 + 1e-5, 0.0, rtol=1e-6)
    # Mit rtol > 0 waere die Grenze sonst inf und inf <= inf ein Freipass.
    for s, e in ((inf, inf), (1.0, inf), (inf, 1.0), (nan, 1.0), (1.0, nan), (-inf, -inf)):
        assert not qs._matches(s, e, 1e-9, rtol=1e-6)


def test_analysis_streams_are_domain_separated():
    plan = qs.SweepPlan()
    cell_seeds = {plan.cell_seed(d, p) for d in plan.distances for p in plan.p_grid}
    a, b = plan.stream_seed("fss-bootstrap"), plan.stream_seed("fss-systematics")
    assert a != b and a not in cell_seeds and b not in cell_seeds
    assert plan.bootstrap_seed() == a
    with pytest.raises(ValueError):
        plan.stream_seed("other")


def test_rows_hash_ignores_seed_field():
    plan = qs.SweepPlan()
    a = _fake_result(plan)["rows"]
    b = [{**r, "seed": 0} for r in a]
    assert qs.rows_hash(a) == qs.rows_hash(b)
    c = [{**a[0], "k": 2}, *a[1:]]
    assert qs.rows_hash(a) != qs.rows_hash(c)


@requires_surface
def test_bitflip_circuit_has_no_depolarizing_noise():
    c = qs.build_circuit("phenomenological-bitflip", "z", 5, 0.03)
    text = str(c)
    assert "DEPOLARIZE" not in text
    assert "X_ERROR(0.03)" in text
    assert "DEPOLARIZE1(0.03)" in str(qs.build_circuit("stim-depolarizing", "z", 5, 0.03))


@requires_surface
def test_bitflip_channel_is_basis_dual():
    # Z-Memory sieht nur X-Komponenten, X-Memory nur Z-Komponenten.
    zc = str(qs.build_circuit("phenomenological-bitflip", "z", 3, 0.03))
    xc = str(qs.build_circuit("phenomenological-bitflip", "x", 3, 0.03))
    assert "Z_ERROR" not in zc and "X_ERROR(0.03)" in zc
    assert xc.count("Z_ERROR(0.03)") >= 2  # Datenfehler je Runde + Messflip vor MX
    k_z = qs.decode_cell("phenomenological-bitflip", "z", 5, 0.03, 10_000, 1)
    k_x = qs.decode_cell("phenomenological-bitflip", "x", 5, 0.03, 10_000, 2)
    # Gleiche Statistik (rotated code ist X/Z-symmetrisch); der alte Fehler gab ~1/16.
    assert abs(qs._two_proportion_z(k_z, k_x, 10_000)) < 4.0


@requires_surface
def test_invalid_basis_rejected():
    with pytest.raises(ValueError):
        qs.build_circuit("phenomenological-bitflip", "y", 3, 0.03)


@requires_surface
@pytest.mark.parametrize("basis", ["x", "z"])
def test_zero_noise_oracle(basis):
    assert qs.decode_cell("phenomenological-bitflip", basis, 5, 1e-12, 500, 1) == 0


@requires_surface
def test_small_sweep_reproducible_and_verifiable():
    plan = qs.SweepPlan(
        distances=(3, 5), p_grid=(0.02, 0.03, 0.04), shots_per_cell=1_000, n_boot=50
    )
    a = qs.run_sweep(plan)
    b = qs.run_sweep(qs.SweepPlan.from_dict(json.loads(json.dumps(plan.to_dict()))))
    assert qs.rows_hash(a["rows"]) == qs.rows_hash(b["rows"])
    assert qs.verify_result(a) == []
    assert a["fss"]["n_boot"] == 50
    assert set(a["systematics"]) >= {"shifts", "case_resampling", "combined_half_width"}


# --- Review 2026-12-02: was verify_result vorher durchliess ------------------------


def test_registered_fingerprint_is_pinned_outside_the_result():
    """Der Standardplan hat genau den im Quelltext festgehaltenen Fingerprint. Aendert jemand
    Gitter, Shots, Modell oder Seed des Standardplans, faellt DIESER Test -- die Konstante
    darf nur zusammen mit einer neuen, dokumentierten Registrierung wandern."""
    assert qs.SweepPlan().fingerprint() == qs.REGISTERED_PLAN_FINGERPRINT
    assert qs.REGISTERED_PLAN_FINGERPRINT.startswith("babf51d36adf057c")


def _forged_trimmed(good: dict) -> dict:
    """Gitter nachtraeglich gekuerzt, ALLES Abgeleitete konsistent neu gerechnet."""
    plan = qs.SweepPlan.from_dict(good["plan"])
    forged_plan = qs.SweepPlan.from_dict(
        {**plan.to_dict(), "distances": list(plan.distances[1:]), "p_grid": plan.p_grid[1:-1]}
    )
    keep = {(d, p) for d in forged_plan.distances for p in forged_plan.p_grid}
    rows = [
        {**r, "seed": forged_plan.cell_seed(r["d"], r["p"])}
        for r in good["rows"]
        if (r["d"], r["p"]) in keep
    ]
    return {
        "plan": forged_plan.to_dict(),
        "plan_fingerprint": forged_plan.fingerprint(),
        "rows": rows,
        "fss": _full_fss(forged_plan, rows),
    }


def test_trimmed_grid_with_rederived_fingerprint_needs_the_external_fingerprint():
    forged = _forged_trimmed(_smooth_fss_result())
    # Ehrlich festgehalten: die Selbstkonsistenz-Pruefung KANN das nicht erkennen ...
    assert qs.verify_result(forged) == []
    # ... der ausserhalb der Datei festgehaltene Fingerprint schon.
    problems = qs.verify_result(forged, registered_fingerprint=qs.REGISTERED_PLAN_FINGERPRINT)
    assert any("not the registered plan" in m for m in problems)
    # Positivkontrolle: der unveraenderte Lauf besteht mit demselben Fingerprint.
    good = _smooth_fss_result()
    assert qs.verify_result(good, registered_fingerprint=qs.REGISTERED_PLAN_FINGERPRINT) == []


@pytest.mark.parametrize(
    "edit,needle",
    [
        (lambda r: r["fss"].__setitem__("p_th_ci", [0.02912, 0.02913]), "p_th_ci"),
        (lambda r: r["fss"].__setitem__("nu_ci", [1.19, 1.20]), "nu_ci"),
        (lambda r: r["fss"].__setitem__("p_th_ci", None), "p_th_ci"),
        (lambda r: r["fss"].__setitem__("seed", 1), "fss.seed"),
        (lambda r: r["fss"].__setitem__("n_boot", 7), "fss.n_boot"),
        (lambda r: r["fss"].__setitem__("alpha", 0.5), "fss.alpha"),
        (lambda r: r["fss"]["point"].__setitem__("chi2_per_dof", 0.01), "chi2_per_dof"),
        (lambda r: r["fss"]["point"].__setitem__("chi2_p_value", 1.0), "chi2_p_value"),
        (lambda r: r["fss"]["point"].__setitem__("dof", 99), "dof"),
    ],
)
def test_verify_result_checks_the_whole_fss_block(edit, needle):
    bad = _smooth_fss_result()
    edit(bad)
    assert any(needle in m for m in qs.verify_result(bad))


def test_verify_result_checks_derived_row_fields():
    from adaptiverg_qec.qec_fss import intervals

    plan = qs.SweepPlan()
    good = _fake_result(plan)
    for r in good["rows"]:
        r["p_logical"] = r["k"] / r["n"]
        r["intervals"] = intervals(r["k"], r["n"], plan.alpha)
    assert qs.verify_result(json.loads(json.dumps(good))) == []  # ueberlebt den JSON-Roundtrip
    bad = json.loads(json.dumps(good))
    bad["rows"][0]["p_logical"] = 0.5
    assert any("p_logical" in m for m in qs.verify_result(bad))
    bad = json.loads(json.dumps(good))
    bad["rows"][0]["intervals"]["wilson"] = [0.0, 0.0]
    assert any("intervals" in m for m in qs.verify_result(bad))


@pytest.mark.parametrize("field,value", [("d", 5.0), ("n", 50000.0), ("seed", "1"), ("p", 1)])
def test_verify_result_type_checks_rows_with_and_without_fss(field, value):
    """d=5.0 lief ohne fss-Block durch und warf mit fss-Block ein ValueError."""
    for base in (_fake_result(qs.SweepPlan()), _smooth_fss_result()):
        base["rows"][0][field] = value
        assert any("rows malformed" in m for m in qs.verify_result(base))


def test_require_fss_rejects_a_result_without_fss_block():
    good = _fake_result(qs.SweepPlan())
    assert qs.verify_result(good) == []
    assert qs.verify_result(good, require_fss=True) == ["fss block missing"]


@requires_surface
def test_replay_detects_an_edited_count_that_verify_cannot_see():
    """Zaehler geaendert und der FSS-Block konsistent neu gerechnet: verify_result besteht
    (dokumentierte Grenze), der Replay der Zelle nicht."""
    plan = qs.SweepPlan.from_dict(
        {**qs.SweepPlan().to_dict(), "distances": [5, 7], "shots_per_cell": 2_000, "n_boot": 50}
    )
    res = qs.run_sweep(plan)
    cell = (res["rows"][0]["d"], res["rows"][0]["p"])
    assert qs.replay_mismatches(res, [cell]) == []
    forged = json.loads(json.dumps(res))
    forged["rows"][0]["k"] += 40
    forged["rows"][0]["p_logical"] = forged["rows"][0]["k"] / forged["rows"][0]["n"]
    from adaptiverg_qec.qec_fss import intervals

    forged["rows"][0]["intervals"] = intervals(forged["rows"][0]["k"], plan.shots_per_cell)
    forged["fss"] = json.loads(json.dumps(_full_fss(plan, forged["rows"])))
    assert qs.verify_result(forged) == []
    assert any("replay gives" in m for m in qs.replay_mismatches(forged, [cell]))
    assert qs.replay_mismatches(res, [(99, 0.5)]) == ["cell (99, 0.5) not in result"]


# --- Issue #77: ein unbestimmter FSS-Block ist konsistent, aber keine Schwelle -------------


def _single_event_result() -> dict:
    plan = qs.SweepPlan.from_dict({**qs.SweepPlan().to_dict(), "n_boot": 50})
    res = _fake_result(plan)
    for r in res["rows"]:
        r["k"] = int((r["d"], r["p"]) == (7, 0.028))
    res["fss"] = _full_fss(plan, res["rows"])
    return res


def test_undetermined_block_is_consistent_but_never_a_threshold():
    from adaptiverg_qec.rbim_fss import _json_safe

    res = _single_event_result()
    assert res["fss"]["status"] == "undetermined"
    for form in (res, json.loads(json.dumps(_json_safe(res), allow_nan=False))):
        assert qs.verify_result(form) == []
        problems = qs.verify_result(form, require_fss=True)
        assert len(problems) == 1 and "no threshold" in problems[0]
    # Positivkontrolle: eine echte Schwelle besteht mit require_fss.
    assert qs.verify_result(_smooth_fss_result(), require_fss=True) == []


@pytest.mark.parametrize(
    "edit",
    [
        lambda s: s["point"].__setitem__("p_th", 0.028),
        lambda s: s["point"].__setitem__("nu", 1.5),
        lambda s: s["point"].__setitem__("p_th", "0.028"),
        lambda s: s.__setitem__("p_th_ci", [0.0279, 0.0281]),
        lambda s: s.__setitem__("nu_ci", [1.4, 1.6]),
        lambda s: s.__setitem__("undetermined_reason", "refits_refused"),
        lambda s: s["point"].__setitem__("status", "estimated"),
        lambda s: s.__setitem__("status", "estimated"),
        lambda s: s.pop("status"),  # Format vor #77: behauptet eine Schwelle
    ],
)
def test_undetermined_block_must_not_name_values(edit):
    res = _single_event_result()
    edit(res["fss"])
    assert qs.verify_result(res) != []


@pytest.mark.parametrize("which", ["block", "point"])
def test_a_real_threshold_cannot_be_declared_undetermined(which):
    res = _smooth_fss_result()
    target = res["fss"] if which == "block" else res["fss"]["point"]
    target.update(status="undetermined", undetermined_reason="refits_refused")
    if which == "block":
        res["fss"].update(p_th_ci=None, nu_ci=None)
        res["fss"]["point"].update(p_th=None, nu=None)
    assert any("status" in m for m in qs.verify_result(res))


def test_old_block_whose_refits_are_refused_is_a_finding(monkeypatch):
    """Alter Block ohne status, Punktfit stimmt, aber der Bootstrap traegt kein Intervall."""
    res = _smooth_fss_result()
    res["fss"].update(p_th_ci=None, nu_ci=None)
    for block in (res["fss"], res["fss"]["point"]):
        del block["status"], block["undetermined_reason"]
    boot = {"status": "undetermined", "undetermined_reason": "refits_refused"}
    monkeypatch.setattr(
        qs, "fss_bootstrap", lambda *a, **k: {**boot, "p_th_ci": None, "nu_ci": None}
    )
    assert any("status" in m for m in qs.verify_result(res))


def test_cli_writes_strict_json_for_a_refused_threshold(monkeypatch, tmp_path):
    nan = float("nan")
    monkeypatch.setattr(qs, "build_evidence", lambda **k: {"gates": [], "p_th": nan, "ok": 0.5})
    path = tmp_path / "out.json"
    assert qs.main(["--json", str(path)]) == 0
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["p_th"] is None and doc["ok"] == 0.5
