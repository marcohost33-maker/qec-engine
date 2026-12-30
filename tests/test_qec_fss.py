"""Inkrement 3.4: Binomial-Intervalle, exakte Coverage, FSS-Fit + Bootstrap (ohne Extras)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import stats

from adaptiverg_qec import qec_fss as f

# --- Intervalle ----------------------------------------------------------------


@pytest.mark.parametrize("k,n", [(0, 10), (1, 10), (5, 10), (10, 10), (0, 50_000), (37, 50_000)])
def test_wilson_is_score_test_inversion(k, n):
    z = stats.norm.ppf(0.975)
    lo, hi = f.wilson_interval(k, n)
    for edge in (lo, hi):
        if 0.0 < edge < 1.0:
            # Auf dem Rand ist der Score-Test genau auf dem Niveau: |ph-p| = z*sqrt(p(1-p)/n).
            assert abs(k / n - edge) == pytest.approx(
                z * math.sqrt(edge * (1 - edge) / n), rel=1e-9
            )


@pytest.mark.parametrize("k,n", [(1, 10), (5, 10), (37, 50_000)])
def test_jeffreys_equals_beta_quantiles(k, n):
    lo, hi = f.jeffreys_interval(k, n)
    ref = stats.beta(k + 0.5, n - k + 0.5)
    assert lo == pytest.approx(ref.ppf(0.025), abs=1e-14)
    assert hi == pytest.approx(ref.ppf(0.975), abs=1e-14)


_EDGE_KN = [(0, 1), (1, 1), (0, 10), (1, 10), (9, 10), (10, 10), (0, 50_000), (50_000, 50_000)]


@pytest.mark.parametrize("alpha", [0.01, 0.05, 0.32])
@pytest.mark.parametrize("k,n", _EDGE_KN + [(37, 50_000), (2500, 50_000)])
def test_intervals_match_scipy_binomtest_and_beta_quantiles(k, n, alpha):
    """Unabhaengiges Orakel: scipy.stats.binomtest (Wilson ohne Stetigkeitskorrektur,
    'exact' = Clopper-Pearson) und Beta-Quantile fuer Jeffreys, inkl. k=0 / k=n / n=1."""
    from adaptiverg_qec.qec_decoder_ab import clopper_pearson

    ci = stats.binomtest(k, n).proportion_ci(confidence_level=1 - alpha, method="wilson")
    w = f.wilson_interval(k, n, alpha)
    assert w[0] == pytest.approx(ci.low, abs=1e-12)
    assert w[1] == pytest.approx(ci.high, abs=1e-12)

    ex = stats.binomtest(k, n).proportion_ci(confidence_level=1 - alpha, method="exact")
    cp = clopper_pearson(k, n, alpha)
    assert cp[0] == pytest.approx(ex.low, abs=1e-12)
    assert cp[1] == pytest.approx(ex.high, abs=1e-12)

    j = f.jeffreys_interval(k, n, alpha)
    beta = stats.beta(k + 0.5, n - k + 0.5)
    assert j[0] == (0.0 if k == 0 else pytest.approx(beta.ppf(alpha / 2), abs=1e-14))
    assert j[1] == (1.0 if k == n else pytest.approx(beta.ppf(1 - alpha / 2), abs=1e-14))
    # Ordnung + Einschluss der Punktschaetzung bei allen drei gueltigen Intervallen.
    for lo, hi in (w, cp, j):
        assert 0.0 <= lo <= k / n <= hi <= 1.0


def test_boundary_conventions_and_wald_degeneracy():
    assert f.jeffreys_interval(0, 100)[0] == 0.0
    assert f.jeffreys_interval(100, 100)[1] == 1.0
    assert f.wilson_interval(0, 100)[1] > 0.0  # nicht entartet bei k=0
    assert f.wald_interval(0, 100) == (0.0, 0.0)  # genau der Defekt, den F2 zeigt


@pytest.mark.parametrize("bad", [(-1, 10), (11, 10), (0, 0), (1.5, 10), (True, 10)])
def test_interval_inputs_fail_closed(bad):
    with pytest.raises((TypeError, ValueError)):
        f.wilson_interval(*bad)


def test_exact_coverage_matches_brute_force_sum():
    n, p = 30, 0.07
    lo_hi = [f.wilson_interval(k, n) for k in range(n + 1)]
    ref = sum(stats.binom.pmf(k, n, p) for k, (lo, hi) in enumerate(lo_hi) if lo <= p <= hi)
    assert f.exact_coverage("wilson", n, p) == pytest.approx(ref, abs=1e-14)


def test_exact_coverage_rare_events_two_sided():
    grid = np.geomspace(2e-5, 2e-3, 9)
    wilson = np.mean([f.exact_coverage("wilson", 20_000, float(p)) for p in grid])
    wald = np.mean([f.exact_coverage("wald", 20_000, float(p)) for p in grid])
    cp_min = min(f.exact_coverage("clopper_pearson", 20_000, float(p)) for p in grid)
    assert 0.93 < wilson < 0.97
    assert wald < 0.85
    assert cp_min >= 0.95


@pytest.mark.parametrize("p", [0.0, 1.0, -0.1, float("nan")])
def test_exact_coverage_rejects_degenerate_p(p):
    with pytest.raises(ValueError):
        f.exact_coverage("wilson", 100, p)


def test_exact_coverage_unknown_method():
    with pytest.raises(ValueError):
        f.exact_coverage("agresti", 100, 0.1)


# --- FSS ------------------------------------------------------------------------

DS = (9, 15, 21, 27)
PG = tuple(float(x) for x in np.linspace(0.47, 0.53, 7))


def test_nu_oracle_closed_form():
    # d=3: 3*C(2,1)/4 = 1.5 ; asymptotisch sqrt(2d/pi).
    assert f._rep_slope_at_half(3) == pytest.approx(1.5, abs=1e-14)
    assert f._rep_slope_at_half(401) == pytest.approx(math.sqrt(2 * 401 / math.pi), rel=2e-3)
    nu = f.repetition_nu_oracle(DS)["nu_effective"]
    assert 2.0 < nu < 2.15


def test_noiseless_oracle_fit_recovers_exact_threshold():
    # Unendlich viele Shots: k/n = exaktes p_L. Der Fit muss p_th=1/2 praktisch exakt treffen.
    n = 10**9
    cells = [f.Cell(d, p, round(f.logical_error_rate_exact(d, p) * n), n) for d in DS for p in PG]
    fit = f.fss_fit(cells)
    assert fit["p_th"] == pytest.approx(0.5, abs=2e-4)
    assert fit["p_th_in_window"] and not fit["at_parameter_bound"]


def test_bootstrap_ci_covers_oracle_and_is_reproducible():
    cells = f.repetition_fss_dataset(DS, PG, 50_000, 11)
    a = f.fss_bootstrap(cells, n_boot=100, seed=3)
    b = f.fss_bootstrap(cells, n_boot=100, seed=3)
    assert a == b
    assert a["p_th_ci"][0] <= 0.5 <= a["p_th_ci"][1]
    nu = f.repetition_nu_oracle(DS)["nu_effective"]
    assert a["nu_ci"][0] <= nu <= a["nu_ci"][1]
    assert a["fit_success_fraction"] == 1.0
    assert [c["d_pair"] for c in a["crossings"]] == [[9, 15], [15, 21], [21, 27]]


def test_dataset_cells_have_independent_streams():
    cells = f.repetition_fss_dataset((9, 15), (0.5, 0.5 + 1e-9, 0.5 + 2e-9), 10_000, 1)
    ks = [c.k for c in cells]
    assert len(set(ks)) > 1  # gleiche Rate, eigene Streams -> verschiedene Ziehungen


def test_negative_control_no_crossing_is_flagged():
    rng = np.random.Generator(np.random.Philox(5))
    cells = [
        f.Cell(d, p, int(rng.binomial(50_000, p * (1 + 0.05 * d))), 50_000)
        for d in (5, 7, 9)
        for p in (0.1, 0.12, 0.14, 0.16)
    ]
    assert all(c["crossing"] is None for c in f.pairwise_crossings(cells))
    fit = f.fss_fit(cells)
    assert (not fit["p_th_in_window"]) or fit["at_parameter_bound"] or fit["chi2_p_value"] < 1e-3


def test_pairwise_crossing_linear_interpolation():
    cells = [
        f.Cell(3, 0.1, 10, 100),
        f.Cell(3, 0.2, 20, 100),
        f.Cell(5, 0.1, 5, 100),
        f.Cell(5, 0.2, 25, 100),
    ]
    # diff = -0.05 bei 0.1, +0.05 bei 0.2 -> Kreuzung genau 0.15
    assert f.pairwise_crossings(cells)[0]["crossing"] == pytest.approx(0.15)


@pytest.mark.parametrize(
    "cells",
    [
        [f.Cell(3, 0.1, 1, 10)] * 5,  # zu wenige Zellen
        [f.Cell(3, 0.1 + 0.01 * i, 1, 10) for i in range(6)],  # nur eine Distanz
        [f.Cell(3 + 2 * (i % 3), 0.1 + 0.01 * (i % 2), 1, 10) for i in range(6)],  # 2 p-Werte
    ],
)
def test_fss_fit_rejects_underdetermined_grids(cells):
    with pytest.raises(ValueError):
        f.fss_fit(cells)


@pytest.mark.parametrize(
    "kw",
    [
        {"d": 0, "p": 0.1, "k": 0, "n": 1},
        {"d": 3, "p": 0.0, "k": 0, "n": 1},
        {"d": 3, "p": 0.1, "k": 2, "n": 1},
    ],
)
def test_cell_validation(kw):
    with pytest.raises(ValueError):
        f.Cell(**kw)


# --- Systematik ------------------------------------------------------------------


def test_systematics_two_sided():
    clean = f.fss_systematics(f.repetition_fss_dataset(DS, PG, 50_000, 11), n_boot=60, seed=6)
    assert not clean["any_significant_shift"]
    drift = f.fss_systematics(
        f.drifted_repetition_dataset(DS, PG, 50_000, 12, c=0.3), n_boot=60, seed=7
    )
    assert drift["shifts"]["drop_smallest_d"]["significant"]
    assert drift["shifts"]["drop_smallest_d"]["delta"] > 0  # Richtung: ohne d_min hoeher


def test_no_drift_verdict_fails_closed_when_every_paired_refit_fails(monkeypatch):
    cells = f.repetition_fss_dataset(DS, PG, 50_000, 11)
    clean = f.fss_systematics(cells, n_boot=50, seed=6)
    assert clean["undetermined_shifts"] == [] and f.no_drift_verdict(clean)  # Positivkontrolle

    real = f._fit_core

    def broken(d, p, y, w, starts, bounds):  # Bootstrap-Refits (ein Warmstart) scheitern
        return None if len(starts) == 1 else real(d, p, y, w, starts, bounds)

    monkeypatch.setattr(f, "_fit_core", broken)
    blind = f.fss_systematics(cells, n_boot=50, seed=6)
    assert not blind["any_significant_shift"]  # genau die alte, blinde Lesart
    assert blind["undetermined_shifts"] == sorted(blind["shifts"])
    assert not f.no_drift_verdict(blind)


def test_no_drift_verdict_fails_closed_when_a_variant_fit_fails(monkeypatch):
    """Codex P2 (PR #76): scheitert der Fit einer angeforderten Variante (Shift None), fehlt
    der Vergleich -- er ist unbestimmt und darf kein Driftfrei-Urteil tragen, auch wenn die
    uebrigen Shifts nicht signifikant sind."""
    cells = f.repetition_fss_dataset(DS, PG, 50_000, 11)
    clean = f.fss_systematics(cells, n_boot=50, seed=6)
    # Positivkontrolle: alle Varianten anpassbar -> Urteil wie bisher.
    assert all(v is not None for v in clean["variants"].values())
    assert clean["undetermined_shifts"] == [] and f.no_drift_verdict(clean)

    real, d_max = f._fit_core, max(DS)

    def no_largest_d(d, p, y, w, starts, bounds):  # nur Fits mit Default-Starts ohne d_max
        if len(starts) > 1 and d.max() < d_max:
            return None
        return real(d, p, y, w, starts, bounds)

    monkeypatch.setattr(f, "_fit_core", no_largest_d)
    out = f.fss_systematics(cells, n_boot=50, seed=6)
    assert out["variants"]["drop_largest_d"] is None and out["shifts"]["drop_largest_d"] is None
    rest = {k: s for k, s in out["shifts"].items() if k != "drop_largest_d"}
    assert rest == {k: clean["shifts"][k] for k in rest}  # die anderen Shifts unveraendert
    assert rest and not out["any_significant_shift"]  # die alte Lesart haette "driftfrei" gesagt
    assert out["undetermined_shifts"] == ["drop_largest_d"]
    assert not f.no_drift_verdict(out)


def test_no_drift_verdict_requires_at_least_one_shift():
    out = f.fss_systematics(
        f.repetition_fss_dataset((9, 15), (0.47, 0.5, 0.53), 10_000, 1), n_boot=50, seed=1
    )
    assert out["shifts"] == {} and not f.no_drift_verdict(out)


def test_systematics_combined_width_is_conservative():
    cells = f.repetition_fss_dataset(DS, PG, 50_000, 11)
    out = f.fss_systematics(cells, n_boot=50, seed=1, stat_ci=(0.499, 0.501))
    assert out["stat_half_width"] == pytest.approx(0.001)
    assert out["combined_half_width"] >= max(out["stat_half_width"], out["max_abs_shift"])
    assert set(out["variants"]) == {"drop_smallest_d", "drop_largest_d", "inner_window"}


def test_systematics_skips_variants_the_grid_cannot_support():
    cells = f.repetition_fss_dataset((9, 15), (0.47, 0.5, 0.53), 10_000, 1)
    out = f.fss_systematics(cells, n_boot=50, seed=1)
    assert out["variants"] == {} and out["max_abs_shift"] == 0.0


def test_drifted_dataset_moves_crossings_with_distance():
    n = 10**9
    ds = (9, 27)
    exact = [
        f.Cell(d, p, round(f.logical_error_rate_exact(d, p - 0.2 / d) * n), n)
        for d in ds
        for p in PG
    ]
    cross = f.pairwise_crossings(exact)[0]["crossing"]
    assert cross is not None and cross < 0.5  # Drift ist real, nicht nur Rauschen


# --- Codex-P2 (#67): Identifizierbarkeit + Konvergenz -------------------------------


def _all_zero_cells():
    return [f.Cell(d, p, 0, 1000) for d in (3, 5, 7) for p in (0.01, 0.02, 0.03)]


@pytest.mark.parametrize(
    "cells",
    [
        _all_zero_cells(),
        [f.Cell(d, p, 100, 1000) for d in (3, 5, 7) for p in (0.01, 0.02, 0.03)],  # konstant
        list(reversed(_all_zero_cells())),  # Permutation: gleiches Urteil
    ],
    ids=["all_zero", "constant_rate", "all_zero_permuted"],
)
def test_unidentifiable_fit_reports_no_threshold(cells):
    fit = f.fss_fit(cells)
    assert fit["identifiable"] is False
    assert math.isnan(fit["p_th"]) and math.isnan(fit["nu"])
    assert not fit["p_th_in_window"]
    boot = f.fss_bootstrap(cells, n_boot=50, seed=1)
    assert boot["p_th_ci"] is None and boot["nu_ci"] is None
    assert boot["fit_success_fraction"] == 0.0


def test_identifiable_fit_positive_control_survives_permutation():
    cells = f.repetition_fss_dataset(DS, PG, 50_000, 11)
    a, b = f.fss_fit(cells), f.fss_fit(list(reversed(cells)))
    assert a["identifiable"] and b["identifiable"]
    assert a["p_th"] == pytest.approx(b["p_th"], abs=1e-9)


def test_identifiability_gate_is_nan_fail_closed():
    class R:
        jac = np.array([[np.nan, 1.0], [1.0, 1.0], [0.0, 2.0]])

    y, w = np.array([0.1, 0.2, 0.3]), np.ones(3)
    assert f._identifiable(R(), y, w, ([0.0, 0.2], [1.0, 10.0])) is False


def _starved_least_squares(real):
    def starved(*args, **kwargs):  # Budget erschoepft: finite x, success=False (status 0)
        kwargs["max_nfev"] = 1
        return real(*args, **kwargs)

    return starved


def test_non_converged_refits_are_counted_as_failures(monkeypatch):
    cells = f.repetition_fss_dataset(DS, PG, 50_000, 11)
    point = f.fss_fit(cells)
    monkeypatch.setattr(f, "fss_fit", lambda _cells: point)
    monkeypatch.setattr(
        f.optimize, "least_squares", _starved_least_squares(f.optimize.least_squares)
    )
    out = f.fss_bootstrap(cells, n_boot=50, seed=3)
    assert out["fit_success_fraction"] == 0.0
    assert out["p_th_ci"] is None


def test_fit_core_rejects_unsuccessful_optimizer_result(monkeypatch):
    cells = f.repetition_fss_dataset(DS, PG, 50_000, 11)
    d, p, k, n = f._arrays(cells)
    bounds, _ = f._bounds_and_starts(p)
    monkeypatch.setattr(
        f.optimize, "least_squares", _starved_least_squares(f.optimize.least_squares)
    )
    assert f._fit_core(d, p, k / n, 1.0 / f._sigma(k, n), [(0.47, 1.5)], bounds) is None


# --- Review 2026-12-02 ------------------------------------------------------------

_DS = (9, 15, 21, 27)
_PS = tuple(float(x) for x in np.linspace(0.47, 0.53, 7))


def test_systematics_shift_cis_are_bonferroni_corrected():
    """Mehrere Varianten, EIN Driftverdikt: jedes Shift-CI steht auf alpha/m."""
    cells = f.repetition_fss_dataset(_DS, _PS, 50_000, 11)
    sy = f.fss_systematics(cells, n_boot=100, seed=3, alpha=0.05)
    m = len(sy["shifts"])
    assert m >= 2
    assert sy["alpha_per_shift"] == pytest.approx(0.05 / m)
    # Das korrigierte CI ist nie schmaler als das unkorrigierte derselben Resamples.
    loose = f.fss_systematics(cells, n_boot=100, seed=3, alpha=0.05 * m)
    assert loose["alpha_per_shift"] == pytest.approx(0.05)
    for name, s in sy["shifts"].items():
        if s is None or s["ci"] is None:
            continue
        lo, hi = loose["shifts"][name]["ci"]
        assert s["ci"][0] <= lo + 1e-15 and s["ci"][1] >= hi - 1e-15


def test_drift_control_does_not_share_the_clean_oracle_stream():
    """c = 0 ergab frueher bit-gleiche Zellen wie das driftfreie Orakel desselben Seeds."""
    clean = f.repetition_fss_dataset(_DS, _PS, 50_000, 5)
    same_law = f.drifted_repetition_dataset(_DS, _PS, 50_000, 5, c=0.0)
    assert [c.k for c in clean] != [c.k for c in same_law]
    # Gleiche Verteilung, anderer Strom: beide passen zum exakten p_L.
    for cells in (clean, same_law):
        z = [
            (c.k - c.n * f.logical_error_rate_exact(c.d, c.p))
            / math.sqrt(
                c.n
                * f.logical_error_rate_exact(c.d, c.p)
                * (1 - f.logical_error_rate_exact(c.d, c.p))
            )
            for c in cells
        ]
        assert max(abs(x) for x in z) < 4.5
    # Deterministisch im Seed.
    again = f.drifted_repetition_dataset(_DS, _PS, 50_000, 5, c=0.0)
    assert [c.k for c in again] == [c.k for c in same_law]


def test_repetition_fit_target_is_the_noiseless_limit_not_the_slope_exponent():
    target = f.repetition_fit_target(_DS, _PS)
    assert target["p_th"] == pytest.approx(0.5, abs=1e-6)
    slope_nu = f.repetition_nu_oracle(_DS)["nu_effective"]
    # Der Fit-Grenzwert auf dem endlichen Fenster ist NICHT der Steigungs-Exponent ...
    assert abs(target["nu"] - slope_nu) > 0.01
    assert target["nu"] == pytest.approx(2.101, abs=0.005)
    # ... und ein verrauschter Fit streut um den Fit-Grenzwert.
    nus = [f.fss_fit(f.repetition_fss_dataset(_DS, _PS, 200_000, s))["nu"] for s in range(12)]
    assert abs(np.mean(nus) - target["nu"]) < abs(np.mean(nus) - slope_nu)


# --- Issue #77: ein Wert an der Schranke oder ausserhalb seines Intervalls ist keine Schwelle

_LOW_DS, _LOW_PS = (5, 7, 9), (0.010, 0.015, 0.020, 0.025, 0.030)


def _event_cells(*events, n=1000):
    return [f.Cell(d, p, events.count((d, p)), n) for d in _LOW_DS for p in _LOW_PS]


def _names_no_threshold(boot) -> bool:
    return (
        boot["status"] == boot["point"]["status"] == "undetermined"
        and boot["undetermined_reason"] == boot["point"]["undetermined_reason"] is not None
        and boot["p_th_ci"] is None
        and boot["nu_ci"] is None
        and all(map(math.isnan, (boot["point"]["p_th"], boot["point"]["nu"], boot["p_th_boot_sd"])))
        and not boot["point"]["p_th_in_window"]
    )


@pytest.mark.parametrize("d0", _LOW_DS)
@pytest.mark.parametrize("p0", _LOW_PS)
def test_single_event_never_locates_a_threshold(d0, p0):
    """Vorher nannten alle 15 Lagen ein p_th mit einem Intervall von ~1e-10 Breite, das den
    Punktwert meist ausschloss; dazu "kreuzten" sich Kurven, die sich nur beruehren."""
    cells = _event_cells((d0, p0))
    boot = f.fss_bootstrap(cells, n_boot=50, seed=1)
    assert _names_no_threshold(boot)
    assert boot["undetermined_reason"] in ("at_parameter_bound", "outside_window")
    assert all(c["crossing"] is None for c in boot["crossings"])


def test_single_event_gives_no_systematics_either():
    sy = f.fss_systematics(_event_cells((9, 0.02)), n_boot=50, seed=1, stat_ci=(0.0, 0.0))
    assert math.isnan(sy["primary_p_th"]) and math.isnan(sy["combined_half_width"])
    assert sy["case_resampling"]["ci"] is None
    assert not f.no_drift_verdict(sy)
    ok = f.fss_systematics(f.repetition_fss_dataset(DS, PG, 50_000, 11), n_boot=50, seed=1)
    assert ok["case_resampling"]["ci"] is not None and f.no_drift_verdict(ok)


def test_two_events_never_locate_a_threshold():
    grid = [(d, p) for d in _LOW_DS for p in _LOW_PS]
    for i in range(0, len(grid) - 1, 2):
        cells = _event_cells(grid[i], grid[(5 * i + 3) % len(grid)])
        assert _names_no_threshold(f.fss_bootstrap(cells, n_boot=50, seed=1)), i


def test_flat_rate_has_no_threshold_but_a_planted_one_survives():
    ps = (0.095, 0.100, 0.105, 0.110, 0.115, 0.120)
    for seed in range(4):
        rng = np.random.default_rng([seed, 5])
        flat = [f.Cell(d, p, int(rng.binomial(50_000, 0.3)), 50_000) for d in DS for p in ps]
        assert _names_no_threshold(f.fss_bootstrap(flat, n_boot=60, seed=seed))
        q = {(d, p): 0.25 + 1.4 * (p - 0.109) * d ** (1 / 1.5) for d in (5, 7, 9) for p in ps}
        real = [f.Cell(d, p, int(rng.binomial(50_000, x)), 50_000) for (d, p), x in q.items()]
        boot = f.fss_bootstrap(real, n_boot=60, seed=seed)
        assert boot["status"] == "estimated" and boot["undetermined_reason"] is None
        assert boot["p_th_ci"][0] <= boot["point"]["p_th"] <= boot["p_th_ci"][1]
        assert abs(boot["point"]["p_th"] - 0.109) < 0.003


@pytest.mark.parametrize("i", [0, 1])
@pytest.mark.parametrize("side", ["lower", "upper"])
def test_bound_margin_is_a_fraction_of_the_box_width(i, side):
    """Abstand 1.1e-3 der Boxbreite ist innen, 0.9e-3 und genau 1e-3 sind Rand. Die Boxen
    haben verschiedene Breiten und eine Schranke bei 0, damit der Abstand exakt ist."""
    width = np.array([0.5, 8.0])[i]
    lo, hi = np.array([-1.0, -100.0]), np.array([1.0, 100.0])
    if side == "lower":
        lo[i], hi[i] = 0.0, width
    else:
        lo[i], hi[i] = -width, 0.0

    def verdict(share):
        x = np.array([0.1, 10.0])
        x[i] = share * width * (1 if side == "lower" else -1)
        return f._on_bound(x, (lo, hi))

    assert not verdict(1.1e-3)
    assert verdict(0.9e-3) and verdict(1e-3) and verdict(0.0)
    assert verdict(float("nan"))


def test_window_ends_are_outside_and_the_box_beyond_is_no_estimate():
    p = np.array([0.1, 0.12, 0.14, 0.1, 0.12, 0.14])
    y, w, jac = np.full(6, 0.2), np.ones(6), np.eye(6)[:, :2]
    bounds, _ = f._bounds_and_starts(p)

    def reason(p_th):
        return f._refusal(SimpleNamespace(x=np.array([p_th, 1.5]), jac=jac), p, y, w, bounds)

    assert reason(0.12) is None and reason(0.1001) is None and reason(0.1399) is None
    for edge in (p.min(), p.max(), 0.095, 0.145):  # die Box reicht bis 0.08 und 0.16
        assert reason(edge) == "outside_window"
    # Ende zu Ende: Kreuzung bei 0.15, rauschfrei, innerhalb der Box, ausserhalb des Gitters.
    for pc, status in ((0.15, "undetermined"), (0.12, "estimated")):
        cells = [
            f.Cell(d, q, round(10**9 * (0.3 + (q - pc) * d ** (1 / 1.5))), 10**9)
            for d in (3, 5, 7)
            for q in (0.1, 0.11, 0.12, 0.13, 0.14)
        ]
        assert f.fss_fit(cells)["status"] == status
    assert f.fss_fit(cells)["p_th"] == pytest.approx(0.12, abs=1e-6)


def _scripted_refits(monkeypatch, results):
    """fss_bootstrap mit vorgegebenen Refit-Ergebnissen: (p_th, nu) oder None = verweigert."""
    it = iter(results)

    def refit(*_):
        r = next(it)
        return None if r is None else SimpleNamespace(x=r)

    monkeypatch.setattr(f, "_refit", refit)


@pytest.mark.parametrize(
    ("n_refused", "alpha", "status"),
    [(2, 0.05, "estimated"), (10, 0.05, "undetermined"), (10, 0.2, "estimated")],
)
def test_refused_refits_decide_at_the_interval_level(monkeypatch, n_refused, alpha, status):
    """alpha/2 je Seite ist, was ein Intervall verlieren darf: 1 % geht, 5 % nur bei alpha 0.2."""
    cells = f.repetition_fss_dataset(DS, PG, 50_000, 11)
    pt = f.fss_fit(cells)
    rng = np.random.default_rng(0)
    good = [
        (pt["p_th"] + a, pt["nu"] + b)
        for a, b in rng.normal(0, 1e-3, (200 - n_refused, 2)).tolist()
    ]
    _scripted_refits(monkeypatch, [None] * n_refused + good)
    boot = f.fss_bootstrap(cells, n_boot=200, seed=1, alpha=alpha)
    assert boot["status"] == status
    assert boot["fit_success_fraction"] == pytest.approx(1 - n_refused / 200)
    if status == "undetermined":
        assert _names_no_threshold(boot) and boot["undetermined_reason"] == "refits_refused"


@pytest.mark.parametrize("shift", [(0.01, 0.0), (-0.01, 0.0), (0.0, 0.5), (0.0, -0.5)])
def test_point_outside_its_own_interval_is_undetermined(monkeypatch, shift):
    cells = f.repetition_fss_dataset(DS, PG, 50_000, 11)
    pt = f.fss_fit(cells)
    noise = np.random.default_rng(0).normal(0, 1e-3, (50, 2)).tolist()
    for (dp, dn), status in ((shift, "undetermined"), ((0.0, 0.0), "estimated")):
        _scripted_refits(monkeypatch, [(pt["p_th"] + a + dp, pt["nu"] + b + dn) for a, b in noise])
        boot = f.fss_bootstrap(cells, n_boot=50, seed=1)
        assert boot["status"] == status
    assert boot["p_th_ci"] is not None
    _scripted_refits(
        monkeypatch, [(pt["p_th"] + a + shift[0], pt["nu"] + b + shift[1]) for a, b in noise]
    )
    boot = f.fss_bootstrap(cells, n_boot=50, seed=1)
    assert _names_no_threshold(boot) and boot["undetermined_reason"] == "point_outside_interval"


def test_shift_interval_counts_refused_refits(monkeypatch):
    """Scheitert jeder vierte Refit einer Variante, ist ihr Shift unbestimmt, nicht "nicht
    signifikant"; sonst urteilt "keine Drift" ueber eine ausgelesene Teilmenge."""
    cells = f.repetition_fss_dataset(DS, PG, 50_000, 11)
    real, calls = f._refit, {"n": 0}

    def flaky(d, *args):
        calls["n"] += 1
        return None if d.size < len(cells) and calls["n"] % 4 == 0 else real(d, *args)

    assert f.no_drift_verdict(f.fss_systematics(cells, n_boot=50, seed=3))  # Positivkontrolle
    monkeypatch.setattr(f, "_refit", flaky)
    sy = f.fss_systematics(cells, n_boot=50, seed=3)
    assert sy["undetermined_shifts"] and not sy["any_significant_shift"]
    assert not f.no_drift_verdict(sy)


def test_touching_curves_do_not_cross_but_a_grid_point_crossing_is_found():
    def first(gaps):
        ps = [0.1 + 0.1 * i for i in range(len(gaps))]
        cells = [f.Cell(3, q, 50, 100) for q in ps]
        cells += [f.Cell(5, q, 50 + g, 100) for q, g in zip(ps, gaps, strict=True)]
        return f.pairwise_crossings(cells)[0]["crossing"]

    assert first([-1, 0, 0, 0]) is None
    assert first([-1, 0, -1, 0]) is None
    assert first([-1, 0, 1, 2]) == pytest.approx(0.2)
    assert first([-1, 0, 0, 1]) == pytest.approx(0.2)
    assert first([-1, 0, -1, 1]) == pytest.approx(0.35)  # erst Beruehrung, dann Kreuzung
    assert first([1, 0, -1, -2]) is None
