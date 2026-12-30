"""Tests fuer planar_ml (exakter ML-Decoder <-> Nishimori-Punkt, Issue #43).

Orakel (unabhaengig):
- M1: Code-Algebra: Sterne kommutieren mit Plaketten, Xbar/Zbar sind Logicals,
      Gewichte = Distanz d, n = d^2 + (d-1)^2.
- M2: Transfer-Matrix-log Z == Brute-Force-Coset-Wahrscheinlichkeit (Enumeration der
      Stabilisatorgruppe, reine GF(2)-Kombinatorik) bis auf Rundung, d=2..4.
- M3: exakte ML-Fehlerrate fuer d=3 aus VOLLER Enumeration aller 2^13 Fehler ==
      Monte-Carlo-ML-Rate innerhalb Binomialfehler.
- M4: ML ist optimal: gepaart auf identischen Samples nie schlechter als MWPM
      (mit [surface]-Extra), und fuer d=1-Grenzfaelle trivial.
- M5: Threshold-Analyse findet die Kreuzung synthetischer Kurven; Eingaben fail-closed.
"""

from __future__ import annotations

import dataclasses
import itertools
import math

import numpy as np
import pytest

from adaptiverg_qec import planar_ml as M

try:
    import pymatching  # noqa: F401

    HAVE_MWPM = True
except ImportError:  # pragma: no cover - default CI has no [surface] extra
    HAVE_MWPM = False

requires_mwpm = pytest.mark.skipif(not HAVE_MWPM, reason='needs pip install ".[surface]"')


# --------------------------------------------------------------------------- M1
@pytest.mark.parametrize("d", [2, 3, 5, 7])
def test_code_algebra(d: int) -> None:
    code = M.planar_code(d)
    H = code.checks.astype(np.int64)
    S = code.stars.astype(np.int64)
    assert code.n == d * d + (d - 1) * (d - 1)
    assert not ((S @ H.T) % 2).any(), "X stars must commute with Z plaquettes"
    assert not ((H @ code.xbar) % 2).any(), "Xbar must commute with all plaquettes"
    assert not ((S @ code.zbar) % 2).any(), "Zbar must commute with all stars"
    assert int(code.xbar @ code.zbar) % 2 == 1
    assert code.xbar.sum() == d and code.zbar.sum() == d
    # Stars independent over GF(2) -> 2^(RC) distinct group elements (d small).
    if d <= 3:
        k = S.shape[0]
        coeff = ((np.arange(1 << k)[:, None] >> np.arange(k)) & 1) @ S % 2
        assert len({row.tobytes() for row in coeff.astype(np.uint8)}) == 1 << k


# --------------------------------------------------------------------------- M2
@pytest.mark.parametrize("d", [2, 3, 4])
def test_transfer_matrix_equals_bruteforce_coset(d: int) -> None:
    code = M.planar_code(d)
    p = 0.13
    beta = 0.5 * math.log((1 - p) / p)
    E = (np.random.default_rng(d).random((40, code.n)) < p).astype(np.uint8)
    lz = M.log_partition(code, E, beta)
    lzf = M.log_partition(code, E ^ code.xbar, beta)
    const = code.n * math.log1p(-p) - beta * code.n
    for i in range(E.shape[0]):
        a, b = M.exact_coset_log_probs(code, E[i], p)
        assert lz[i] + const == pytest.approx(a, abs=1e-10)
        assert lzf[i] + const == pytest.approx(b, abs=1e-10)


# --------------------------------------------------------------------------- M3
def _exact_ml_rate_d3(p: float) -> float:
    code = M.planar_code(3)
    n = code.n
    allE = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(np.uint8)
    # Reference decisions from the brute-force coset sums, NOT from ml_decode_fails: the
    # transfer-matrix decoder must not be its own oracle.
    cosets = [M.exact_coset_log_probs(code, e, p) for e in allE]
    fails = np.array([1.0 if b > a else (0.5 if b == a else 0.0) for a, b in cosets])
    assert np.array_equal(fails, M.ml_decode_fails(code, allE, p))
    w = allE.sum(axis=1)
    prob = np.exp(w * math.log(p) + (n - w) * math.log1p(-p))
    assert prob.sum() == pytest.approx(1.0, abs=1e-12)
    return float((prob * fails).sum())


def test_exact_ml_rate_matches_monte_carlo_d3() -> None:
    p = 0.11
    exact = _exact_ml_rate_d3(p)
    cell = M.simulate_decoders(3, p, shots=40_000, base_seed=5, with_mwpm=False)
    rate = cell.ml_fail / cell.shots
    se = math.sqrt(exact * (1 - exact) / cell.shots)
    assert abs(rate - exact) < 4 * se, (rate, exact, se)
    # d=3 corrects every single flip: the small-p rate is A p^2 + O(p^3), so halving p
    # divides it by ~4 (a decoder that missed single flips would scale like p).
    ratio = _exact_ml_rate_d3(0.004) / _exact_ml_rate_d3(0.002)
    assert 3.8 < ratio < 4.2, ratio


# --------------------------------------------------------------------------- M4
@requires_mwpm
@pytest.mark.parametrize("d,p", [(3, 0.08), (5, 0.10), (7, 0.11)])
def test_ml_never_worse_than_mwpm_paired(d: int, p: float) -> None:
    cell = M.simulate_decoders(d, p, shots=3000, base_seed=17)
    assert cell.ml_fail <= cell.mwpm_fail + 3 * math.sqrt(cell.mwpm_fail + 1)
    # MWPM corrections reproduce the syndrome (checked inside) and ML beats it strictly
    # once d is large enough to matter.
    if d >= 5:
        assert cell.ml_fail < cell.mwpm_fail


@requires_mwpm
def test_mwpm_on_zero_error_is_perfect() -> None:
    code = M.planar_code(5)
    assert M.mwpm_decode_fails(code, np.zeros((4, code.n), dtype=np.uint8)).sum() == 0


def test_ml_zero_error_and_logical_error() -> None:
    code = M.planar_code(5)
    E = np.zeros((2, code.n), dtype=np.uint8)
    E[1] = code.xbar  # a bare logical: ML must (correctly) fail on it
    f = M.ml_decode_fails(code, E, 0.05)
    assert f.tolist() == [0.0, 1.0]


# --------------------------------------------------------------------------- M5
def test_threshold_analysis_finds_planted_crossing() -> None:
    pc, nu = 0.109, 1.5
    ps = [0.095, 0.100, 0.105, 0.110, 0.115, 0.120, 0.125]
    cells = []
    for d in (5, 7, 9, 11):
        for p in ps:
            x = (p - pc) * d ** (1 / nu)
            rate = 0.25 + 0.2 * math.tanh(8 * x)
            shots = 10**7  # (almost) noiseless synthetic rates, whole failures
            cells.append(
                M.DecoderCell(
                    d=d, p=p, shots=shots, ml_fail=round(rate * shots), ml_ties=0,
                    mwpm_fail=float("nan"), both_fail=float("nan"), wall_seconds=0.0,
                )
            )  # fmt: skip
    res = M.threshold_analysis(cells, which="ml", n_boot=30, seed=1, deg=5)
    for pair, r in res["crossings"].items():
        assert abs(r["p_cross"] - pc) < 5e-4, (pair, r)
    assert abs(res["collapse"]["pc"] - pc) < 5e-4
    assert abs(res["collapse"]["nu"] - nu) < 0.1
    # positive control for the identifiability gate (Codex P2, PR #76)
    assert res["collapse"]["status"] == "estimated"
    assert res["collapse"]["n_boot_ok"] == res["collapse"]["n_boot"] == 30


def _low_p_cells(nonzero: float = 0.0) -> list:
    """Low-noise sweep: zero ML failures everywhere, except optionally one cell."""
    ps = [0.010, 0.015, 0.020, 0.025, 0.030]
    return [
        M.DecoderCell(
            d=d, p=p, shots=1000, ml_fail=nonzero if (d, p) == (5, 0.030) else 0.0, ml_ties=0,
            mwpm_fail=float("nan"), both_fail=float("nan"), wall_seconds=0.0,
        )
        for d in (5, 7, 9)
        for p in ps
    ]  # fmt: skip


def test_all_zero_sweep_collapse_is_undetermined() -> None:
    """Codex P2 (PR #76): zero failures in every cell carry no threshold information. The
    fit used to report its initialization (pc = mean(ps) = 0.02, nu = 1.5) with zero-width
    bootstrap CIs; it must report an undetermined collapse instead."""
    c = M.threshold_analysis(_low_p_cells(), which="ml", n_boot=40, seed=1)["collapse"]
    assert c["status"] == "undetermined"
    assert c["identifiable"] is False
    assert c["n_boot_ok"] == 0
    for k in ("pc", "nu", "pc_ci_lo", "pc_ci_hi", "pc_boot_se", "nu_ci_lo", "nu_ci_hi"):
        assert math.isnan(c[k]), (k, c[k])


_LOW_P = (0.010, 0.015, 0.020, 0.025, 0.030)


@pytest.mark.parametrize("which", ["ml", "mwpm"])
@pytest.mark.parametrize("d0", [5, 7, 9])
@pytest.mark.parametrize("p0", _LOW_P)
def test_single_event_never_locates_a_threshold(d0: int, p0: float, which: str) -> None:
    """Issue #77: one failure in one cell. Before the fix all 15 positions were "estimated",
    most with nu = 5 or p_c on the bound and CIs that exclude the point estimate. The bound
    gate alone still accepts (9, 0.010) and (9, 0.030); those need the support gate."""
    cells = [_cell(d, p, 1000, float((d, p) == (d0, p0))) for d in (5, 7, 9) for p in _LOW_P]
    c = M.threshold_analysis(cells, which=which, n_boot=10, seed=1)["collapse"]
    assert c["status"] == "undetermined"
    assert c["undetermined_reason"] in ("at_parameter_bound", "insufficient_support")
    assert c["n_boot_ok"] == 0
    assert all(math.isnan(c[k]) for k in ("pc", "nu", "pc_ci_lo", "pc_ci_hi", "pc_ci_worst_lo"))


def test_all_but_one_failing_is_the_mirror_case() -> None:
    cells = [_cell(d, p, 1000, 1000.0 - ((d, p) == (9, 0.03))) for d in (5, 7, 9) for p in _LOW_P]
    c = M.threshold_analysis(cells, which="ml", n_boot=10, seed=1)["collapse"]
    assert c["status"] == "undetermined"


def test_unsupported_bootstrap_replicates_do_not_count(monkeypatch) -> None:
    """Refusal accounting in isolation: the point data have two cells with one failure each;
    replicates that lose one of them are refused although the (mocked) fit would accept."""
    from adaptiverg_qec import rbim_fss as F

    good = F.CollapseFit(0.02, 1.5, 1.0, (0.0,) * 4, 15, True, identifiable=True)
    monkeypatch.setattr(F, "fit_collapse", lambda *a, **k: good)
    hits = {(5, 0.030), (7, 0.030)}
    cells = [_cell(d, p, 1000, float((d, p) in hits)) for d in (5, 7, 9) for p in _LOW_P]
    c = M.threshold_analysis(cells, which="ml", n_boot=400, seed=3)["collapse"]
    assert (c["status"], c["undetermined_reason"]) == ("undetermined", "refits_refused")
    refused = c["boot_refused"]["insufficient_support"]
    assert refused + c["n_boot_ok"] == c["n_boot"] == 400
    q = 1.0 - (1.0 - 0.999**1000) ** 2  # exact P(at least one of the two cells draws 0)
    assert abs(refused / 400 - q) < 4 * math.sqrt(q * (1 - q) / 400)
    # 60 % refusals: no unconditional interval, hence no threshold and no conditional interval
    assert all(math.isnan(c[k]) for k in ("pc", "nu", "pc_ci_lo", "pc_boot_se", "pc_ci_worst_lo"))


def test_two_events_never_locate_a_threshold() -> None:
    """All 105 pairs of cells with one failure each pass the support gate of the point fit."""
    grid = [(d, p) for d in (5, 7, 9) for p in _LOW_P]
    for i, a in enumerate(grid):
        for b in grid[i + 1 :]:
            cells = [_cell(d, p, 1000, float((d, p) in (a, b))) for d, p in grid]
            c = M.threshold_analysis(cells, which="ml", n_boot=10, seed=1)["collapse"]
            assert c["status"] == "undetermined" and math.isnan(c["pc"]), (a, b)


def test_flat_rate_has_no_threshold_but_a_planted_one_survives() -> None:
    """PR #81 review: point fits on a flat rate land inside the box now and then."""
    ps, n, inside = (0.095, 0.100, 0.105, 0.110, 0.115, 0.120), 50_000, 0
    for seed in range(12):
        rng = np.random.default_rng([seed, n])
        flat = [_cell(d, p, n, float(rng.binomial(n, 0.3))) for d in (5, 7, 9, 11) for p in ps]
        c = M.threshold_analysis(flat, which="ml", n_boot=40, seed=seed)["collapse"]
        assert c["status"] == "undetermined" and math.isnan(c["pc"])
        inside += c["undetermined_reason"] == "refits_refused"
        x = {(d, p): 0.25 + 1.4 * (p - 0.109) * d ** (1 / 1.5) for d in (5, 7, 9, 11) for p in ps}
        real = [_cell(d, p, n, float(rng.binomial(n, q))) for (d, p), q in x.items()]
        c = M.threshold_analysis(real, which="ml", n_boot=40, seed=seed)["collapse"]
        assert c["status"] == "estimated" and abs(c["pc"] - 0.109) < 0.003
    assert inside > 0  # the refit criterion was needed, not only the point-fit gates


# --- Issue #78: grid, n_boot and tie contracts ------------------------------------------------


def _cell(d, p, shots, ml, ties=0, mwpm=None, both=float("nan")):
    return M.DecoderCell(
        d=d, p=p, shots=shots, ml_fail=ml, ml_ties=ties,
        mwpm_fail=ml if mwpm is None else mwpm, both_fail=both, wall_seconds=0.0,
    )  # fmt: skip


def test_duplicate_or_missing_cells_are_rejected() -> None:
    cells = _low_p_cells()
    for bad in ([*cells, cells[0]], cells[:-1]):
        with pytest.raises(ValueError, match="complete"):
            M.threshold_analysis(bad, which="ml", n_boot=10, seed=1)


@pytest.mark.parametrize("n_boot", [0, 9, True, 40.0, "40"])
def test_n_boot_is_validated(n_boot) -> None:
    with pytest.raises(ValueError, match="n_boot"):
        M.threshold_analysis(_low_p_cells(), which="ml", n_boot=n_boot, seed=1)


@pytest.mark.parametrize(
    ("shots", "ml", "ties"),
    [
        (10, 1.5, 0),  # half a failure without a tie
        (10, 2.0, 1),  # one tie needs a half-integral sum
        (10, 0.5, 3),  # ties alone weigh 1.5
        (10, 11.0, 0),
        (10, -1.0, 0),
        (10, float("nan"), 0),
        (10, 0.25, 0),
        (10, 1.0, True),
        (10.0, 1.0, 0),
    ],
)
def test_impossible_counts_are_rejected(shots, ml, ties) -> None:
    with pytest.raises(ValueError):
        M._outcome_counts(_cell(5, 0.1, shots, ml, ties), "ml")


def test_joint_counts_accept_exactly_the_realisable_signatures() -> None:
    """All multisets of four paired outcomes against every signature in and around the range."""
    outcomes = list(itertools.product((0.0, 0.5, 1.0), (0, 1)))
    realisable = {}
    for sample in itertools.combinations_with_replacement(outcomes, 4):
        key = (
            sum(a for a, _ in sample),
            sum(a == 0.5 for a, _ in sample),
            float(sum(b for _, b in sample)),
            sum(a * b for a, b in sample),
            sum(a == 0.5 and b == 1 for a, b in sample),
        )
        table = tuple(tuple(sample.count((a, b)) for b in (0, 1)) for a in (0.0, 0.5, 1.0))
        assert realisable.setdefault(key, table) == table  # the signature fixes the table
    accepted = {}
    halves = [k / 2 for k in range(-1, 10)]
    for ml, ties, mw, both, tie_mw in itertools.product(
        halves, range(-1, 6), halves, halves, range(-1, 6)
    ):
        cell = M.DecoderCell(5, 0.1, 4, ml, ties, mw, both, 0.0, tie_mw)
        try:
            accepted[ml, ties, mw, both, tie_mw] = M._joint_counts(cell)
        except ValueError:
            continue
    assert len(realisable) == 126 and accepted == realisable


def _joint_counts_outcome(cell):
    try:
        return M._joint_counts(cell)
    except (OverflowError, TypeError, ValueError) as exc:
        return type(exc)


@pytest.mark.parametrize("field", ["ml_fail", "mwpm_fail", "both_fail"])
@pytest.mark.parametrize(
    "value",
    [None, True, "1", 0.75, -1.0, math.nan, math.inf, pytest.param(10**400, id="huge")],
)
def test_joint_counts_reject_malformed_weights(field, value) -> None:
    good = M.DecoderCell(5, 0.1, 4, 1.0, 0, 1.0, 1.0, 0.0, 0)
    assert M._joint_counts(good) == ((3, 0), (0, 0), (0, 1))
    assert _joint_counts_outcome(dataclasses.replace(good, **{field: value})) is ValueError


@pytest.mark.parametrize("value", [None, True, False, "0", 0.0])
def test_joint_counts_reject_malformed_tie_intersection(value) -> None:
    good = M.DecoderCell(5, 0.1, 4, 1.5, 1, 2.0, 1.5, 0.0, 1)
    assert M._joint_counts(good) == ((2, 0), (0, 1), (0, 1))
    assert _joint_counts_outcome(dataclasses.replace(good, ml_tie_mwpm_fail=value)) is ValueError


@pytest.mark.skipif(not HAVE_MWPM, reason="needs the [surface] extra (pymatching)")
def test_simulated_counts_form_a_joint_table() -> None:
    """Producer side, with real ties: d = 2 has them at every p."""
    c = M.simulate_decoders(2, 0.2, shots=500, base_seed=3)
    assert c.ml_tie_mwpm_fail > 0
    table = M._joint_counts(c)
    assert sum(map(sum, table)) == c.shots and table[1][1] == c.ml_tie_mwpm_fail


def test_outcome_counts_and_resampling_with_ties() -> None:
    assert M._outcome_counts(_cell(5, 0.1, 100, 12.5, 5), "ml") == (85, 5, 10)
    rng, n = np.random.default_rng(0), 100
    r = np.array([M._resample_rate(rng, (40, 50, 10)) for _ in range(40_000)])
    mean, var = 0.35, (0.10 + 0.25 * 0.50 - 0.35**2) / n  # exact multinomial moments
    assert abs(r.mean() - mean) < 5 * math.sqrt(var / r.size)
    assert r.var() == pytest.approx(var, rel=0.03)
    assert var < 0.5 * mean * (1 - mean) / n  # the former binomial variance is > 2x too large


def test_tie_free_resampling_keeps_the_binomial_stream() -> None:
    a, b = np.random.default_rng(7), np.random.default_rng(7)
    for k, n in ((0, 50), (3, 50), (50, 50), (23072, 200_000)):
        assert M._resample_rate(a, (n - k, 0, k)) == b.binomial(n, k / n) / n


def test_paired_se_equals_the_per_sample_standard_error() -> None:
    """Oracle: np.std(ddof=1) of the per-sample differences, including ties."""
    rng = np.random.default_rng(11)
    for n in (2, 3, 17, 400):
        ml, mw = rng.choice([0.0, 0.5, 1.0], n), rng.choice([0.0, 1.0], n)
        x = mw - ml
        diff, se, _ = M._paired_difference(
            ml.sum(), mw.sum(), (ml * mw).sum(), n, int((ml == 0.5).sum())
        )
        assert diff == pytest.approx(x.mean(), abs=1e-15)
        assert se == pytest.approx(x.std(ddof=1) / math.sqrt(n), rel=1e-12, abs=1e-15)


def test_committed_planar_collapse_replays_bit_identically() -> None:
    """Positive control of Issue #77: the gates refuse none of the 400 replicates and leave
    every published collapse number unchanged."""
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "results" / "planar-ml-threshold.json"
    rep = json.loads(path.read_text(encoding="utf-8"))
    cells = [
        _cell(c["d"], c["p"], c["shots"], c["ml_fail"], c["ml_ties"], c["mwpm_fail"])
        for c in rep["cells"]
    ]
    for i, which in ((1, "ml"), (2, "mwpm")):
        new = M.threshold_analysis(
            cells, which=which, n_boot=400, seed=rep["parameters"]["base_seed"] + i
        )["collapse"]
        assert new["n_boot_ok"] == 400 and new["boot_refused"] == {}
        for key, old in rep[which]["collapse"].items():
            # exact on the reference platform; other BLAS builds may differ by rounding
            assert new[key] == (pytest.approx(old, rel=1e-6) if isinstance(old, float) else old)
        assert (new["pc_ci_worst_lo"], new["pc_ci_worst_hi"]) == (new["pc_ci_lo"], new["pc_ci_hi"])


@pytest.mark.parametrize(
    "call",
    [
        lambda: M.planar_code(1),
        lambda: M.log_partition(M.planar_code(3), np.zeros((1, 5), dtype=np.uint8), 1.0),
        lambda: M.log_partition(M.planar_code(3), np.zeros((1, 13), dtype=np.uint8), -1.0),
        lambda: M.ml_decode_fails(M.planar_code(3), np.zeros((1, 13), dtype=np.uint8), 0.5),
        lambda: M.simulate_decoders(3, 0.1, shots=0, base_seed=0),
        lambda: M.simulate_decoders(3, 0.1, shots=10, base_seed=-1),
        lambda: M.exact_coset_log_probs(M.planar_code(6), np.zeros(61, dtype=np.uint8), 0.1),
    ],
)
def test_invalid_inputs_fail_closed(call) -> None:
    with pytest.raises(ValueError):
        call()


def test_simulation_reproducible_and_cell_seeded() -> None:
    a = M.simulate_decoders(3, 0.1, shots=500, base_seed=3, with_mwpm=False)
    b = M.simulate_decoders(3, 0.1, shots=500, base_seed=3, with_mwpm=False)
    c = M.simulate_decoders(3, 0.1, shots=500, base_seed=4, with_mwpm=False)
    assert a.ml_fail == b.ml_fail
    assert a.ml_fail != c.ml_fail  # different cell seed -> different samples


# --- Codex P2 (#44): paired_z must not turn "no difference" into +inf ----------------


@requires_mwpm
def test_paired_z_is_zero_when_decoders_agree_on_a_real_cell() -> None:
    c = M.simulate_decoders(3, 1e-4, shots=50, base_seed=1, with_mwpm=True)
    assert c.ml_fail == 0 and c.mwpm_fail == 0  # low noise: no discordant shot
    diff, se, z = M._paired_difference(c.ml_fail, c.mwpm_fail, c.both_fail, c.shots)
    assert (diff, se, z) == (0.0, 0.0, 0.0)


@pytest.mark.parametrize(
    "ml,mw,both,n,expect",
    [
        (0, 0, 0, 100, 0.0),  # no discordance: no evidence either way
        (3, 3, 3, 100, 0.0),  # both always fail together
        (0, 1, 0, 1, "nan"),  # one shot: se undefined -> no claim
        (0, 0, 0, 1, "nan"),
        (0, 10, 0, 10, math.inf),  # every shot discordant, MWPM worse: deterministic
        (10, 0, 0, 10, -math.inf),  # ... ML worse: sign kept
    ],
)
def test_paired_z_cases(ml, mw, both, n, expect) -> None:
    _, _, z = M._paired_difference(ml, mw, both, n)
    if expect == "nan":
        assert math.isnan(z)
    else:
        assert z == expect


def test_paired_z_positive_control_finite_significance() -> None:
    diff, se, z = M._paired_difference(10, 30, 5, 1000)
    assert diff == pytest.approx(0.02) and se > 0.0
    assert z == pytest.approx(diff / se) and 0.0 < z < math.inf
