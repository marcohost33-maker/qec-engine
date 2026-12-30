"""Tests fuer rbim_fss (Issue #43: Multi-L-FSS am Nishimori-Punkt).

Orakel-Strategie (unabhaengig, KEIN Self-Check, alles CI-schnell):
- F1: Batched-Metropolis trifft die EXAKTE L=4-Boltzmann-Enumeration (frustrierte
      Bonds, 2^16 Zustaende) fuer E/N und <m^2> -- unabhaengig vom Nishimori-Satz.
- F2: Nishimori-Energie [<E>]/N = -2(1-2p) (exakt, jedes L) und die Identitaet
      [<m^2>] = [<q^2>] halten nach Thermalisierung.
- F3: NON-VAKUOES: Hot-Start ohne Burn-in verletzt die Identitaet (Gate feuert);
      der Bracket aligned-vs-hot feuert bei zu kurzem Burn-in und haelt bei langem.
- F4: Crossing- und Collapse-Schaetzer finden ein GEPFLANZTES (p_c, nu) in
      synthetischen FSS-Daten; ohne Kreuzung im Fenster -> nan (kein Claim).
- F5: Streams: reproduzierbar, zell-/start-getrennt, Bonds identisch zu rbim_scan.
- F6: Silent-Failure-Gate fuer ungueltige Eingaben.
"""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np
import pytest

from adaptiverg_qec import rbim_fss as F
from adaptiverg_qec.rbim_nishimori import RBIMBonds, nishimori_beta, sample_bonds
from adaptiverg_qec.rbim_scan import derive_stream_seeds


def _exact_e_m2(bonds: RBIMBonds, beta: float) -> tuple[float, float]:
    L = bonds.L
    n = L * L
    states = np.arange(2**n, dtype=np.int64)
    bits = ((states[:, None] >> np.arange(n)[None, :]) & 1).astype(np.int8)
    s = (1 - 2 * bits).reshape(-1, L, L).astype(np.float64)
    bond_sum = (bonds.jx * s * np.roll(s, -1, axis=2)).sum(axis=(1, 2)) + (
        bonds.jy * s * np.roll(s, -1, axis=1)
    ).sum(axis=(1, 2))
    logw = beta * bond_sum
    w = np.exp(logw - logw.max())
    w /= w.sum()
    m = s.sum(axis=(1, 2)) / n
    return float((w * -bond_sum / n).sum()), float((w * m * m).sum())


# --------------------------------------------------------------------------- F1
@pytest.mark.parametrize("p", [0.11, 0.2])
def test_batched_metropolis_matches_exact_enumeration_L4(p: float) -> None:
    """The vectorised sampler targets exactly pi_J(s) ~ exp(beta sum J s s)."""
    L, beta = 4, nishimori_beta(p)
    c = F.simulate_cell(p, L, n_disorder=4, n_records=6000, burn_in=200, base_seed=3)
    for rep in range(4):
        seeds = derive_stream_seeds(base_seed=3, p=p, L=L, replicate=rep)
        b = sample_bonds(p, L, seed=seeds.bond_seed)
        e_ex, m2_ex = _exact_e_m2(b, beta)
        assert abs(c.energy[rep] - e_ex) < 0.03, (rep, c.energy[rep], e_ex)
        assert abs(c.m2[rep] - m2_ex) < 0.03, (rep, c.m2[rep], m2_ex)
        # two independent replicas: <q^2> = sum_ij <s_i s_j>^2 / N^2 <= <m^2>-scale, finite
        assert 0.0 <= c.q2[rep] <= 1.0


# --------------------------------------------------------------------------- F2
def test_nishimori_energy_formula() -> None:
    for p in (0.05, 0.1094, 0.3):
        assert math.isclose(F.nishimori_energy(p), -2.0 * (1.0 - 2.0 * p), rel_tol=1e-12)


def test_nishimori_identities_hold_after_thermalisation() -> None:
    c = F.simulate_cell(0.13, 8, n_disorder=96, n_records=300, burn_in=600, base_seed=11)
    chk = F.nishimori_checks(c)
    assert chk.passes(4.0), chk
    assert abs(chk.energy - chk.energy_exact) < 0.02


# --------------------------------------------------------------------------- F3
def test_identity_gate_fires_for_unthermalised_hot_start() -> None:
    """Non-vacuous: hot start, no burn-in -> q^2 lags m^2 and the IDENTITY term fires.

    Both terms are asserted separately. With 20 records the identity z was 3.74 (< 4) and
    the test passed on the energy term alone, so a broken q would have gone unnoticed.
    """
    c = F.simulate_cell(0.10, 12, n_disorder=64, n_records=100, burn_in=0, base_seed=5, start="hot")
    chk = F.nishimori_checks(c)
    assert chk.identity_z > 4.0, chk
    assert abs(chk.energy_z) > 4.0, chk
    assert chk.m2_minus_q2 > 0.0


def test_nishimori_oracle_is_not_an_equilibration_certificate() -> None:
    """Documented limit: from the aligned start both identities hold before m^2 has relaxed."""
    kw = dict(n_disorder=64, base_seed=5, start="aligned")
    early = F.simulate_cell(0.10, 12, n_records=20, burn_in=0, **kw)
    late = F.simulate_cell(0.10, 12, n_records=20, burn_in=2000, **kw)
    assert F.nishimori_checks(early).passes(4.0)
    assert float(early.m2.mean()) > float(late.m2.mean()) + 0.03


def test_bracket_fires_short_and_holds_long() -> None:
    kw = dict(n_disorder=64, n_records=100, base_seed=9)
    short = F.equilibration_bracket(
        F.simulate_cell(0.11, 8, burn_in=0, start="aligned", **kw),
        F.simulate_cell(0.11, 8, burn_in=0, start="hot", **kw),
    )
    assert short["z"] > 4.0, short  # aligned relaxes from above, hot from below
    long = F.equilibration_bracket(
        F.simulate_cell(0.11, 8, burn_in=1500, start="aligned", **kw),
        F.simulate_cell(0.11, 8, burn_in=1500, start="hot", **kw),
    )
    assert abs(long["z"]) < 3.0, long


def test_doubling_detects_short_burn_in() -> None:
    kw = dict(n_disorder=64, n_records=50, base_seed=13, start="aligned")
    long = F.simulate_cell(0.11, 10, burn_in=2000, **kw)
    short = F.simulate_cell(0.11, 10, burn_in=0, **kw)
    r = F.equilibration_doubling(long, short)
    assert r["diff_short_minus_long"] > 0.0 and r["z"] > 3.0, r  # relaxes from above
    with pytest.raises(ValueError):
        F.equilibration_doubling(short, long)


def test_bracket_requires_matching_cells() -> None:
    kw = dict(n_disorder=4, n_records=2, burn_in=0, base_seed=1)
    a = F.simulate_cell(0.11, 4, start="aligned", **kw)
    h = F.simulate_cell(0.12, 4, start="hot", **kw)
    with pytest.raises(ValueError):
        F.equilibration_bracket(a, h)
    with pytest.raises(ValueError):
        F.equilibration_bracket(a, a)


# --------------------------------------------------------------------------- F4
PC_TRUE, NU_TRUE = 0.109, 1.5


def _synthetic_cells(noise: float, seed: int, ps=None, Ls=(8, 12, 16, 24)) -> list[F.CellSamples]:
    """Cells whose U4 follows an exact scaling form f((p-pc) L^{1/nu}), plus noise.

    Constructed through the per-realisation arrays so that the SAME bootstrap
    machinery as in production runs: m2 = 1 per realisation, m4 = U4 + eps.
    """
    rng = np.random.default_rng(seed)
    ps = ps if ps is not None else np.linspace(0.095, 0.125, 7)
    cells = []
    for L in Ls:
        for p in ps:
            x = (p - PC_TRUE) * L ** (1.0 / NU_TRUE)
            u4 = 1.0 + 2.0 / (1.0 + math.exp(-8.0 * x))
            n = 200
            m4 = u4 + noise * rng.standard_normal(n)
            ones = np.ones(n)
            # xi/L also scaling: choose fk so that xi/L = g(x) exactly on average
            r = 0.8 - 0.4 * math.tanh(6.0 * x)
            chi = L * L
            fk = chi / (1.0 + (r * L * 2.0 * math.sin(math.pi / L)) ** 2) * ones
            cells.append(
                F.CellSamples(
                    p=float(p), L=L, beta=nishimori_beta(p), n_disorder=n, n_records=1,
                    burn_in=0, n_skip=1, start="aligned", m2=ones, m4=m4, q2=ones,
                    q4=m4, fk=fk, energy=ones * F.nishimori_energy(p), tau_int_records=0.5,
                )
            )  # fmt: skip
    return cells


def test_crossing_point_recovers_planted_pc() -> None:
    cells = _synthetic_cells(noise=0.02, seed=1)
    res = F.bootstrap_crossings(cells, obs="u4", n_boot=100, seed=2)
    for pair, r in res.items():
        assert abs(r["p_cross"] - PC_TRUE) < 0.003, (pair, r)
        assert abs(r["p_cross"] - PC_TRUE) < 3.0 * r["boot_se"], (pair, r)
    res_xi = F.bootstrap_crossings(cells, obs="xi_over_l", n_boot=20, seed=3)
    for pair, r in res_xi.items():
        assert abs(r["p_cross"] - PC_TRUE) < 1e-3, (pair, r)


def test_collapse_recovers_planted_pc_and_nu() -> None:
    cells = _synthetic_cells(noise=0.02, seed=4)
    res = F.bootstrap_collapse(cells, obs="u4", n_boot=60, seed=5, deg=5)
    assert res["status"] == "estimated" and res["n_boot_ok"] == res["n_boot"] == 60, res
    assert abs(res["pc"] - PC_TRUE) < 0.002, res
    assert abs(res["nu"] - NU_TRUE) < 0.25, res
    assert res["pc_ci_lo"] <= PC_TRUE <= res["pc_ci_hi"], res


def test_crossing_is_nan_without_sign_change() -> None:
    ps = [0.12, 0.13, 0.14, 0.15]
    assert math.isnan(F.crossing_point(ps, [1.0, 1.1, 1.2, 1.3], [1.5, 1.6, 1.7, 1.8]))
    # sanity: exact linear crossing
    assert F.crossing_point(ps, [1.0, 1.0, 1.0, 1.0], [0.9, 0.95, 1.05, 1.1]) == pytest.approx(
        0.135, abs=1e-9
    )


def test_crossing_rejects_bad_grid() -> None:
    with pytest.raises(ValueError):
        F.crossing_point([0.1, 0.1, 0.2], [1, 2, 3], [3, 2, 1])
    with pytest.raises(ValueError):
        F.crossing_point([0.1, 0.2], [1, 2], [2, 1])  # fewer than deg+1 points


def test_collapse_input_validation() -> None:
    ps = np.linspace(0.1, 0.12, 10)
    ones = np.ones(10)
    with pytest.raises(ValueError, match="two lattice sizes"):
        F.fit_collapse(ps, 8 * ones, ones, ones, pc0=0.11, nu0=1.5)
    with pytest.raises(ValueError, match="sigma"):
        F.fit_collapse(ps, np.repeat([8, 16], 5), ones, 0 * ones, pc0=0.11, nu0=1.5)
    with pytest.raises(ValueError, match="more than"):
        F.fit_collapse(ps[:5], np.repeat([8, 16], 5)[:5], ones[:5], ones[:5], pc0=0.11, nu0=1.5)


# --- Codex P2 (PR #76): a converged collapse without information is not an estimate --------
_PS_ID = np.repeat(np.linspace(0.095, 0.125, 7), 4)
_LS_ID = np.tile([6.0, 8.0, 10.0, 12.0], 7)
_G_ID = np.tanh((_PS_ID - 0.109) * _LS_ID ** (1 / 1.53) * 3)


@pytest.mark.parametrize(
    "y",
    [
        np.zeros(28),  # zero failures everywhere: residual identical for every (pc, nu)
        np.full(28, 0.3),
        np.full(28, 1e-30),
        np.full(28, 1e30),
        # 0.1 + 0.2 != 0.3 in binary64: a rounding-sized "signal" is no information
        np.where(np.arange(28) % 3 == 0, 0.1 + 0.2, 0.3),
    ],
)
def test_fit_collapse_without_information_is_not_identifiable(y: np.ndarray) -> None:
    sigma = np.full(28, 0.02) * (float(np.max(np.abs(y))) or 1.0)
    f = F.fit_collapse(_PS_ID, _LS_ID, y, sigma, pc0=0.11, nu0=1.5)
    assert f.success  # the optimizer "converges" -- that alone was the bug
    assert f.identifiable is False
    assert math.isnan(f.pc) and math.isnan(f.nu)


@pytest.mark.parametrize(
    ("shift", "scale"),
    [(0.0, 1.0), (10.0, 1.0), (1e6, 1.0), (-1e3, 1.0), (0.0, 1e-30), (0.0, 1e30)],
)
def test_collapse_identifiability_is_location_and_scale_invariant(shift, scale) -> None:
    """Metamorphic (toleranz-und-nan-gate): the same threshold signal stays identified
    under y + c and (y, sigma) * k, and under a permutation of the points."""
    y = (1.3 + 0.4 * _G_ID + shift) * scale
    sigma = np.full(28, 0.02) * scale
    f = F.fit_collapse(_PS_ID, _LS_ID, y, sigma, pc0=0.11, nu0=1.5)
    assert f.success and f.identifiable
    assert abs(f.pc - 0.109) < 1e-3, f
    perm = np.random.default_rng(0).permutation(28)
    g = F.fit_collapse(_PS_ID[perm], _LS_ID[perm], y[perm], sigma[perm], pc0=0.11, nu0=1.5)
    assert g.identifiable


def test_collapse_identifiability_tolerance_is_not_blind() -> None:
    """Pins the tolerance from above: a threshold signal of relative size 1e-9 (seven
    decades above binary64 rounding of y ~ 1) is information; 1e-13 (~450 eps) is not."""
    for a, expected in ((1e-9, True), (1e-13, False)):
        f = F.fit_collapse(
            _PS_ID, _LS_ID, 1.0 + a * _G_ID, np.full(28, 0.02 * a), pc0=0.11, nu0=1.5
        )
        assert f.identifiable is expected, (a, f)


def _ident_verdict(*args):
    """The contract is "returns False", not "raises": an exception is a wrong verdict."""
    try:
        return F._collapse_identifiable(*args)
    except Exception as exc:  # noqa: BLE001 - the type is the finding
        return f"raised {type(exc).__name__}"


def test_collapse_identifiable_nan_is_fail_closed() -> None:
    args = (_PS_ID, _LS_ID, np.ones(28), np.full(28, 0.02), 0.11, 1.5)
    norm = 1.0 / (float(np.ptp(_PS_ID)) * 9.0 ** (1 / 1.5))
    good = np.array([1.0, 0.5, 0.1, 0.0])
    assert _ident_verdict(*args, good, norm) is True  # positive control
    with np.errstate(all="raise"):  # strict caller FP policy: fail-closed, no exception
        for bad in (np.array([1.0, np.nan, 0.1, 0.0]), np.array([1.0, np.inf, 0.1, 0.0])):
            assert _ident_verdict(*args, bad, norm) is False
        assert _ident_verdict(*args, good, float("nan")) is False
        # NaN only in the reference ||y/sigma|| (finite Jacobian): the accepting branch must
        # hang on a TRUE comparison, so "s_min > nan" rejects (orientation, IEEE 754 5.11).
        y_nan = np.ones(28)
        y_nan[5] = np.nan
        assert _ident_verdict(_PS_ID, _LS_ID, y_nan, *args[3:], good, norm) is False


def test_bootstrap_collapse_without_signal_is_undetermined() -> None:
    """Every cell has the same U4 (same per-realisation m4 noise): no p- or L-dependence.
    The bootstrap sigma is positive, but the collapse must not report pc/nu or a CI."""
    cells = _synthetic_cells(noise=0.0, seed=0, Ls=(8, 12))
    m4 = 1.5 + 0.05 * np.random.default_rng(1).standard_normal(cells[0].n_disorder)
    flat = [F.CellSamples(**{**c.__dict__, "m4": m4, "q4": m4}) for c in cells]
    res = F.bootstrap_collapse(flat, obs="u4", n_boot=20, seed=2, deg=3)
    assert res["status"] == "undetermined" and res["identifiable"] is False
    assert res["n_boot_ok"] == 0
    for k in ("pc", "nu", "pc_ci_lo", "pc_ci_hi", "nu_ci_lo", "nu_ci_hi"):
        assert math.isnan(res[k]), (k, res[k])


def test_grid_must_be_complete() -> None:
    cells = _synthetic_cells(noise=0.0, seed=0, Ls=(8, 12))
    with pytest.raises(ValueError, match="complete"):
        F.bootstrap_crossings(cells[:-1], obs="u4", n_boot=10, seed=0)
    with pytest.raises(ValueError, match="unknown observable"):
        F.bootstrap_crossings(cells, obs="energy", n_boot=10, seed=0)


# --------------------------------------------------------------------------- F5
def test_simulation_is_reproducible_and_streams_are_separated() -> None:
    kw = dict(n_disorder=6, n_records=10, burn_in=5, base_seed=21)
    a = F.simulate_cell(0.11, 6, **kw)
    b = F.simulate_cell(0.11, 6, **kw)
    np.testing.assert_array_equal(a.m2, b.m2)
    np.testing.assert_array_equal(a.energy, b.energy)
    c = F.simulate_cell(0.11, 6, start="hot", **kw)
    assert not np.array_equal(a.m2, c.m2)
    seqs = {
        tuple(F.thermal_seed_sequence(21, p, L, k, st).generate_state(4))
        for p in (0.1, 0.11)
        for L in (8, 12)
        for k in (0, 1)
        for st in ("aligned", "hot")
    }
    assert len(seqs) == 16


def test_chunking_keeps_bonds_per_replicate() -> None:
    """Bonds depend on the replicate index only; chunk size changes thermal streams only."""
    kw = dict(n_disorder=6, n_records=400, burn_in=200, base_seed=4)
    whole = F.simulate_cell(0.12, 4, chunk_size=6, **kw)
    split = F.simulate_cell(0.12, 4, chunk_size=2, **kw)
    # Same bonds -> exact NL energy per realisation agrees within thermal noise.
    assert np.max(np.abs(whole.energy - split.energy)) < 0.1


# --------------------------------------------------------------------------- F6
@pytest.mark.parametrize(
    "kwargs",
    [
        dict(p=0.11, L=5, n_disorder=4, n_records=2, burn_in=0, base_seed=0),
        dict(p=0.11, L=2, n_disorder=4, n_records=2, burn_in=0, base_seed=0),
        dict(p=0.11, L=4, n_disorder=1, n_records=2, burn_in=0, base_seed=0),
        dict(p=0.11, L=4, n_disorder=4, n_records=0, burn_in=0, base_seed=0),
        dict(p=0.11, L=4, n_disorder=4, n_records=2, burn_in=-1, base_seed=0),
        dict(p=0.11, L=4, n_disorder=4, n_records=2, burn_in=0, base_seed=-1),
        dict(p=0.6, L=4, n_disorder=4, n_records=2, burn_in=0, base_seed=0),
        dict(p=0.11, L=4, n_disorder=4, n_records=2, burn_in=0, base_seed=0, start="cold"),
        dict(p=0.11, L=4, n_disorder=4, n_records=2, burn_in=0, base_seed=0, n_skip=0),
    ],
)
def test_invalid_inputs_fail_closed(kwargs: dict) -> None:
    p = kwargs.pop("p")
    L = kwargs.pop("L")
    with pytest.raises(ValueError):
        F.simulate_cell(p, L, **kwargs)


def test_run_fss_requires_burn_in_per_L_and_on_grid_bracket() -> None:
    with pytest.raises(ValueError, match="burn_in"):
        F.run_fss(Ls=[4, 6], ps=[0.1, 0.12, 0.14], n_disorder=2, n_records=1,
                  burn_in={4: 1}, base_seed=0, verbose=False)  # fmt: skip
    with pytest.raises(ValueError, match="bracket"):
        F.run_fss(Ls=[4, 6], ps=[0.1, 0.12, 0.14], n_disorder=2, n_records=1,
                  burn_in={4: 1, 6: 1}, base_seed=0, bracket_ps=[0.13], verbose=False)  # fmt: skip


def test_run_fss_end_to_end_tiny() -> None:
    """Smoke: complete evidence pack structure on a tiny grid (no physics claim)."""
    rep = F.run_fss(
        Ls=[4, 6, 8],
        ps=[0.09, 0.10, 0.11, 0.12, 0.13, 0.14, 0.15],
        n_disorder=8,
        n_records=20,
        burn_in={4: 20, 6: 20, 8: 20},
        base_seed=1,
        n_boot=12,
        bracket_ps=[0.11],
        verbose=False,
    )
    for key in ("claim_tier", "rng_policy", "environment", "parameters", "nishimori_oracles"):
        assert key in rep
    assert len(rep["cells"]) == 21
    assert rep["equilibration_brackets"][0]["L"] == 8
    dbl = rep["equilibration_doubling"][0]
    assert (dbl["burn_in_long"], dbl["burn_in_short"]) == (20, 5)
    assert set(rep["crossings"]["u4"]) == {"4-6", "4-8", "6-8"}
    assert "drop_smallest_L" in rep["collapse"]["u4"]
    assert all(b >= a for a, b in pairwise(rep["parameters"]["ps"]))


# --- Codex P2 (#44): crossings exactly on a grid point --------------------------------
def test_crossing_on_a_sampled_grid_point_is_found() -> None:
    ps = [0.12, 0.13, 0.14]
    assert F.crossing_point(ps, [0.0, 0.0, 0.0], [-0.1, 0.0, 0.1]) == pytest.approx(0.13)
    ps7 = [0.10, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16]
    gap = [-0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03]
    assert F.crossing_point(ps7, [0.5] * 7, [0.5 + g for g in gap]) == pytest.approx(0.13)


def test_crossing_on_a_run_of_zeros_lies_inside_the_run() -> None:
    ps = [0.10, 0.11, 0.12, 0.13, 0.14, 0.15]
    r = F.crossing_point(ps, [0.0] * 6, [-0.2, -0.1, 0.0, 0.0, 0.1, 0.2])
    assert 0.12 <= r <= 0.13


def test_touching_zero_is_not_a_crossing() -> None:
    # Chosen so that a local quadratic around the zero DOES have in-window roots: only
    # the sign logic (both neighbours negative -> touch) keeps this nan.
    ps = [0.12, 0.13, 0.14, 0.15, 0.16]
    assert math.isnan(F.crossing_point(ps, [0.0] * 5, [-0.2, 0.0, -0.01, -0.02, -0.3]))


# --- Codex P2 (#44): checkerboard kernel must escape zero-field cycles -----------------
@pytest.mark.parametrize("beta", [nishimori_beta(0.11), 0.3, 2.0])
def test_flip_table_detailed_balance_and_full_support(beta: float) -> None:
    t = F._flip_table(beta).astype(np.float64)
    x = np.arange(-4, 5)
    assert np.all((t > 0.0) & (t < 1.0))  # every site may keep AND flip -> no forced moves
    np.testing.assert_allclose(t / t[::-1], np.exp(-2.0 * beta * x), rtol=1e-5)


# --- Codex P2 (PR #76): rare heat-bath transitions need float64 table + 53-bit uniforms --
@pytest.mark.parametrize("p", [0.01, 0.001])
def test_flip_table_resolves_rare_transitions_in_both_directions(p: float) -> None:
    beta = nishimori_beta(p)
    t = F._flip_table(beta)
    assert t.dtype == np.float64
    x = np.arange(-4, 5)
    exact = np.array([1.0 / (1.0 + math.exp(2.0 * beta * v)) for v in x])
    np.testing.assert_allclose(t, exact, rtol=1e-13)
    # The s*h=-4 entry is 1 - O(1e-8..1e-12): float32 rounded it to exactly 1.
    comp = math.exp(-8.0 * beta) / (1.0 + math.exp(-8.0 * beta))
    assert abs((1.0 - t[0]) - comp) <= 2.0**-52, (1.0 - t[0], comp)
    np.testing.assert_allclose(t / t[::-1], np.exp(-2.0 * beta * x), rtol=1e-12)


def test_generator_grid_assumption() -> None:
    """Anchor of the quantizing stub below: numpy's float32 uniforms lie on the 2^-24 grid,
    float64 uniforms on the 2^-53 grid (Generator.random)."""
    rng = np.random.default_rng(0)
    u32 = rng.random(10**5, dtype=np.float32).astype(np.float64) * 2.0**24
    u64 = rng.random(10**5) * 2.0**53
    assert np.all(u32 == np.floor(u32)) and np.all(u64 == np.floor(u64))
    assert not np.all(u64 / 2.0**29 == np.floor(u64 / 2.0**29))  # really finer than 2^-24


class _QuantizedUniform:
    """Returns the constant ``v`` rounded DOWN to the resolution of the requested dtype,
    exactly like numpy's Generator.random quantizes (2^-24 for float32, 2^-53 for float64)."""

    def __init__(self, v: float) -> None:
        self.v = v
        self.dtypes: list[np.dtype] = []

    def random(self, size, dtype=np.float64):
        bits = 24 if np.dtype(dtype) == np.float32 else 53
        self.dtypes.append(np.dtype(dtype))
        return np.full(size, math.floor(self.v * 2.0**bits) / 2.0**bits, dtype=dtype)


@pytest.mark.parametrize(("u", "flips"), [(3e-8, False), (5e-9, True)])
def test_heatbath_compares_a_53_bit_uniform(u: float, flips: bool) -> None:
    """Ferromagnetic L=4, all spins up: every site has s*h = 4, exact flip probability
    1.041e-8 at p=0.01. A draw of 3e-8 must NOT flip; float32 rounds it to 0 -> flip. A
    draw of 5e-9 must flip (positive control: the comparison itself works)."""
    L, beta = 4, nishimori_beta(0.01)
    j = np.ones((1, L, L), dtype=np.int8)
    s = np.ones((1, L, L), dtype=np.int8)
    ii, jj = np.indices((L, L))
    even = ((ii + jj) % 2 == 0)[None, :, :]
    rng = _QuantizedUniform(u)
    out = F._heatbath_sweep_batch(
        s, j, j, np.roll(j, 1, axis=2), np.roll(j, 1, axis=1), F._flip_table(beta), even, rng
    )
    assert all(d == np.float64 for d in rng.dtypes), rng.dtypes
    assert bool(np.any(out[even] == -1)) is flips, out


def test_stripe_configuration_escapes_zero_field_cycle() -> None:
    """All J=+1, rows of alternating uniform sign: every local field is 0. The old
    Metropolis checkerboard flipped every site -> 2-cycle with m^2 = 0 forever."""
    L, B, beta = 4, 64, nishimori_beta(0.11)
    ones = np.ones((L, L), dtype=np.int8)
    jx = np.broadcast_to(ones, (B, L, L)).copy()
    jy = jx.copy()
    rows = np.where(np.arange(L) % 2 == 0, 1, -1).astype(np.int8)
    s = np.broadcast_to(rows[:, None], (B, L, L)).astype(np.int8).copy()
    ii, jj = np.indices((L, L))
    even = ((ii + jj) % 2 == 0)[None, :, :]
    args = (jx, jy, np.roll(jx, 1, axis=2), np.roll(jy, 1, axis=1), F._flip_table(beta), even)
    rng = np.random.default_rng(7)
    for _ in range(200):
        s = F._heatbath_sweep_batch(s, *args, rng)
    m2 = []
    for _ in range(400):
        s = F._heatbath_sweep_batch(s, *args, rng)
        m2.append(float(np.mean((s.astype(np.float64).sum(axis=(1, 2)) / (L * L)) ** 2)))
    bonds = RBIMBonds(jx=ones, jy=ones, p=0.11, L=L, seed=0)
    _, m2_exact = _exact_e_m2(bonds, beta)
    assert m2_exact > 0.99
    assert abs(np.mean(m2) - m2_exact) < 0.01, (np.mean(m2), m2_exact)


def test_evidence_json_is_strict_and_missing_crossings_are_null():
    """A crossing that does not exist was written as the non-standard NaN token."""
    import json
    from pathlib import Path

    from adaptiverg_qec.rbim_fss import _json_safe

    safe = _json_safe({"a": float("nan"), "b": [1.5, float("inf")], "c": np.float64("nan")})
    assert safe == {"a": None, "b": [1.5, None], "c": None}
    json.dumps(safe, allow_nan=False)
    path = Path(__file__).resolve().parents[1] / "results" / "rbim-nishimori-fss-mc.json"

    def no_constants(token):
        raise AssertionError(f"non-standard JSON token {token}")

    json.loads(path.read_text(encoding="utf-8"), parse_constant=no_constants)


# --- Issue #77/#78: rank loss, boundary fits, refusal accounting, standard errors -------------


def test_rank_deficient_polynomial_block_is_refused() -> None:
    """R3-02: a perfect-collapse design with only THREE distinct scaling variables z does not
    determine a cubic. QR returns a column outside the span of the block, so the old verdict
    rested on an arbitrary direction."""
    pc, nu, norm = 0.11, 1.5, 20.0
    Ls = np.repeat([6.0, 8.0, 10.0, 12.0], 3)
    ps = pc + np.tile([-0.5, 0.25, 0.75], 4) / (Ls ** (1 / nu) * norm)
    z = (ps - pc) * Ls ** (1 / nu) * norm
    X = np.column_stack([z**k for k in range(4)])
    assert np.linalg.matrix_rank(X) == 3
    q, _ = np.linalg.qr(X)
    u = np.linalg.svd(X)[0][:, :3]
    assert np.linalg.norm(q - u @ (u.T @ q)) > 0.5  # a full spurious direction
    args = (ps, Ls, np.ones(12), np.full(12, 0.02), pc, nu)
    assert _ident_verdict(*args, np.array([1.0, 0.5, 0.1, 0.02]), norm) is False
    # positive control: three distinct z determine a quadratic, and L varies at fixed z
    assert _ident_verdict(*args, np.array([1.0, 0.5, 0.1]), norm) is True


@pytest.mark.parametrize(("pc_true", "nu_true"), [(0.14, 1.5), (0.109, 30.0)])
def test_fit_on_a_parameter_bound_is_not_an_estimate(pc_true: float, nu_true: float) -> None:
    """Threshold outside the window, or curves without any L dependence (nu -> inf)."""
    y = np.tanh((_PS_ID - pc_true) * _LS_ID ** (1 / nu_true) * 3)
    f = F.fit_collapse(_PS_ID, _LS_ID, y, np.full(28, 0.02), pc0=0.11, nu0=1.5)
    assert f.at_bound and not f.determined
    assert f.undetermined_reason == "at_parameter_bound"
    ok = F.fit_collapse(_PS_ID, _LS_ID, _G_ID, np.full(28, 0.02), pc0=0.11, nu0=1.5)
    assert ok.determined and ok.undetermined_reason is None and not ok.at_bound


def test_worst_case_ci_places_failures_at_the_unfavourable_end() -> None:
    b = np.random.default_rng(3).normal(0.11, 0.001, 400)
    assert F.worst_case_ci(b) == F._percentiles(b)[:2]  # no failures: identical
    b5 = b.copy()
    b5[:5] = np.nan  # 1.25 % < 2.5 %: finite and never narrower than the conditional CI
    lo, hi = F.worst_case_ci(b5)
    clo, chi, _ = F._percentiles(b5)
    assert lo <= clo and hi >= chi
    b40 = b.copy()
    b40[:40] = np.nan  # 10 %: both ends may lie outside the window
    assert all(math.isnan(v) for v in F.worst_case_ci(b40))
    assert all(math.isfinite(v) for v in F._percentiles(b40))  # the conditional CI hides it


def test_refused_replicates_are_counted_by_reason() -> None:
    P, LL, Y = _PS_ID, _LS_ID, 1.3 + 0.4 * _G_ID
    flat, bad = np.full(28, 1.3), Y.copy()
    bad[0] = np.nan
    edge = np.tanh((P - 0.14) * LL ** (1 / 1.5) * 3)
    r = F.summarize_collapse(
        P, LL, Y, np.full(28, 0.02), np.array([Y, flat, bad, edge]), pc0=0.11, nu0=1.5, deg=3
    )
    assert r["n_boot_ok"] == 1 and r["n_boot"] == 4
    # three of four refits refused: no unconditional interval, hence no threshold
    assert (r["status"], r["undetermined_reason"]) == ("undetermined", "refits_refused")
    assert r["boot_refused"] == {
        "not_identifiable": 1,
        "non_finite_observable": 1,
        "at_parameter_bound": 1,
    }


@pytest.mark.parametrize(("n_refused", "status"), [(2, "estimated"), (10, "undetermined")])
def test_refusal_share_decides_at_the_interval_level(n_refused: int, status: str) -> None:
    """2.5 % per side is what a 95 % interval can lose: 1 % refused refits pass, 5 % do not."""
    rng, Y = np.random.default_rng(0), 1.3 + 0.4 * _G_ID
    Yb = Y + rng.normal(0, 0.002, (200, Y.size))
    Yb[:n_refused] = 1.3
    r = F.summarize_collapse(_PS_ID, _LS_ID, Y, np.full(28, 0.002), Yb, pc0=0.11, nu0=1.5, deg=3)
    assert r["status"] == status and r["n_boot_ok"] == 200 - n_refused
    keys = ("pc", "nu", "pc_ci_lo", "pc_boot_se", "nu_ci_hi", "pc_ci_worst_lo", "nu_ci_worst_hi")
    assert {math.isfinite(r[k]) for k in keys} == {status == "estimated"}


@pytest.mark.parametrize("n_boot", [0, 9, -1, True, 20.0, "40"])
def test_n_boot_is_validated(n_boot) -> None:
    cells = _synthetic_cells(noise=0.05, seed=0, Ls=(8, 12))
    for fn in (F.bootstrap_crossings, F.bootstrap_collapse):
        with pytest.raises(ValueError, match="n_boot"):
            fn(cells, obs="u4", n_boot=n_boot, seed=0)


def test_cell_standard_errors_match_the_disorder_bootstrap() -> None:
    """Independent check of the delta method: resampled realisations of a real cell."""
    c = F.simulate_cell(0.11, 6, n_disorder=400, n_records=60, burn_in=200, base_seed=5)
    se = F.cell_standard_errors(c)
    rng = np.random.default_rng(1)
    bs = [F.cell_stats(c, rng.integers(400, size=400)) for _ in range(2000)]
    for key in ("u4", "xi_over_l", "m2", "q2"):
        ref = float(np.std([getattr(b, key) for b in bs], ddof=1))
        assert se[f"{key}_se"] == pytest.approx(ref, rel=0.10), key


def test_run_fss_brackets_every_requested_size() -> None:
    kw = dict(
        Ls=[4, 6], ps=[0.09, 0.10, 0.11, 0.12, 0.13], n_disorder=6, n_records=10,
        burn_in={4: 8, 6: 8}, base_seed=1, n_boot=10, bracket_ps=[0.11], verbose=False,
    )  # fmt: skip
    rep = F.run_fss(**kw, bracket_Ls=[4, 6])
    assert [b["L"] for b in rep["equilibration_brackets"]] == [4, 6]
    assert [b["L"] for b in rep["equilibration_doubling"]] == [4, 6]
    assert rep["parameters"]["bracket_Ls"] == [4, 6]
    for row in rep["cells"]:
        assert row["u4_se"] > 0 and row["xi_over_l_se"] > 0
        assert row["ess_records"] == pytest.approx(10 / (2 * row["tau_int_records"]))
    with pytest.raises(ValueError, match="subset"):
        F.run_fss(**kw, bracket_Ls=[8])


def test_equilibration_verdict_combines_signed_brackets() -> None:
    def br(L, *zs):
        return [{"L": L, "z": z} for z in zs]

    v = F.equilibration_verdict([*br(6, 0.4, -0.6), *br(10, 2.5, 2.4), *br(12, 3.1, -3.0)])
    assert v["6"]["certified"] is True
    assert v["10"]["certified"] is False and v["10"]["z_combined"] == pytest.approx(3.465, abs=1e-3)
    assert v["12"]["certified"] is False  # single violation although the signs cancel
    for bad in (float("nan"), None):  # None = NaN after the strict-JSON round trip
        assert F.equilibration_verdict(br(8, 0.1, bad))["8"]["certified"] is False


def test_short_burn_in_artefact_is_flagged_as_not_equilibrated() -> None:
    """Real negative control: with 16000 sweeps the L = 12 bracket fails (z = 3.07); it closes
    with 64000 sweeps on the same bonds."""
    import json
    from pathlib import Path

    res = Path(__file__).resolve().parents[1] / "results"
    rep = json.loads((res / "rbim-nishimori-fss-mc-float64.json").read_text(encoding="utf-8"))
    v = F.equilibration_verdict(rep["equilibration_brackets"])
    assert v["6"]["certified"] and v["8"]["certified"] and not v["12"]["certified"]


def test_committed_long_burn_in_artefact_is_certified() -> None:
    import json
    from pathlib import Path

    f = Path(__file__).resolve().parents[1] / "results" / "rbim-nishimori-fss-mc-float64-long.json"
    rep = json.loads(f.read_text(encoding="utf-8"), parse_constant=lambda c: pytest.fail(c))
    v = F.equilibration_verdict(rep["equilibration_brackets"])
    assert set(v) == {"6", "8", "10", "12"} and all(r["certified"] for r in v.values())
    assert rep["nishimori_oracles"]["all_pass_4sigma"] is True
    assert round(rep["collapse"]["xi_over_l"]["all_L"]["pc"], 4) == 0.1095


def test_interval_exists_scales_with_the_level() -> None:
    b = np.linspace(0.10, 0.12, 200)
    assert F.interval_exists(b) and F.interval_exists(b, 0.2)
    for n_failed, alpha, expected in ((2, 0.05, True), (10, 0.05, False), (10, 0.2, True)):
        c = b.copy()
        c[:n_failed] = np.nan
        assert F.interval_exists(c, alpha) is expected
        assert F.interval_exists(c, 0.05) == all(map(math.isfinite, F.worst_case_ci(c)))
    assert not F.interval_exists(np.array([])) and not F.interval_exists(np.array([0.11]))
    assert not F.interval_exists(np.full(50, np.nan))


def test_point_in_interval_includes_the_ends_and_refuses_nan() -> None:
    nan = float("nan")
    assert F.point_in_interval(1.0, 1.0, 2.0) and F.point_in_interval(2.0, 1.0, 2.0)
    assert not F.point_in_interval(0.99, 1.0, 2.0) and not F.point_in_interval(2.01, 1.0, 2.0)
    for args in ((nan, 1.0, 2.0), (1.5, nan, 2.0), (1.5, 1.0, nan)):
        assert not F.point_in_interval(*args)


@pytest.mark.parametrize(("pc", "nu"), [(0.112, 1.53), (0.106, 1.53), (0.109, 2.2), (0.109, 1.1)])
def test_point_outside_its_own_interval_is_undetermined(pc: float, nu: float) -> None:
    """Issue #77: replicates that consistently fit another p_c or nu contradict the point fit."""
    noise = np.random.default_rng(0).normal(0, 1e-3, (40, _PS_ID.size))
    for pc_b, nu_b, status in ((pc, nu, "undetermined"), (0.109, 1.53, "estimated")):
        Yb = 1.3 + 0.4 * np.tanh((_PS_ID - pc_b) * _LS_ID ** (1 / nu_b) * 3) + noise
        Y, sigma = 1.3 + 0.4 * _G_ID, np.full(28, 1e-3)
        r = F.summarize_collapse(_PS_ID, _LS_ID, Y, sigma, Yb, pc0=0.11, nu0=1.5, deg=3)
        assert r["status"] == status and r["n_boot_ok"] == 40
        keys = ("pc", "nu", "pc_ci_lo", "nu_ci_hi", "pc_boot_se", "pc_ci_worst_lo")
        assert {math.isfinite(r[k]) for k in keys} == {status == "estimated"}
        if status == "undetermined":
            assert r["undetermined_reason"] == "point_outside_interval"
