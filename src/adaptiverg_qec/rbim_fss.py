"""Multi-L finite-size scaling of the 2D +/-J RBIM on the Nishimori line (Issue #43).

Research gate for an OWN numerical estimate of the Nishimori point ``p_c``. The
small single-L ``|m|`` scan of Inkr.4 was statistically underpowered (it moved
from ``p*~0.11`` to ``0.155`` once the RNG streams were separated correctly).
This module replaces "steepest |m| drop at one L" by the standard FSS toolkit:

* several lattice sizes ``L`` and a dense ``p`` grid around the Nishimori point,
* dimensionless observables whose curves CROSS at ``p_c`` (Binder ratio
  ``U4 = [<m^4>]/[<m^2>]^2`` and second-moment ``xi/L``),
* a scaling-collapse fit ``U(p, L) = f((p - p_c) L^{1/nu})`` for ``(p_c, nu)``,
* bootstrap over disorder realisations (cells are independent) for every CI.

Exact Nishimori-line oracles (independent of any fit, valid at EVERY finite L):

* **Internal energy** (Nishimori 1981): ``[<E>]/N = -2 tanh(beta_N) = -2 (1 - 2p)``
  on the square lattice (two bonds per spin). Checks bond convention + sampler.
* **Correlation identity** ``[<s_i s_j>] = [<s_i s_j>^2]``; summed over ``i, j`` it
  gives ``[<m^2>] = [<q^2>]`` with the two-replica overlap ``q``. It holds only
  in equilibrium; a hot start with too little burn-in violates it.

Equilibration is additionally checked by BRACKETING (:func:`equilibration_bracket`):
the same disorder realisations are run from a hot and from an aligned start and
the paired difference of ``[<m^2>]`` must vanish. On the Nishimori line the
aligned start is the gauge image of the *planted* configuration (Nishimori
gauge argument; "quiet planting", Krzakala & Zdeborova, PRL 102, 238701 (2009)):
the chain is then stationary for every gauge-invariant observable (e.g. the
energy is exact from t=0), and ``m^2`` relaxes from ABOVE as the equilibrium
auto-overlap decays, whereas the hot start coarsens from BELOW. Agreement of
both is a two-sided thermalisation certificate. Measured with the earlier
checkerboard Metropolis kernel (L=16, p=0.11, 96 realisations): after 1000
sweeps aligned 0.631 vs hot 0.544 (not equilibrated; the identity gate fires
for the hot start, z=3.2), after >=3000 sweeps both 0.59 +- 0.02. The aligned
start therefore is the production default.

Sampler: vectorised checkerboard heat-bath (Glauber) over a batch of disorder
realisations x 2 thermal replicas. The RBIM Wolff single-cluster update of
:mod:`rbim_nishimori` is deliberately NOT used here: at the Nishimori point
(``beta_N ~ 1.05``, ``P_add ~ 0.88``) the cluster covered 99.4% of the lattice
(measured), i.e. it degenerates to a global spin flip at the cost of an O(L)
BFS -- no decorrelation gain.

Random streams: bonds of replicate ``r`` come from
:func:`rbim_scan.derive_stream_seeds` (``policy="independent"``, the same bonds as
the seeded scan path); the batched thermal stream is a separate ``SeedSequence``
keyed by ``(base_seed, L, p, chunk, start)`` with its own tag, so no two cells and
no bond/thermal pair share a generator, while a hot/aligned bracket reuses the
BONDS (paired comparison) with different thermal streams.

Literature anchor (NOT a unit test for a small MC run): Hasenbusch, Parisen
Toldin, Pelissetto, Vicari, Phys. Rev. E 77, 051115 (2008): ``p_c = 0.10919(7)``
(their ``p* = 0.89081(7)`` counts +J bonds), ``y_1 = 0.655(15)`` ->
``nu = 1/y_1 = 1.53(4)``; Honecker, Picco, Pujol, PRL 87, 047201 (2001):
``p_c = 0.1094(2)``.

Claim ceiling: small L (Python/numpy) -> corrections to scaling are not
controlled; the result is "FSS-supported simulation, small L", never a frontier
value. The drift of pairwise crossings with L is reported instead of hidden.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import optimize

from .autocorr import integrated_autocorr_time
from .rbim_nishimori import nishimori_beta, sample_bonds
from .rbim_scan import _float64_words, derive_stream_seeds

__all__ = [
    "LITERATURE_PC",
    "LITERATURE_NU",
    "CellSamples",
    "CellStats",
    "NishimoriCheck",
    "CollapseFit",
    "simulate_cell",
    "cell_stats",
    "cell_standard_errors",
    "nishimori_energy",
    "nishimori_checks",
    "equilibration_bracket",
    "equilibration_doubling",
    "equilibration_verdict",
    "crossing_point",
    "fit_collapse",
    "worst_case_ci",
    "interval_exists",
    "summarize_crossing",
    "summarize_collapse",
    "bootstrap_crossings",
    "bootstrap_collapse",
    "run_fss",
]

LITERATURE_PC: float = 0.10919
"""Hasenbusch et al. PRE 77, 051115 (2008): p_c = 0.10919(7) (= 1 - p*, p* = 0.89081)."""
LITERATURE_PC_ERR: float = 0.00007
LITERATURE_NU: float = 1.0 / 0.655
"""nu = 1/y_1 with y_1 = 0.655(15) (same reference) -> 1.53(4)."""
LITERATURE_NU_ERR: float = LITERATURE_NU * 0.015 / 0.655

_THERMAL_TAG = 0x46535354  # "FSST": separates the batched thermal stream from bond streams
_START_CODE = {"aligned": 0, "hot": 1}


# ---------------------------------------------------------------------------
# Streams
# ---------------------------------------------------------------------------
def thermal_seed_sequence(
    base_seed: int, p: float, L: int, chunk: int, start: str = "aligned"
) -> np.random.SeedSequence:
    """Independent thermal stream of one (p, L, chunk, start) cell."""
    if not isinstance(base_seed, (int, np.integer)) or int(base_seed) < 0:
        raise ValueError(f"base_seed must be a non-negative integer, got {base_seed!r}")
    if not isinstance(chunk, (int, np.integer)) or int(chunk) < 0:
        raise ValueError(f"chunk must be a non-negative integer, got {chunk!r}")
    if start not in _START_CODE:
        raise ValueError(f"start must be 'aligned' or 'hot', got {start!r}")
    p_lo, p_hi = _float64_words(p)
    return np.random.SeedSequence(
        [int(base_seed), int(L), int(chunk), _THERMAL_TAG, _START_CODE[start], p_lo, p_hi]
    )


# ---------------------------------------------------------------------------
# Batched heat-bath sampler
# ---------------------------------------------------------------------------
def _flip_table(beta: float) -> np.ndarray:
    """Heat-bath (Glauber) flip probability indexed by ``s*h + 4``, ``h`` in -4..4.

    ``P(flip) = pi(-s) / (pi(s) + pi(-s)) = 1 / (1 + exp(2 beta s h))``: detailed
    balance per site (``P(x)/P(-x) = exp(-2 beta x)``) and ``0 < P < 1`` for every
    field at finite beta. The previous Metropolis table ``min(1, exp(-2 beta s h))``
    flipped every zero-field site with probability 1, so a deterministic checkerboard
    scan could cycle forever between a configuration and its negative (e.g. uniform
    rows of alternating sign on ferromagnetic bonds: every field is 0) -- a reducible
    chain (Codex review, PR #44).

    Kept in float64 (Codex review, PR #76): at p=0.01 the s*h=-4 entry is 1 - 1.04e-8,
    which float32 rounds to exactly 1 (the reverse transition became forced).
    """
    return 1.0 / (1.0 + np.exp(2.0 * beta * np.arange(-4, 5, dtype=np.float64)))


def _heatbath_sweep_batch(
    s: np.ndarray,
    jx: np.ndarray,
    jy: np.ndarray,
    jx_left: np.ndarray,
    jy_up: np.ndarray,
    flip_table: np.ndarray,
    even: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """One checkerboard heat-bath sweep for a batch ``s`` of shape (B, L, L).

    Axis 2 is x (``jx[i, j]`` couples (i, j)-(i, j+1)), axis 1 is y (``jy[i, j]``
    couples (i, j)-(i+1, j)) -- the :class:`rbim_nishimori.RBIMBonds` convention.
    With the integer local field ``h`` a site is flipped with probability
    ``flip_table[s*h + 4]`` (:func:`_flip_table`). Sites of one colour have no common
    bond, so each colour half-step draws EXACTLY from the conditional distribution of
    that colour given the other (a two-block systematic-scan Gibbs sampler, Geman &
    Geman 1984; Glauber 1963 single-site rates). Because every conditional has full
    support at finite beta, one sweep reaches every configuration with positive
    probability: the sweep kernel is irreducible and aperiodic with stationary
    distribution pi_J. Trade-off: for two-state spins Metropolis dominates heat-bath
    in the Peskun order (random scan, Peskun 1973), i.e. somewhat longer
    autocorrelation times are accepted in exchange for a provably ergodic scan.
    """
    for mask in (even, ~even):
        h = (
            jx * np.roll(s, -1, axis=2)
            + jx_left * np.roll(s, 1, axis=2)
            + jy * np.roll(s, -1, axis=1)
            + jy_up * np.roll(s, 1, axis=1)
        )
        prob = flip_table[(s * h).astype(np.intp) + 4]
        # 53-bit uniform in [0, 1) (Codex review, PR #76): P(u < prob) = ceil(prob 2^53) / 2^53,
        # absolute error < 2^-53 ~ 1.1e-16 per update. The former float32 draw (24 bits) flipped
        # with probability >= 2^-24 ~ 6.0e-8 whenever u == 0, i.e. 5.7x the exact 1.04e-8 of an
        # s*h=4 site at p=0.01 and ~5.9e4x at p=0.001.
        flip = mask & (rng.random(s.shape) < prob)
        s = np.where(flip, -s, s).astype(np.int8)
    return s


@dataclass(frozen=True)
class CellSamples:
    """Per-realisation thermal averages of one (p, L) cell (both replicas pooled).

    Every observable array has shape ``(n_disorder,)``; the bootstrap resamples rows.
    """

    p: float
    L: int
    beta: float
    n_disorder: int
    n_records: int
    burn_in: int
    n_skip: int
    start: str
    m2: np.ndarray
    m4: np.ndarray
    q2: np.ndarray
    q4: np.ndarray
    fk: np.ndarray
    """<|S(k_min)|^2>/N, averaged over the x and y minimal momenta."""
    energy: np.ndarray
    """<E>/N per realisation."""
    tau_int_records: float
    """tau_int (in records) of the disorder-mean m^2 series (first chunk)."""
    wall_seconds: float = field(default=0.0, compare=False)


def simulate_cell(
    p: float,
    L: int,
    *,
    n_disorder: int,
    n_records: int,
    burn_in: int,
    base_seed: int,
    n_skip: int = 1,
    start: str = "aligned",
    chunk_size: int = 256,
) -> CellSamples:
    """Simulate ``n_disorder`` realisations x 2 replicas at (p, beta_N(p), L).

    ``burn_in`` and ``n_skip`` count heat-bath sweeps. ``start`` is ``"aligned"``
    (planted-gauge start, production default) or ``"hot"`` (uniform random).
    """
    if not isinstance(L, (int, np.integer)) or L < 4 or L % 2:
        raise ValueError(f"L must be an even integer >= 4, got {L}")
    for name, v, lo in (
        ("n_disorder", n_disorder, 2),
        ("n_records", n_records, 1),
        ("n_skip", n_skip, 1),
        ("chunk_size", chunk_size, 1),
    ):
        if not isinstance(v, (int, np.integer)) or v < lo:
            raise ValueError(f"{name} must be an integer >= {lo}, got {v!r}")
    if not isinstance(burn_in, (int, np.integer)) or burn_in < 0:
        raise ValueError(f"burn_in must be an integer >= 0, got {burn_in!r}")
    if start not in _START_CODE:
        raise ValueError(f"start must be 'aligned' or 'hot', got {start!r}")
    beta = nishimori_beta(p)
    n = L * L
    t0 = time.perf_counter()
    flip_table = _flip_table(beta)
    ii, jj = np.indices((L, L))
    even = ((ii + jj) % 2 == 0)[None, :, :]
    phase = np.exp(2j * np.pi * np.arange(L) / L)

    out = {k: np.empty(n_disorder) for k in ("m2", "m4", "q2", "q4", "fk", "energy")}
    tau_records = float("nan")
    for chunk, lo in enumerate(range(0, n_disorder, chunk_size)):
        hi = min(lo + chunk_size, n_disorder)
        R = hi - lo
        jx = np.empty((R, L, L), dtype=np.int8)
        jy = np.empty((R, L, L), dtype=np.int8)
        for k, rep in enumerate(range(lo, hi)):
            seeds = derive_stream_seeds(base_seed=base_seed, p=p, L=L, replicate=rep)
            b = sample_bonds(p, L, seed=seeds.bond_seed)
            jx[k], jy[k] = b.jx, b.jy
        jx2 = np.concatenate([jx, jx])  # replica a = rows [0, R), replica b = [R, 2R)
        jy2 = np.concatenate([jy, jy])
        jx_left = np.roll(jx2, 1, axis=2)
        jy_up = np.roll(jy2, 1, axis=1)
        rng = np.random.default_rng(thermal_seed_sequence(base_seed, p, L, chunk, start))
        if start == "aligned":
            s = np.ones((2 * R, L, L), dtype=np.int8)
        else:
            s = np.where(rng.random((2 * R, L, L)) < 0.5, np.int8(1), np.int8(-1))
        args = (jx2, jy2, jx_left, jy_up, flip_table, even, rng)

        for _ in range(burn_in):
            s = _heatbath_sweep_batch(s, *args)
        acc = {k: np.zeros(R) for k in out}
        trace = np.empty(n_records)
        for t in range(n_records):
            for _ in range(n_skip):
                s = _heatbath_sweep_batch(s, *args)
            sf = s.astype(np.float64)
            m = sf.sum(axis=(1, 2)) / n
            m_sq = m * m
            q = (sf[:R] * sf[R:]).sum(axis=(1, 2)) / n
            sx = sf.sum(axis=1) @ phase  # sum over y, Fourier transform in x
            sy = sf.sum(axis=2) @ phase
            fk = 0.5 * (np.abs(sx) ** 2 + np.abs(sy) ** 2) / n
            bond = jx2 * sf * np.roll(sf, -1, axis=2) + jy2 * sf * np.roll(sf, -1, axis=1)
            e = -bond.sum(axis=(1, 2)) / n
            m2_pair = 0.5 * (m_sq[:R] + m_sq[R:])
            acc["m2"] += m2_pair
            acc["m4"] += 0.5 * (m_sq[:R] ** 2 + m_sq[R:] ** 2)
            acc["q2"] += q * q
            acc["q4"] += q**4
            acc["fk"] += 0.5 * (fk[:R] + fk[R:])
            acc["energy"] += 0.5 * (e[:R] + e[R:])
            trace[t] = m2_pair.mean()
        for k in out:
            out[k][lo:hi] = acc[k] / n_records
        if chunk == 0 and n_records >= 8:
            tau_records = integrated_autocorr_time(trace).tau_int

    return CellSamples(
        p=float(p),
        L=int(L),
        beta=float(beta),
        n_disorder=int(n_disorder),
        n_records=int(n_records),
        burn_in=int(burn_in),
        n_skip=int(n_skip),
        start=start,
        tau_int_records=float(tau_records),
        wall_seconds=time.perf_counter() - t0,
        **out,
    )


# ---------------------------------------------------------------------------
# Cell statistics + exact Nishimori oracles
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CellStats:
    """Disorder-averaged dimensionless observables of one cell."""

    p: float
    L: int
    u4: float
    """Binder ratio [<m^4>]/[<m^2>]^2 (1 deep in FM, 3 for a Gaussian PM)."""
    xi_over_l: float
    """Second-moment xi/L from chi = N[<m^2>] and F = [<|S(k_min)|^2>]/N."""
    m2: float
    q2: float
    energy: float


def _u4(m2: np.ndarray, m4: np.ndarray) -> float:
    a = float(np.mean(m2))
    return float(np.mean(m4)) / (a * a) if a > 0 else float("nan")


def _xi_over_l(m2: np.ndarray, fk: np.ndarray, L: int) -> float:
    chi = float(np.mean(m2)) * L * L
    f = float(np.mean(fk))
    if f <= 0.0 or chi <= f:
        return float("nan")
    return math.sqrt(chi / f - 1.0) / (2.0 * math.sin(math.pi / L)) / L


def cell_stats(c: CellSamples, idx: np.ndarray | None = None) -> CellStats:
    """Observables of a cell, optionally on a bootstrap row selection ``idx``."""
    if idx is None:
        idx = np.arange(c.n_disorder)
    return CellStats(
        p=c.p,
        L=c.L,
        u4=_u4(c.m2[idx], c.m4[idx]),
        xi_over_l=_xi_over_l(c.m2[idx], c.fk[idx], c.L),
        m2=float(np.mean(c.m2[idx])),
        q2=float(np.mean(c.q2[idx])),
        energy=float(np.mean(c.energy[idx])),
    )


def cell_standard_errors(c: CellSamples) -> dict[str, float]:
    """Disorder standard errors of the cell observables (delta method, realisations iid).

    ``U4 = B/A^2`` and ``xi/L = g(R)``, ``R = N A/F`` are smooth functions of the means
    ``A = [<m^2>]``, ``B = [<m^4>]``, ``F = [<|S(k)|^2>]/N``; the SE is that of the mean of the
    linearised per-realisation influence values. The thermal noise of each realisation is
    contained in the scatter between realisations and needs no separate term.
    """
    n = c.n_disorder

    def sem(x: np.ndarray) -> float:
        return float(np.std(x, ddof=1) / math.sqrt(n)) if n > 1 else float("nan")

    a, b, f = float(np.mean(c.m2)), float(np.mean(c.m4)), float(np.mean(c.fk))
    u4_se = sem(c.m4 / (a * a) - 2.0 * b * c.m2 / a**3) if a > 0 else float("nan")
    xi = _xi_over_l(c.m2, c.fk, c.L)
    if math.isfinite(xi) and xi > 0.0:
        ratio = a * c.L * c.L / f
        d_ratio = c.L * c.L * (c.m2 / f - a * c.fk / (f * f))
        xi_se = 0.5 * xi / (ratio - 1.0) * sem(d_ratio)
    else:
        xi_se = float("nan")
    return {
        "u4_se": u4_se,
        "xi_over_l_se": xi_se,
        "m2_se": sem(c.m2),
        "q2_se": sem(c.q2),
    }


def nishimori_energy(p: float) -> float:
    """Exact disorder-averaged energy per spin on the Nishimori line (square lattice)."""
    return -2.0 * math.tanh(nishimori_beta(p))


def _z(x: np.ndarray, target: float = 0.0) -> float:
    """(mean - target) / SEM over realisations."""
    sem = float(np.std(x, ddof=1) / math.sqrt(x.size))
    mean = float(np.mean(x))
    if sem == 0.0:
        return 0.0 if mean == target else math.copysign(math.inf, mean - target)
    return (mean - target) / sem


@dataclass(frozen=True)
class NishimoriCheck:
    """Exact-oracle residuals of one cell, in units of their disorder SEM."""

    p: float
    L: int
    energy: float
    energy_exact: float
    energy_z: float
    m2_minus_q2: float
    identity_z: float
    """([<m^2>] - [<q^2>]) / SEM of the per-realisation difference (paired)."""

    def passes(self, z_max: float = 4.0) -> bool:
        return abs(self.energy_z) < z_max and abs(self.identity_z) < z_max


def nishimori_checks(c: CellSamples) -> NishimoriCheck:
    """Both exact Nishimori-line oracles for one cell."""
    e_exact = nishimori_energy(c.p)
    d = c.m2 - c.q2
    return NishimoriCheck(
        p=c.p,
        L=c.L,
        energy=float(np.mean(c.energy)),
        energy_exact=e_exact,
        energy_z=_z(c.energy, e_exact),
        m2_minus_q2=float(np.mean(d)),
        identity_z=_z(d),
    )


def equilibration_bracket(aligned: CellSamples, hot: CellSamples) -> dict[str, float]:
    """Paired hot-vs-aligned comparison on IDENTICAL disorder realisations.

    Both cells must share (p, L, n_disorder) and the bond streams (same
    ``base_seed``); the thermal streams differ. Returns the paired difference of
    the per-realisation ``<m^2>`` and its z-score; ``|z| < 3`` certifies that
    neither start still remembers its initial condition at the resolution of the
    disorder statistics.
    """
    if (aligned.p, aligned.L, aligned.n_disorder) != (hot.p, hot.L, hot.n_disorder):
        raise ValueError("bracket needs the same (p, L, n_disorder) for both starts")
    if aligned.start != "aligned" or hot.start != "hot":
        raise ValueError("first argument must be the aligned run, second the hot run")
    d = aligned.m2 - hot.m2
    return {
        "p": aligned.p,
        "L": aligned.L,
        "m2_aligned": float(np.mean(aligned.m2)),
        "m2_hot": float(np.mean(hot.m2)),
        "diff": float(np.mean(d)),
        "z": _z(d),
        "u4_aligned": _u4(aligned.m2, aligned.m4),
        "u4_hot": _u4(hot.m2, hot.m4),
    }


def equilibration_verdict(brackets: Sequence[dict], z_max: float = 3.0) -> dict[str, dict]:
    """Fail-closed verdict per L from its hot/aligned brackets.

    Incomplete equilibration has a SIGN (aligned relaxes from above, hot from below), so
    several brackets that are each below ``z_max`` can still be a clear signal together. The
    cells of one L use independent bonds and are combined as ``sum z / sqrt(k)`` (Stouffer).
    ``certified`` needs every ``|z| < z_max`` AND ``|z_combined| < z_max``; it means "no lag
    resolved at this disorder statistics", not a proof of equilibrium.
    """
    by_L: dict[int, list[float]] = {}
    for r in brackets:
        z = r["z"]
        by_L.setdefault(int(r["L"]), []).append(math.nan if z is None else float(z))
    out = {}
    for L, zs in sorted(by_L.items()):
        comb = sum(zs) / math.sqrt(len(zs))
        out[str(L)] = {
            "n_brackets": len(zs),
            "max_abs_z": max(abs(z) for z in zs) if all(map(math.isfinite, zs)) else math.nan,
            "z_combined": comb,
            "certified": all(abs(z) < z_max for z in zs) and abs(comb) < z_max,
        }
    return out


def equilibration_doubling(long: CellSamples, short: CellSamples) -> dict[str, float]:
    """Paired aligned-start comparison of a long vs a shorter burn-in (same bonds).

    From the aligned (planted-gauge) start ``[<m^2>](t)`` is an equilibrium
    auto-overlap and relaxes monotonically from above, so a burn-in that is long
    enough must agree with a fraction of itself. Measured limitation: at L>=16
    the difference between 4000 and 16000 sweeps (L=16) and between 10000 and
    40000 sweeps (L=24) was still systematic (U4 +0.02 per 4x), i.e. single-spin
    Metropolis (the kernel before the heat-bath switch) could not certify
    equilibrium there within this budget.
    """
    if (long.p, long.L, long.n_disorder) != (short.p, short.L, short.n_disorder):
        raise ValueError("doubling needs the same (p, L, n_disorder) for both runs")
    if long.start != "aligned" or short.start != "aligned":
        raise ValueError("doubling compares two aligned-start runs")
    if long.burn_in <= short.burn_in:
        raise ValueError("first argument must have the longer burn-in")
    d = short.m2 - long.m2
    return {
        "p": long.p,
        "L": long.L,
        "burn_in_long": long.burn_in,
        "burn_in_short": short.burn_in,
        "m2_long": float(np.mean(long.m2)),
        "m2_short": float(np.mean(short.m2)),
        "diff_short_minus_long": float(np.mean(d)),
        "z": _z(d),
        "u4_long": _u4(long.m2, long.m4),
        "u4_short": _u4(short.m2, short.m4),
    }


# ---------------------------------------------------------------------------
# FSS estimators
# ---------------------------------------------------------------------------
def crossing_point(
    ps: Sequence[float],
    y_small: Sequence[float],
    y_large: Sequence[float],
    *,
    deg: int = 2,
    window: int = 5,
) -> float:
    """p where two curves (small L, large L) cross, from a LOCAL polynomial fit of their gap.

    The gap ``y_large - y_small`` is fitted by a degree-``deg`` polynomial on the
    ``window`` grid points closest to the linearly interpolated first sampled
    sign change (a global low-order fit over a wide window is biased by the
    curvature of the scaling function -- measured on planted data); the returned
    root is the in-window root closest to that sign change. ``nan`` if the gap
    does not change sign on the grid (no crossing inside the window -> no claim).
    """
    x = np.asarray(ps, dtype=np.float64)
    g = np.asarray(y_large, dtype=np.float64) - np.asarray(y_small, dtype=np.float64)
    if x.ndim != 1 or x.size != g.size or x.size < deg + 1:
        raise ValueError("need matching 1-D arrays with at least deg+1 points")
    if np.any(np.diff(x) <= 0):
        raise ValueError("ps must be strictly increasing")
    if not np.all(np.isfinite(g)):
        return float("nan")
    # Sign changes between consecutive NONZERO gaps: a crossing that lands exactly on a
    # sampled point (g == 0, e.g. equal integer counts) sits between two nonzero gaps of
    # opposite sign; a strict adjacent-sign test would miss it. A zero whose nonzero
    # neighbours share a sign is a touch, not a crossing.
    nz = np.flatnonzero(g != 0.0)
    pairs = np.nonzero(np.sign(g[nz[:-1]]) * np.sign(g[nz[1:]]) < 0)[0]
    if pairs.size == 0:
        return float("nan")
    i, j = int(nz[pairs[0]]), int(nz[pairs[0] + 1])
    if j == i + 1:
        guess = x[i] - g[i] * (x[j] - x[i]) / (g[j] - g[i])
    else:  # exact zero(s) at x[i+1..j-1]: centre of the zero run
        guess = 0.5 * (x[i + 1] + x[j - 1])
    sel = np.sort(np.argsort(np.abs(x - guess))[: max(window, deg + 1)])
    xw, gw = x[sel], g[sel]
    xm = float(xw.mean())
    xs = float(xw.std())
    coef = np.polyfit((xw - xm) / xs, gw, deg)
    roots = np.roots(coef)
    roots = roots[np.abs(roots.imag) < 1e-9].real * xs + xm
    roots = roots[(roots >= xw[0]) & (roots <= xw[-1])]
    if roots.size == 0:
        return float("nan")
    return float(roots[np.argmin(np.abs(roots - guess))])


@dataclass(frozen=True)
class CollapseFit:
    pc: float
    """Fitted p_c; ``nan`` when (p_c, nu) are not identifiable from the data."""
    nu: float
    """Fitted nu; ``nan`` when (p_c, nu) are not identifiable from the data."""
    chi2_dof: float
    coef: tuple[float, ...]
    n_points: int
    success: bool
    """Optimizer convergence only. A usable estimate needs :attr:`determined`."""
    identifiable: bool = False
    """True only if (p_c, nu) are locally identified (:func:`_collapse_identifiable`)."""
    at_bound: bool = False
    """p_c or nu sits on (or within ``_BOUND_RTOL`` of) its box constraint (Issue #77)."""

    @property
    def undetermined_reason(self) -> str | None:
        """First gate that refuses the fit as an estimate; ``None`` = usable estimate."""
        if not self.success:
            return "optimizer_not_converged"
        if not self.identifiable:
            return "not_identifiable"
        if self.at_bound:
            return "at_parameter_bound"
        return None

    @property
    def determined(self) -> bool:
        return self.undetermined_reason is None


# Identifiability of (p_c, nu) in the collapse (Codex review PR #76): smallest singular value
# of the (p_c, nu)-columns of the ANALYTIC residual Jacobian, profiled over the polynomial
# coefficients (projected onto the orthogonal complement of their columns) and scaled by the
# parameter scale (ptp(ps) for p_c, 1 for nu). Reference size is ||y/sigma||, the OPERANDS of
# the residuals: rounding of the fitted coefficients scales with |y|. Measured on 0ec5dac:
# constant data (no information; c = 1e-6..1e6) give s_min/||y/sigma|| <= 1.2e-16, all-zero
# data give exactly 0 (= 0 * ref, rejected by the strict ">"); a planted threshold gives
# 3.2e-3 (4.2e-9 after shifting y by +1e6), the committed planar ML/MWPM data 2.2e-2/2.4e-2.
# 1e-12 leaves about four decades on both sides.
_COLLAPSE_IDENT_RTOL = 1e-12

# A fit within this fraction of the box width from a box constraint is a boundary solution:
# the constraint, not the data, fixes the parameter, and the percentile bootstrap is not
# consistent there (Andrews, Econometrica 68, 399 (2000)). The trust-region optimizer keeps
# its iterates strictly inside the box, so an exact comparison would miss it.
_BOUND_RTOL = 1e-3


def _collapse_identifiable(
    ps: np.ndarray,
    Ls: np.ndarray,
    y: np.ndarray,
    sigma: np.ndarray,
    pc: float,
    nu: float,
    coef: np.ndarray,
    norm: float,
) -> bool:
    """True only if (p_c, nu) are locally identified at the fitted point.

    Fail-closed: all-zero data (s_min = 0 = ref), rank loss, and NaN/inf anywhere give
    False, because the accepting branch hangs on a strict ``>`` that must be TRUE.
    Non-finite intermediates are handled by the explicit check below, so a caller's strict
    ``np.errstate`` must not turn them into an exception.

    The projection needs the SPAN of the polynomial columns. For a rank-deficient block QR
    returns extra ``q`` columns outside that span (audit R3-02). Since ``span(q)`` still
    contains the block, this could only over-project, i.e. err towards "not identifiable",
    but the singular value would then depend on arbitrary directions. Such a design does not
    determine the polynomial itself (fewer distinct ``z`` than coefficients) and is refused.
    """
    with np.errstate(all="ignore"):
        lp = Ls ** (1.0 / nu)
        z = (ps - pc) * lp * norm
        dp = np.polynomial.polynomial.polyval(z, np.polynomial.polynomial.polyder(coef))
        j_theta = np.column_stack(
            [-dp * lp * norm / sigma * float(np.ptp(ps)), -dp * z * np.log(Ls) / (nu * nu) / sigma]
        )
        j_coef = np.column_stack([z**k / sigma for k in range(coef.size)])
    if not (np.all(np.isfinite(j_theta)) and np.all(np.isfinite(j_coef))):
        return False
    col = np.linalg.norm(j_coef, axis=0)
    if not np.all(col > 0.0):
        return False
    s_coef = np.linalg.svd(j_coef / col, compute_uv=False)
    if s_coef.size < coef.size:
        return False
    if not s_coef[-1] > np.finfo(np.float64).eps * max(j_coef.shape) * s_coef[0]:
        return False
    q, _ = np.linalg.qr(j_coef)
    s = np.linalg.svd(j_theta - q @ (q.T @ j_theta), compute_uv=False)
    ref = float(np.linalg.norm(y / sigma))
    return bool(s.size == 2 and s[-1] > _COLLAPSE_IDENT_RTOL * ref)


def fit_collapse(
    ps: np.ndarray,
    Ls: np.ndarray,
    y: np.ndarray,
    sigma: np.ndarray,
    *,
    pc0: float,
    nu0: float,
    deg: int = 3,
) -> CollapseFit:
    """Weighted least-squares scaling collapse ``y = sum_k a_k (c (p-pc) L^{1/nu})^k``.

    Leading-order FSS (no correction-to-scaling term): with small L the fitted
    (pc, nu) are effective values; the crossing drift quantifies what is left.
    ``c`` is a fixed normalisation that keeps the polynomial well conditioned.
    """
    ps, Ls, y, sigma = (np.asarray(a, dtype=np.float64) for a in (ps, Ls, y, sigma))
    if not (ps.shape == Ls.shape == y.shape == sigma.shape) or ps.ndim != 1:
        raise ValueError("ps, Ls, y, sigma must be 1-D arrays of equal length")
    if not np.all(np.isfinite(np.concatenate([ps, Ls, y, sigma]))) or np.any(sigma <= 0):
        raise ValueError("need finite data and sigma > 0")
    n_par = deg + 3
    if ps.size <= n_par:
        raise ValueError(f"need more than {n_par} points for a degree-{deg} collapse")
    if np.unique(Ls).size < 2:
        raise ValueError("a collapse needs at least two lattice sizes")
    norm = 1.0 / (float(np.ptp(ps)) * float(np.median(Ls)) ** (1.0 / nu0))

    def xvar(pc: float, nu: float) -> np.ndarray:
        return (ps - pc) * Ls ** (1.0 / nu) * norm

    lo = [float(ps.min()), 0.3] + [-np.inf] * (deg + 1)
    hi = [float(ps.max()), 5.0] + [np.inf] * (deg + 1)
    pc_start = min(max(pc0, lo[0]), hi[0])
    a0 = np.polyfit(xvar(pc_start, nu0), y, deg, w=1.0 / sigma)[::-1]

    def resid(theta: np.ndarray) -> np.ndarray:
        return (np.polynomial.polynomial.polyval(xvar(theta[0], theta[1]), theta[2:]) - y) / sigma

    res = optimize.least_squares(
        resid, np.concatenate([[pc_start, nu0], a0]), bounds=(lo, hi), x_scale="jac"
    )
    dof = ps.size - n_par
    # A converged optimizer is not an estimate: with no p-dependence in the data (e.g. zero
    # failures in every cell) every (pc, nu) has the same residual and the optimizer returns
    # its start. Such a fit reports nan, never the initialization.
    identifiable = _collapse_identifiable(
        ps, Ls, y, sigma, float(res.x[0]), float(res.x[1]), res.x[2:], norm
    )
    at_bound = any(
        min(res.x[i] - lo[i], hi[i] - res.x[i]) <= _BOUND_RTOL * (hi[i] - lo[i]) for i in (0, 1)
    )
    return CollapseFit(
        pc=float(res.x[0]) if identifiable else float("nan"),
        nu=float(res.x[1]) if identifiable else float("nan"),
        chi2_dof=float(np.sum(res.fun**2) / dof),
        coef=tuple(float(a) for a in res.x[2:]),
        n_points=int(ps.size),
        success=bool(res.success),
        identifiable=identifiable,
        at_bound=bool(at_bound),
    )


def _grid(cells: Sequence[CellSamples]) -> tuple[list[int], list[float]]:
    Ls = sorted({c.L for c in cells})
    ps = sorted({c.p for c in cells})
    if len({(c.L, c.p) for c in cells}) != len(cells) or len(cells) != len(Ls) * len(ps):
        raise ValueError("cells must form a complete (L x p) grid without duplicates")
    return Ls, ps


def _stats_grid(
    cells: Sequence[CellSamples], rng: np.random.Generator | None
) -> dict[tuple[int, float], CellStats]:
    out = {}
    for c in cells:
        idx = None if rng is None else rng.integers(c.n_disorder, size=c.n_disorder)
        out[(c.L, c.p)] = cell_stats(c, idx)
    return out


_OBS: dict[str, Callable[[CellStats], float]] = {
    "u4": lambda s: s.u4,
    "xi_over_l": lambda s: s.xi_over_l,
}


def _crossings(
    stats: dict[tuple[int, float], CellStats], Ls: list[int], ps: list[float], obs: str
) -> dict[str, float]:
    get = _OBS[obs]
    out = {}
    for i, La in enumerate(Ls):
        for Lb in Ls[i + 1 :]:
            ya = [get(stats[(La, p)]) for p in ps]
            yb = [get(stats[(Lb, p)]) for p in ps]
            out[f"{La}-{Lb}"] = crossing_point(ps, ya, yb)
    return out


def _percentiles(b: np.ndarray) -> tuple[float, float, float]:
    ok = b[np.isfinite(b)]
    if ok.size < 2:
        return float("nan"), float("nan"), float("nan")
    return (
        float(np.percentile(ok, 2.5)),
        float(np.percentile(ok, 97.5)),
        float(np.std(ok, ddof=1)),
    )


def worst_case_ci(b: np.ndarray) -> tuple[float, float]:
    """Percentile interval over ALL replicates, failed ones placed at the unfavourable end.

    The ordinary percentile interval is conditional on the replicate having produced a value
    (a crossing inside the window, a determined refit). A failed replicate carries only the
    information "not inside the window", on an unknown side. The lower end is therefore the
    2.5 % quantile with every failure counted as ``-inf``, the upper end the 97.5 % quantile
    with every failure counted as ``+inf`` (worst-case bounds, no missing-at-random
    assumption). An end that falls on a failure is unbounded inside the window -> ``nan``.
    Without failures this is exactly the ordinary percentile interval.
    """
    b = np.asarray(b, dtype=np.float64)
    fail = ~np.isfinite(b)
    if not fail.any():
        lo, hi, _ = _percentiles(b)
        return lo, hi
    return _worst_case_ends(b, 0.05)


def _worst_case_ends(b: np.ndarray, alpha: float) -> tuple[float, float]:
    fail = ~np.isfinite(b)
    lo = float(np.quantile(np.where(fail, -np.inf, b), alpha / 2.0, method="lower"))
    hi = float(np.quantile(np.where(fail, np.inf, b), 1.0 - alpha / 2.0, method="higher"))
    return (lo if math.isfinite(lo) else math.nan, hi if math.isfinite(hi) else math.nan)


def interval_exists(b: np.ndarray, alpha: float = 0.05) -> bool:
    """Is the unconditional ``1 - alpha`` interval (:func:`worst_case_ci`) finite at both ends?"""
    b = np.asarray(b, dtype=np.float64)
    return b.size >= 2 and all(math.isfinite(x) for x in _worst_case_ends(b, alpha))


def point_in_interval(point: float, lo: float, hi: float) -> bool:
    """``lo <= point <= hi``; ``False`` for any NaN.

    A percentile interval that excludes its own point estimate says that the refits do not
    reproduce the point fit (another optimum, a constraint, a strong bias). That is no
    calibration theorem, but such a pair must not be published as a located threshold.
    """
    return bool(lo <= point <= hi)


def summarize_crossing(point: float, boots: Sequence[float]) -> dict[str, float]:
    """Crossing + conditional percentile CI + worst-case CI + share of failed replicates."""
    b = np.asarray(boots, dtype=np.float64)
    lo, hi, se = _percentiles(b)
    wlo, whi = worst_case_ci(b) if b.size else (math.nan, math.nan)
    return {
        "p_cross": point,
        "ci_lo": lo,
        "ci_hi": hi,
        "boot_se": se,
        "boot_fail_frac": float(np.mean(~np.isfinite(b))) if b.size else float("nan"),
        "ci_worst_lo": wlo,
        "ci_worst_hi": whi,
    }


def summarize_collapse(
    P: np.ndarray,
    LL: np.ndarray,
    Y: np.ndarray,
    sigma: np.ndarray,
    Yb: np.ndarray,
    *,
    pc0: float,
    nu0: float,
    deg: int,
    supported: Callable[[np.ndarray], bool] | None = None,
) -> dict:
    """Point collapse fit + refits of the replicates ``Yb`` with full refusal accounting.

    ``supported(y)`` is an optional data-support gate applied to the point data and to every
    replicate. An undetermined point fit has no warm start and no CI: every replicate counts
    as failed (no zero-width CI from identical, information-free replicates).
    A determined point fit whose refits are refused so often (more than about 2.5 %) that no
    finite unconditional 95 % interval exists is undetermined as well ("refits_refused"): on
    data without any threshold the point fit alone still lands inside the box now and then.
    So is a point estimate outside its own percentile interval ("point_outside_interval").
    ``*_ci_lo/hi`` are percentiles over the ACCEPTED replicates (conditional);
    ``*_ci_worst_lo/hi`` count refusals at the unfavourable end (:func:`worst_case_ci`).
    """
    fit = fit_collapse(P, LL, Y, sigma, pc0=pc0, nu0=nu0, deg=deg)
    reason = fit.undetermined_reason
    if reason is None and supported is not None and not supported(Y):
        reason = "insufficient_support"
    determined = reason is None
    n_boot = len(Yb)
    pcs, nus = np.full(n_boot, np.nan), np.full(n_boot, np.nan)
    refused: dict[str, int] = {}
    for i, yb in enumerate(Yb):
        if not determined:
            why = "point_fit_undetermined"
        elif not np.all(np.isfinite(yb)):
            why = "non_finite_observable"
        elif supported is not None and not supported(yb):
            why = "insufficient_support"
        else:
            f = fit_collapse(P, LL, yb, sigma, pc0=fit.pc, nu0=fit.nu, deg=deg)
            why = f.undetermined_reason
            if why is None:
                pcs[i], nus[i] = f.pc, f.nu
        if why is not None:
            refused[why] = refused.get(why, 0) + 1
    n_ok = int(np.isfinite(pcs).sum())
    if determined and not (interval_exists(pcs) and interval_exists(nus)):
        determined, reason = False, "refits_refused"
    if determined and not (
        point_in_interval(fit.pc, *_percentiles(pcs)[:2])
        and point_in_interval(fit.nu, *_percentiles(nus)[:2])
    ):
        determined, reason = False, "point_outside_interval"
    if not determined:
        pcs, nus = np.full(n_boot, np.nan), np.full(n_boot, np.nan)
    pc_lo, pc_hi, pc_se = _percentiles(pcs)
    nu_lo, nu_hi, nu_se = _percentiles(nus)
    pc_wlo, pc_whi = worst_case_ci(pcs)
    nu_wlo, nu_whi = worst_case_ci(nus)
    return {
        "status": "estimated" if determined else "undetermined",
        "undetermined_reason": reason,
        "identifiable": fit.identifiable,
        "at_parameter_bound": fit.at_bound,
        "pc": fit.pc if determined else float("nan"),
        "pc_ci_lo": pc_lo,
        "pc_ci_hi": pc_hi,
        "pc_boot_se": pc_se,
        "pc_ci_worst_lo": pc_wlo,
        "pc_ci_worst_hi": pc_whi,
        "nu": fit.nu if determined else float("nan"),
        "nu_ci_lo": nu_lo,
        "nu_ci_hi": nu_hi,
        "nu_boot_se": nu_se,
        "nu_ci_worst_lo": nu_wlo,
        "nu_ci_worst_hi": nu_whi,
        "chi2_dof": fit.chi2_dof,
        "n_points": fit.n_points,
        "poly_deg": deg,
        "n_boot_ok": n_ok,
        "n_boot": n_boot,
        "boot_refused": refused,
    }


def _require_n_boot(n_boot: int) -> int:
    """Integer >= 10; a bool, a float or a tiny value would yield a silent degenerate CI."""
    if isinstance(n_boot, (bool, np.bool_)) or not isinstance(n_boot, (int, np.integer)):
        raise ValueError(f"n_boot must be an integer >= 10, got {n_boot!r}")
    if n_boot < 10:
        raise ValueError(f"n_boot must be >= 10, got {n_boot}")
    return int(n_boot)


def bootstrap_crossings(
    cells: Sequence[CellSamples], *, obs: str, n_boot: int, seed: int
) -> dict[str, dict[str, float]]:
    """Pairwise crossings with percentile CIs (resampling realisations per cell)."""
    if obs not in _OBS:
        raise ValueError(f"unknown observable {obs!r}; choose from {sorted(_OBS)}")
    n_boot = _require_n_boot(n_boot)
    Ls, ps = _grid(cells)
    central = _crossings(_stats_grid(cells, None), Ls, ps, obs)
    rng = np.random.default_rng(seed)
    boots: dict[str, list[float]] = {k: [] for k in central}
    for _ in range(n_boot):
        for k, v in _crossings(_stats_grid(cells, rng), Ls, ps, obs).items():
            boots[k].append(v)
    return {k: summarize_crossing(v, boots[k]) for k, v in central.items()}


def _collapse_arrays(
    stats: dict[tuple[int, float], CellStats], Ls: list[int], ps: list[float], obs: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    get = _OBS[obs]
    pairs = [(L, p) for L in Ls for p in ps]
    return (
        np.array([p for _, p in pairs]),
        np.array([L for L, _ in pairs], dtype=np.float64),
        np.array([get(stats[k]) for k in pairs]),
    )


def bootstrap_collapse(
    cells: Sequence[CellSamples],
    *,
    obs: str,
    n_boot: int,
    seed: int,
    deg: int = 3,
    pc0: float = 0.11,
    nu0: float = 1.5,
) -> dict[str, float]:
    """Scaling-collapse (pc, nu) with bootstrap CIs; sigma per cell from the bootstrap."""
    if obs not in _OBS:
        raise ValueError(f"unknown observable {obs!r}; choose from {sorted(_OBS)}")
    n_boot = _require_n_boot(n_boot)
    Ls, ps = _grid(cells)
    rng = np.random.default_rng(seed)
    P, LL, Y = _collapse_arrays(_stats_grid(cells, None), Ls, ps, obs)
    Yb = np.array(
        [_collapse_arrays(_stats_grid(cells, rng), Ls, ps, obs)[2] for _ in range(n_boot)]
    )
    sigma = np.nanstd(Yb, axis=0, ddof=1)
    res = summarize_collapse(P, LL, Y, sigma, Yb, pc0=pc0, nu0=nu0, deg=deg)
    return {**res, "Ls": Ls}


# ---------------------------------------------------------------------------
# Research run (evidence pack)
# ---------------------------------------------------------------------------
def _environment() -> dict[str, str]:
    import scipy

    from . import __version__
    from .manifest import _git_sha

    return {
        "adaptiverg_qec": __version__,
        "git_sha": _git_sha(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
    }


def _simulate_job(job: tuple) -> CellSamples:
    p, L, kw = job
    return simulate_cell(p, L, **kw)


def run_fss(
    *,
    Ls: Sequence[int],
    ps: Sequence[float],
    n_disorder: int,
    n_records: int,
    burn_in: dict[int, int],
    base_seed: int,
    n_skip: int = 1,
    n_boot: int = 400,
    workers: int = 1,
    bracket_ps: Sequence[float] = (),
    bracket_Ls: Sequence[int] | None = None,
    verbose: bool = True,
) -> dict:
    """Full grid + exact oracles + bracket + crossings + collapse -> evidence-pack dict.

    ``burn_in`` maps L -> sweeps (critical slowing down: it must grow with L).
    ``bracket_ps`` adds, for the ``bracket_Ls`` cells (default: only the largest L) at those
    p values, a hot-start twin (:func:`equilibration_bracket`) and an aligned twin with a
    quarter of the burn-in (:func:`equilibration_doubling`). Both reuse the production bonds.
    """
    missing = [L for L in Ls if L not in burn_in]
    if missing:
        raise ValueError(f"burn_in has no entry for L={missing}")
    br_Ls = [max(Ls)] if bracket_Ls is None else sorted(set(bracket_Ls))
    if any(L not in Ls for L in br_Ls):
        raise ValueError(f"bracket_Ls={br_Ls} must be a subset of Ls={list(Ls)}")
    jobs = []
    for L in Ls:
        for p in ps:
            kw = dict(
                n_disorder=n_disorder,
                n_records=n_records,
                burn_in=burn_in[L],
                base_seed=base_seed,
                n_skip=n_skip,
                start="aligned",
            )
            jobs.append((p, L, kw))
    for p in bracket_ps:
        if p not in ps:
            raise ValueError(f"bracket p={p} is not on the grid")
        for L in br_Ls:
            if burn_in[L] < 4:
                raise ValueError("burn_in of a bracketed L must be >= 4 for the quarter twin")
            kw = dict(jobs[0][2], burn_in=burn_in[L], start="hot")
            jobs.append((p, L, kw))
            jobs.append((p, L, dict(kw, burn_in=burn_in[L] // 4, start="aligned")))
    # Largest cells first so the pool is not left waiting on one long job.
    order = sorted(range(len(jobs)), key=lambda i: -jobs[i][1])
    results: list[CellSamples | None] = [None] * len(jobs)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i, c in zip(order, ex.map(_simulate_job, [jobs[i] for i in order]), strict=True):
                results[i] = c
                if verbose:
                    _report_cell(c)
    else:
        for i in order:
            results[i] = _simulate_job(jobs[i])
            if verbose:
                _report_cell(results[i])
    done = [c for c in results if c is not None]
    cells = [c for c in done if c.start == "aligned" and c.burn_in == burn_in[c.L]]
    hots = {(c.p, c.L): c for c in done if c.start == "hot"}
    shorts = {(c.p, c.L): c for c in done if c.start == "aligned" and c.burn_in != burn_in[c.L]}

    checks = [nishimori_checks(c) for c in cells]
    stats = _stats_grid(cells, None)
    Ls_sorted, ps_sorted = _grid(cells)
    rows = []
    for c, chk in zip(cells, checks, strict=True):
        s = stats[(c.L, c.p)]
        rows.append(
            {
                "L": c.L,
                "p": c.p,
                "beta": c.beta,
                "burn_in": c.burn_in,
                "u4": s.u4,
                "xi_over_l": s.xi_over_l,
                "m2": s.m2,
                "q2": s.q2,
                "energy": chk.energy,
                "energy_exact": chk.energy_exact,
                "energy_z": chk.energy_z,
                "identity_m2_minus_q2": chk.m2_minus_q2,
                "identity_z": chk.identity_z,
                **cell_standard_errors(c),
                "tau_int_records": c.tau_int_records,
                "ess_records": c.n_records / (2.0 * c.tau_int_records),
                "wall_seconds": c.wall_seconds,
            }
        )
    aligned_by_key = {(c.p, c.L): c for c in cells}
    brackets = [equilibration_bracket(aligned_by_key[k], h) for k, h in sorted(hots.items())]
    doublings = []
    for k, c in sorted(shorts.items()):
        row = equilibration_doubling(aligned_by_key[k], c)
        # The thermal stream is keyed by (seed, L, chunk, start, p), NOT by burn-in: the
        # short run is the SAME chain as the production run, read at an earlier time. That
        # is a valid within-chain comparison only while the two measurement windows are
        # disjoint; overlapping windows share samples and bias z toward 0.
        row["design"] = "same chain as the production cell, earlier measurement window"
        row["windows_overlap"] = bool(c.burn_in + n_records * n_skip > aligned_by_key[k].burn_in)
        doublings.append(row)
    crossings = {
        obs: bootstrap_crossings(cells, obs=obs, n_boot=n_boot, seed=base_seed + i + 1)
        for i, obs in enumerate(_OBS)
    }
    collapse = {}
    for i, obs in enumerate(_OBS):
        collapse[obs] = {
            "all_L": bootstrap_collapse(cells, obs=obs, n_boot=n_boot, seed=base_seed + 100 + i)
        }
        if len(Ls_sorted) >= 3:
            big = [c for c in cells if Ls_sorted[0] < c.L]
            collapse[obs]["drop_smallest_L"] = bootstrap_collapse(
                big, obs=obs, n_boot=n_boot, seed=base_seed + 200 + i
            )
    z_all = [max(abs(c.energy_z), abs(c.identity_z)) for c in checks]
    tau_ratio = [c.tau_int_records / c.n_records for c in cells if math.isfinite(c.tau_int_records)]
    return {
        "tool": "adaptiverg_qec.rbim_fss (Issue #43 research gate)",
        "claim_tier": "FSS-supported simulation, small L (no correction-to-scaling control)",
        "model": "2D +/-J RBIM, periodic, Nishimori line beta = 0.5 ln((1-p)/p)",
        "sampler": (
            "vectorised checkerboard heat-bath (float64 flip table, 53-bit uniforms), "
            "aligned (planted-gauge) start, "
            "2 independent thermal replicas per disorder realisation"
        ),
        "rng_policy": (
            "bonds: rbim_scan.derive_stream_seeds(policy='independent') per replicate; "
            "thermal: SeedSequence([base_seed, L, chunk, 'FSST', start, p_words]) per cell; "
            "the quarter-burn-in twin deliberately reuses the production stream (same chain)"
        ),
        "parameters": {
            "Ls": list(Ls_sorted),
            "ps": list(ps_sorted),
            "n_disorder": n_disorder,
            "n_records": n_records,
            "burn_in": {str(k): v for k, v in sorted(burn_in.items())},
            "n_skip": n_skip,
            "base_seed": base_seed,
            "n_boot": n_boot,
            "bracket_ps": list(bracket_ps),
            "bracket_Ls": list(br_Ls) if len(bracket_ps) else [],
        },
        "environment": _environment(),
        "literature": {
            "pc": LITERATURE_PC,
            "pc_err": LITERATURE_PC_ERR,
            "nu": LITERATURE_NU,
            "nu_err": LITERATURE_NU_ERR,
            "refs": [
                "Hasenbusch, Parisen Toldin, Pelissetto, Vicari, PRE 77, 051115 (2008)",
                "Honecker, Picco, Pujol, PRL 87, 047201 (2001)",
                "Nishimori, Prog. Theor. Phys. 66, 1169 (1981) (exact NL identities)",
            ],
        },
        "nishimori_oracles": {
            "role": (
                "sampler/convention oracle, NOT an equilibration certificate: from the "
                "aligned start the energy is stationary from t=0 and m^2 = q^2 = 1 at t=0, so "
                "both identities hold long before m^2 has relaxed (measured: burn-in 0, 20 "
                "records at L=12, p=0.10 passes with m^2 = 0.80 vs ~0.73 in equilibrium). "
                "Equilibration rests on the hot/aligned bracket and the doubling comparison."
            ),
            "all_pass_4sigma": all(c.passes() for c in checks),
            "max_abs_z": max(z_all),
            "n_cells": len(checks),
            "max_tau_int_over_n_records": max(tau_ratio) if tau_ratio else float("nan"),
            "tau_int_scope": (
                "tau_int_records / ess_records: autocorrelation of m^2 AVERAGED over the first "
                "chunk of realisations; single slow realisations can be far slower"
            ),
        },
        "equilibration_brackets": brackets,
        "equilibration_verdict": equilibration_verdict(brackets),
        "equilibration_doubling": doublings,
        "cells": rows,
        "crossings": crossings,
        "collapse": collapse,
    }


def _report_cell(c: CellSamples) -> None:
    s = cell_stats(c)
    k = nishimori_checks(c)
    print(
        f"L={c.L:3d} p={c.p:.4f} {c.start:7s} U4={s.u4:.4f} xi/L={s.xi_over_l:.4f} "
        f"m2={s.m2:.4f} zE={k.energy_z:+.2f} zI={k.identity_z:+.2f} "
        f"tau={c.tau_int_records:.1f} ({c.wall_seconds:.0f}s)",
        flush=True,
    )


def _parse_burn_in(items: Sequence[str]) -> dict[int, int]:
    out = {}
    for it in items:
        L, _, b = it.partition(":")
        if not b:
            raise argparse.ArgumentTypeError(f"burn-in entry must be L:sweeps, got {it!r}")
        out[int(L)] = int(b)
    return out


def _json_safe(obj):
    """Replace non-finite floats by ``None`` so the evidence is strict (RFC 8259) JSON."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(obj) else None
    return obj


def _main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--Ls", type=int, nargs="+", default=[6, 8, 10, 12])
    ap.add_argument(
        "--ps",
        type=float,
        nargs="+",
        default=[0.095, 0.100, 0.105, 0.110, 0.115, 0.120, 0.125],
    )
    ap.add_argument("--n-disorder", type=int, default=1000)
    ap.add_argument("--n-records", type=int, default=1000)
    ap.add_argument("--n-skip", type=int, default=2)
    ap.add_argument(
        "--burn-in",
        nargs="+",
        default=["6:2000", "8:4000", "10:8000", "12:16000"],
        help="L:sweeps pairs",
    )
    ap.add_argument("--bracket-ps", type=float, nargs="*", default=[0.095, 0.110])
    ap.add_argument(
        "--bracket-Ls", type=int, nargs="*", default=None, help="default: only the largest L"
    )
    ap.add_argument("--n-boot", type=int, default=400)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--seed", type=int, default=20260925)
    ap.add_argument("--json", type=Path, default=Path("results/rbim-nishimori-fss-mc.json"))
    raw = list(argv) if argv is not None else sys.argv[1:]
    a = ap.parse_args(raw)
    t0 = time.perf_counter()
    report = run_fss(
        Ls=a.Ls,
        ps=a.ps,
        n_disorder=a.n_disorder,
        n_records=a.n_records,
        burn_in=_parse_burn_in(a.burn_in),
        base_seed=a.seed,
        n_skip=a.n_skip,
        n_boot=a.n_boot,
        workers=a.workers,
        bracket_ps=a.bracket_ps,
        bracket_Ls=a.bracket_Ls,
    )
    report["wall_seconds_total"] = time.perf_counter() - t0
    report["command"] = "python -m adaptiverg_qec.rbim_fss " + " ".join(raw)
    a.json.parent.mkdir(parents=True, exist_ok=True)
    # Strict JSON: a crossing that does not exist is null, never the non-standard NaN token.
    report = _json_safe(report)
    a.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    keys = ("nishimori_oracles", "equilibration_brackets", "equilibration_verdict", "collapse")
    summary = {k: report[k] for k in keys}
    print(json.dumps(summary, indent=2, allow_nan=False))
    print(f"wrote {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
