"""Exact maximum-likelihood decoding of the planar surface code by transfer matrix (Issue #43).

Second, independent route to the Nishimori point -- the one the QEC side of the
repo actually cares about. For code-capacity bit-flip noise the probability of
an error coset is the partition function of the 2D +/-J RBIM on the Nishimori
line (Dennis, Kitaev, Landahl, Preskill, J. Math. Phys. 43, 4452 (2002)):

    P(E . <stabilisers>) = (1 - p)^n e^{-beta n} Z_beta(J),   J_e = (-1)^{E_e},
    p / (1 - p) = e^{-2 beta}.

The maximum-likelihood (ML) decoder compares the two cosets ``E`` and
``E . Xbar``; ``Z(J with the Xbar column negated) / Z(J)`` is the exponentiated
domain-wall free energy. Its failure probability ``P_fail(d, p)`` is therefore
a dimensionless disorder average whose curves for different distances cross at
the Nishimori point ``p_c`` -- with the crucial difference to Monte Carlo that
every thermal average here is EXACT. There is no equilibration problem (the
limitation that stopped :mod:`rbim_fss` at L=12), only disorder sampling.

Code (unrotated planar code, distance ``d``, ``n = d^2 + (d-1)^2`` qubits):

* spins (X-star generators) on a grid of ``R = d`` rows x ``C = d - 1`` columns,
* horizontal qubits ``h[r, c]``, ``c = 0..C``: ``c = 0`` joins spin (r, 0) to the
  LEFT rough boundary, ``c = C`` joins (r, C-1) to the RIGHT one, the others
  join (r, c-1)-(r, c); vertical qubits ``v[r, c]`` join (r, c)-(r+1, c),
* Z checks (plaquettes) ``P[r, c]``, ``r = 0..R-2``, ``c = 0..C``: ``h[r, c]``,
  ``h[r+1, c]``, ``v[r, c-1]`` (c >= 1), ``v[r, c]`` (c <= C-1),
* ``Xbar`` = column ``h[:, 0]`` (weight d, commutes with every plaquette),
* ``Zbar`` = row ``h[0, :]`` (weight d, commutes with every star, meets Xbar once).

Transfer matrix: spins are summed site by site in row-major order with a
frontier of ``C`` spins (state vector of size ``2^C``), vectorised over a batch
of disorder samples and both cosets; the vector is renormalised after every
row (log scale accumulated). Cost ``O(d^2 2^(d-1))`` per partition function,
so this exact decoder is practical for ``d <= 13`` -- the regime where
Bravyi, Suchara & Vargo (PRA 90, 032326 (2014)) switch to an approximate MPS
contraction for larger codes. For pure bit-flip noise :mod:`planar_fermion` gives the
same number exactly in polynomial time (``engine="fermion"``); this contraction remains the
independent reference for it.

Paired baseline: PyMatching MWPM on the SAME parity-check matrix and the SAME
error samples (optional ``[surface]`` extra), so ML <= MWPM becomes a paired,
non-vacuous check. Expected thresholds: ML -> Nishimori ``p_c = 0.1094(2)``
(Honecker/Picco/Pujol 2001) / ``0.10919(7)`` (Hasenbusch et al. 2008); MWPM ->
zero-temperature RBIM ``~0.103``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .rbim_fss import (
    LITERATURE_NU,
    LITERATURE_PC,
    _environment,
    _json_safe,
    _require_n_boot,
    crossing_point,
    summarize_collapse,
    summarize_crossing,
)
from .rbim_scan import _float64_words

__all__ = [
    "PlanarCode",
    "planar_code",
    "log_partition",
    "ml_decode_fails",
    "mwpm_decode_fails",
    "exact_coset_log_probs",
    "simulate_decoders",
    "run_threshold",
]

_TAG = 0x504D4C44  # "PMLD"


@dataclass(frozen=True)
class PlanarCode:
    """Index bookkeeping of the distance-d unrotated planar code (X sector)."""

    d: int
    R: int
    C: int
    n: int
    h_index: np.ndarray
    """(R, C+1) qubit index of horizontal edges."""
    v_index: np.ndarray
    """(R-1, C) qubit index of vertical edges."""
    checks: np.ndarray
    """(n_checks, n) uint8 plaquette parity-check matrix (Z checks, detect X)."""
    stars: np.ndarray
    """(R*C, n) uint8 X-stabiliser generators (star of each spin)."""
    xbar: np.ndarray
    """(n,) uint8 logical X (column h[:, 0])."""
    zbar: np.ndarray
    """(n,) uint8 logical Z (row h[0, :]), used to score MWPM corrections."""


def planar_code(d: int) -> PlanarCode:
    """Build the distance-``d`` planar code (odd or even ``d >= 2``)."""
    if not isinstance(d, (int, np.integer)) or d < 2:
        raise ValueError(f"d must be an integer >= 2, got {d!r}")
    R, C = int(d), int(d) - 1
    nh = R * (C + 1)
    h_index = np.arange(nh).reshape(R, C + 1)
    v_index = nh + np.arange((R - 1) * C).reshape(R - 1, C)
    n = nh + (R - 1) * C
    checks = np.zeros(((R - 1) * (C + 1), n), dtype=np.uint8)
    for r in range(R - 1):
        for c in range(C + 1):
            row = checks[r * (C + 1) + c]
            row[h_index[r, c]] = row[h_index[r + 1, c]] = 1
            if c >= 1:
                row[v_index[r, c - 1]] = 1
            if c <= C - 1:
                row[v_index[r, c]] = 1
    stars = np.zeros((R * C, n), dtype=np.uint8)
    for r in range(R):
        for c in range(C):
            row = stars[r * C + c]
            row[h_index[r, c]] = row[h_index[r, c + 1]] = 1
            if r >= 1:
                row[v_index[r - 1, c]] = 1
            if r <= R - 2:
                row[v_index[r, c]] = 1
    xbar = np.zeros(n, dtype=np.uint8)
    xbar[h_index[:, 0]] = 1
    zbar = np.zeros(n, dtype=np.uint8)
    zbar[h_index[0, :]] = 1
    return PlanarCode(
        d=int(d),
        R=R,
        C=C,
        n=n,
        h_index=h_index,
        v_index=v_index,
        checks=checks,
        stars=stars,
        xbar=xbar,
        zbar=zbar,
    )


def log_partition(code: PlanarCode, errors: np.ndarray, beta: float) -> np.ndarray:
    """Exact ``log Z_beta(J)`` with ``J = (-1)^errors`` for a batch of error patterns.

    ``Z = sum_sigma exp(beta sum_e J_e sigma_u sigma_v)``, boundary edges couple to
    a fixed ``+1`` boundary spin. ``errors`` has shape (B, n) with entries in {0, 1}.
    """
    E = np.asarray(errors)
    if E.ndim != 2 or E.shape[1] != code.n:
        raise ValueError(f"errors must have shape (B, {code.n}), got {E.shape}")
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError(f"beta must be finite and > 0, got {beta}")
    R, C = code.R, code.C
    B = E.shape[0]
    J = 1 - 2 * E.astype(np.int8)
    Jh = J[:, code.h_index]  # (B, R, C+1)
    Jv = J[:, code.v_index]  # (B, R-1, C)
    ep, em = math.exp(beta), math.exp(-beta)
    idx = np.arange(1 << C)
    sig = 1 - 2 * ((idx[None, :] >> np.arange(C)[:, None]) & 1)  # (C, 2^C) in {+1,-1}
    pair = [None] + [sig[c - 1] * sig[c] for c in range(1, C)]
    psi = np.ones((B, 1 << C))
    log_scale = np.zeros(B)
    for r in range(R):
        for c in range(C):
            if r > 0:
                # replace frontier bit c (spin (r-1, c)) by spin (r, c) over bond v[r-1, c]
                a = np.where(Jv[:, r - 1, c] > 0, ep, em)[:, None, None]
                b = np.where(Jv[:, r - 1, c] > 0, em, ep)[:, None, None]
                x = psi.reshape(B, 1 << (C - 1 - c), 2, 1 << c)
                x0, x1 = x[:, :, 0, :], x[:, :, 1, :]
                psi = np.stack([a * x0 + b * x1, b * x0 + a * x1], axis=2).reshape(B, -1)
            jh = Jh[:, r, c][:, None]
            prod = sig[0][None, :] if c == 0 else pair[c][None, :]
            psi = psi * np.where(jh * prod > 0, ep, em)
        psi = psi * np.where(Jh[:, r, C][:, None] * sig[C - 1][None, :] > 0, ep, em)
        m = psi.max(axis=1)
        psi /= m[:, None]
        log_scale += np.log(m)
    return np.log(psi.sum(axis=1)) + log_scale


def ml_decode_fails(
    code: PlanarCode, errors: np.ndarray, p: float, *, rtol: float = 1e-10
) -> np.ndarray:
    """Per-sample ML failure indicator in {0, 0.5, 1} (0.5 = exact tie, coin flip).

    The ML decoder picks the more likely of the cosets ``E`` and ``E Xbar``
    (both consistent with the syndrome of ``E``); it fails when ``E Xbar`` is
    strictly more likely than the true coset.
    """
    if not (0.0 < p < 0.5):
        raise ValueError(f"p must be in (0, 0.5), got {p}")
    beta = 0.5 * math.log((1.0 - p) / p)
    E = np.asarray(errors, dtype=np.uint8)
    both = np.concatenate([E, E ^ code.xbar[None, :]])
    lz = log_partition(code, both, beta)
    lz_true, lz_flip = lz[: E.shape[0]], lz[E.shape[0] :]
    tol = rtol * np.maximum(np.abs(lz_true), 1.0)
    diff = lz_flip - lz_true
    return np.where(diff > tol, 1.0, np.where(diff < -tol, 0.0, 0.5))


def mwpm_decode_fails(code: PlanarCode, errors: np.ndarray) -> np.ndarray:
    """Per-sample MWPM (PyMatching) failure indicator on the SAME samples.

    Requires the optional ``[surface]`` extra. A residual ``E + correction`` has
    trivial syndrome; it is a logical error iff it anticommutes with ``Zbar``.
    """
    try:
        import pymatching
    except ImportError as exc:  # pragma: no cover - exercised only without extras
        raise ImportError('mwpm_decode_fails needs pip install ".[surface]"') from exc
    E = np.asarray(errors, dtype=np.uint8)
    matching = pymatching.Matching(code.checks)
    # float32 BLAS products: the sums are integers <= n << 2^24, hence exact.
    H_t = code.checks.T.astype(np.float32)
    synd = (E.astype(np.float32) @ H_t) % 2
    corr = matching.decode_batch(synd.astype(np.uint8))
    resid = (E ^ corr.astype(np.uint8)).astype(np.float32)
    if np.any((resid @ H_t) % 2):
        raise RuntimeError("MWPM correction does not reproduce the syndrome")
    return ((resid @ code.zbar.astype(np.float32)) % 2).astype(np.float64)


def exact_coset_log_probs(code: PlanarCode, error: np.ndarray, p: float) -> tuple[float, float]:
    """Brute-force ``log P(E <S>)`` and ``log P(E Xbar <S>)`` by enumerating the stabiliser group.

    Independent oracle for small codes (``2^(R C)`` group elements): pure GF(2)
    combinatorics on qubits, no spin model and no transfer matrix involved.
    """
    k = code.stars.shape[0]
    if k > 20:
        raise ValueError(f"stabiliser group too large for enumeration (2^{k})")
    coeff = ((np.arange(1 << k)[:, None] >> np.arange(k)[None, :]) & 1).astype(np.int64)
    group = (coeff @ code.stars.astype(np.int64)) % 2  # (2^k, n)
    E = np.asarray(error, dtype=np.int64)
    out = []
    for base in (E, E ^ code.xbar.astype(np.int64)):
        w = (group ^ base[None, :]).sum(axis=1)
        logw = w * math.log(p) + (code.n - w) * math.log1p(-p)
        mx = logw.max()
        out.append(float(mx + math.log(np.exp(logw - mx).sum())))
    return out[0], out[1]


# ---------------------------------------------------------------------------
# Sampling + threshold study
# ---------------------------------------------------------------------------
def _cell_rng(base_seed: int, d: int, p: float, chunk: int) -> np.random.Generator:
    p_lo, p_hi = _float64_words(p)
    return np.random.default_rng(
        np.random.SeedSequence([int(base_seed), int(d), int(chunk), _TAG, p_lo, p_hi])
    )


def _sample_errors(code: PlanarCode, p: float, base_seed: int, chunk: int, m: int) -> np.ndarray:
    """The ``m`` iid bit-flip errors of one chunk; the same arguments give the same samples."""
    return (_cell_rng(base_seed, code.d, p, chunk).random((m, code.n)) < p).astype(np.uint8)


@dataclass(frozen=True)
class DecoderCell:
    d: int
    p: float
    shots: int
    ml_fail: float
    """Number of ML failures (ties count 1/2)."""
    ml_ties: int
    """Samples on which both cosets are equally likely (failure weight 1/2 each)."""
    mwpm_fail: float
    """Number of MWPM failures (nan if MWPM was not run)."""
    both_fail: float
    """Sum of ``ml * mwpm`` over the samples (a tie on an MWPM failure counts 1/2)."""
    wall_seconds: float
    ml_tie_mwpm_fail: int = 0
    """ML ties on which MWPM fails; with the marginals this fixes the full 3 x 2 table."""


def simulate_decoders(
    d: int,
    p: float,
    *,
    shots: int,
    base_seed: int,
    chunk: int = 1000,
    with_mwpm: bool = True,
    engine: str = "transfer",
) -> DecoderCell:
    """Sample iid bit-flip errors and decode each sample with ML (and MWPM).

    ``engine``: ``"transfer"`` (state vector, ``2^(d-1)``) or ``"fermion"``
    (:mod:`planar_fermion`, polynomial). Both are exact and see the same samples.
    """
    if engine == "transfer":
        decode = ml_decode_fails
    elif engine == "fermion":
        from .planar_fermion import ml_decode_fails_fermion as decode
    else:
        raise ValueError(f"engine must be 'transfer' or 'fermion', got {engine!r}")
    if not isinstance(shots, (int, np.integer)) or shots < 1:
        raise ValueError(f"shots must be an integer >= 1, got {shots!r}")
    if not (0.0 < p < 0.5):
        raise ValueError(f"p must be in (0, 0.5), got {p}")
    if not isinstance(base_seed, (int, np.integer)) or base_seed < 0:
        raise ValueError(f"base_seed must be a non-negative integer, got {base_seed!r}")
    code = planar_code(d)
    t0 = time.perf_counter()
    ml = mw = both = 0.0
    ties = tie_mw = 0
    for k, lo in enumerate(range(0, shots, chunk)):
        m = min(chunk, shots - lo)
        E = _sample_errors(code, p, base_seed, k, m)
        f_ml = decode(code, E, p)
        ml += float(f_ml.sum())
        ties += int(np.sum(f_ml == 0.5))
        if with_mwpm:
            f_mw = mwpm_decode_fails(code, E)
            mw += float(f_mw.sum())
            both += float(np.sum(np.minimum(f_ml, f_mw)))
            tie_mw += int(np.sum((f_ml == 0.5) & (f_mw == 1.0)))
    return DecoderCell(
        d=int(d),
        p=float(p),
        shots=int(shots),
        ml_fail=ml,
        ml_ties=ties,
        mwpm_fail=mw if with_mwpm else float("nan"),
        both_fail=both if with_mwpm else float("nan"),
        wall_seconds=time.perf_counter() - t0,
        ml_tie_mwpm_fail=tie_mw,
    )


def _jeffreys_se(k: float, n: int) -> float:
    pt = (k + 0.5) / (n + 1.0)
    return math.sqrt(pt * (1.0 - pt) / n)


def _outcome_counts(c: DecoderCell, which: str) -> tuple[int, int, int]:
    """Integer counts ``(n_0, n_half, n_1)`` of the per-sample failure weight 0, 1/2, 1.

    Fail-closed on counts that no sample can produce (non-integral, negative, more ties than
    the failure weight allows): the bootstrap needs the outcome table, not just the mean.
    """
    ties = c.ml_ties if which == "ml" else 0
    k = c.ml_fail if which == "ml" else c.mwpm_fail
    for name, v in (("shots", c.shots), ("ties", ties)):
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
            raise ValueError(f"{name} must be an integer, got {v!r} (d={c.d}, p={c.p})")
    twice = 2.0 * float(k)
    if not math.isfinite(twice) or twice != math.floor(twice) or (int(twice) - ties) % 2:
        raise ValueError(f"{which}_fail={k!r} is no sum of {ties} ties and whole failures")
    n1 = (int(twice) - int(ties)) // 2
    n0 = int(c.shots) - int(ties) - n1
    if c.shots < 1 or ties < 0 or n1 < 0 or n0 < 0:
        raise ValueError(f"impossible counts d={c.d}, p={c.p}: {n0=}, {ties=}, {n1=}")
    return n0, int(ties), n1


def _joint_counts(c: DecoderCell) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    """The paired outcome table: rows ML weight 0, 1/2, 1, columns MWPM success, failure.

    The five stored counts fix all six entries. Counts are possible if and only if the
    entries are non-negative integers (they sum to ``shots`` by construction); anything else
    raises. Checking the marginals and Frechet bounds alone accepts e.g. an MWPM failure on
    a tie in a cell without ties.
    """
    number = (int, float, np.integer, np.floating)
    for name, v in (("ml", c.ml_fail), ("mwpm", c.mwpm_fail), ("both", c.both_fail)):
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, number):
            raise ValueError(f"{name}_fail must be a number, got {v!r} (d={c.d}, p={c.p})")
        if not 0 <= v <= 2**53:  # also NaN; a float is an exact count only up to 2^53
            raise ValueError(f"{name}_fail={v!r} is no count (d={c.d}, p={c.p})")
    tie_mw = c.ml_tie_mwpm_fail
    if isinstance(tie_mw, (bool, np.bool_)) or not isinstance(tie_mw, (int, np.integer)):
        raise ValueError(f"ml_tie_mwpm_fail must be an integer, got {tie_mw!r}")
    ml0, ties, ml1 = _outcome_counts(c, "ml")
    mw1 = _outcome_counts(c, "mwpm")[2]
    twice = 2.0 * float(c.both_fail)
    if twice != math.floor(twice) or (int(twice) - tie_mw) % 2:
        raise ValueError(f"both_fail={c.both_fail!r} does not fit {tie_mw} ties on MWPM failures")
    ml1_mw = (int(twice) - int(tie_mw)) // 2
    ml0_mw = mw1 - int(tie_mw) - ml1_mw
    table = ((ml0 - ml0_mw, ml0_mw), (ties - int(tie_mw), int(tie_mw)), (ml1 - ml1_mw, ml1_mw))
    if min(min(row) for row in table) < 0:
        raise ValueError(f"no paired sample has these counts (d={c.d}, p={c.p}): {table}")
    return table


def _paired_difference(
    ml_fail: float, mwpm_fail: float, both_fail: float, n: int, ml_ties: int = 0
) -> tuple[float, float, float]:
    """Paired MWPM - ML difference per sample, its standard error and z = diff/se.

    With ``x`` = MWPM - ML per sample (in {-1, -1/2, 0, 1/2, 1}) the sums of ``2x`` and
    ``(2x)^2`` are exact integers of the aggregated counts,

        S = 2 (MWPM - ML),    Q = 4 (ML + MWPM - 2 both) - ties,

    because a tie has ``ml^2 = 1/4 = ml - 1/4``. The unbiased variance of the mean is
    ``(n Q - S^2) / (4 n^2 (n - 1))``. (Up to 2026-12 the discordant fraction without the tie
    term and ``n`` instead of ``n - 1`` were used: an upper bound with ties, a relative
    difference of ``1/(2n)`` in the SE without.)

    ``z`` distinguishes three cases instead of mapping every ``se <= 0`` to ``+inf``
    (Codex review, PR #44):

    * ``se`` undefined (one shot, NaN/inf input): ``z = nan`` -- no claim;
    * no observed difference (``diff == 0``, e.g. no discordant shot): ``z = 0`` --
      the exact sign/McNemar test has p = 1 here, there is no evidence either way;
    * ``se == 0`` with ``diff != 0`` (every shot discordant in one direction): the
      sign of ``diff`` times ``inf``. This is a marker for a degenerate variance estimate,
      not a significance level.
    """
    diff = (mwpm_fail - ml_fail) / n
    s1 = 2.0 * (mwpm_fail - ml_fail)
    s2 = 4.0 * (ml_fail + mwpm_fail - 2.0 * both_fail) - ml_ties
    var4 = max(n * s2 - s1 * s1, 0.0) / (n - 1) if n > 1 else float("nan")
    se = math.sqrt(var4) / (2.0 * n)
    if not (math.isfinite(se) and math.isfinite(diff)):
        z = float("nan")
    elif se > 0.0:
        z = diff / se
    elif diff == 0.0:
        z = 0.0
    else:
        z = math.copysign(float("inf"), diff)
    return diff, se, z


def _crossings_from_rates(
    ds: list[int], ps: list[float], rate: dict[tuple[int, float], float]
) -> dict[str, float]:
    out = {}
    for i, da in enumerate(ds):
        for db in ds[i + 1 :]:
            out[f"{da}-{db}"] = crossing_point(
                ps, [rate[(da, p)] for p in ps], [rate[(db, p)] for p in ps]
            )
    return out


# Data support of a failure-rate collapse (Issue #77). With all failures in ONE cell the
# polynomial can always bend through that cell: rank and bound gates still accept some
# positions (measured: 2 of the 15 positions of a 3 x 5 grid), although one event cannot
# locate a threshold. Each outcome (failure, no failure) must therefore be seen in at least
# this many cells. A conservative publication rule, not an identifiability theorem.
_MIN_SUPPORT_CELLS = 2


def _rates_supported(rates: np.ndarray) -> bool:
    return bool(
        np.count_nonzero(rates > 0.0) >= _MIN_SUPPORT_CELLS
        and np.count_nonzero(rates < 1.0) >= _MIN_SUPPORT_CELLS
    )


def _resample_rate(rng: np.random.Generator, counts: tuple[int, int, int]) -> float:
    """One parametric-bootstrap failure rate of a cell.

    Tie-free cells draw ``Binomial(n, n_1/n)`` (unchanged stream: committed tie-free
    artefacts replay bit-identically). With ties the per-sample weight is 0, 1/2 or 1 and the
    outcome table is resampled as a multinomial; a binomial with the same mean would
    overstate the variance.
    """
    n0, nh, n1 = counts
    n = n0 + nh + n1
    if nh == 0:
        return rng.binomial(n, n1 / n) / n
    _, bh, b1 = rng.multinomial(n, [n0 / n, nh / n, n1 / n])
    return (b1 + 0.5 * bh) / n


def threshold_analysis(
    cells: Sequence[DecoderCell], *, which: str, n_boot: int, seed: int, deg: int = 3
) -> dict:
    """Pairwise crossings + collapse (p_c, nu) with a parametric bootstrap over shots.

    The intervals cover shot noise only: not the choice of distances, window, polynomial
    degree or the missing correction-to-scaling terms.
    """
    if which not in ("ml", "mwpm"):
        raise ValueError(f"which must be 'ml' or 'mwpm', got {which!r}")
    n_boot = _require_n_boot(n_boot)
    ds = sorted({c.d for c in cells})
    ps = sorted({c.p for c in cells})
    by = {(c.d, c.p): c for c in cells}
    if len(by) != len(cells) or len(by) != len(ds) * len(ps):
        raise ValueError("cells must form a complete (d x p) grid without duplicates")
    counts = {key: _outcome_counts(c, which) for key, c in by.items()}
    k_of = {key: (c.ml_fail if which == "ml" else c.mwpm_fail) for key, c in by.items()}
    rate = {key: k_of[key] / by[key].shots for key in by}
    central = _crossings_from_rates(ds, ps, rate)
    rng = np.random.default_rng(seed)
    boots: dict[str, list[float]] = {k: [] for k in central}
    boot_rates = []
    for _ in range(n_boot):
        br = {key: _resample_rate(rng, counts[key]) for key in by}
        boot_rates.append(br)
        for k, v in _crossings_from_rates(ds, ps, br).items():
            boots[k].append(v)
    keys = [(d, p) for d in ds for p in ps]
    collapse = summarize_collapse(
        np.array([p for _, p in keys]),
        np.array([d for d, _ in keys], dtype=np.float64),
        np.array([rate[k] for k in keys]),
        np.array([_jeffreys_se(k_of[k], by[k].shots) for k in keys]),
        np.array([[br[k] for k in keys] for br in boot_rates]),
        pc0=float(np.mean(ps)),
        nu0=1.5,
        deg=deg,
        supported=_rates_supported,
    )
    return {
        "crossings": {k: summarize_crossing(v, boots[k]) for k, v in central.items()},
        "collapse": {**collapse, "ds": ds},
    }


def _job(args: tuple) -> DecoderCell:
    d, p, kw = args
    return simulate_decoders(d, p, **kw)


def run_threshold(
    *,
    ds: Sequence[int],
    ps: Sequence[float],
    shots: dict[int, int],
    base_seed: int,
    n_boot: int = 400,
    workers: int = 1,
    with_mwpm: bool = True,
    verbose: bool = True,
) -> dict:
    """ML (+ paired MWPM) decoding over a (d x p) grid -> evidence-pack dict."""
    missing = [d for d in ds if d not in shots]
    if missing:
        raise ValueError(f"shots has no entry for d={missing}")
    jobs = [
        (d, p, dict(shots=shots[d], base_seed=base_seed, with_mwpm=with_mwpm))
        for d in ds
        for p in ps
    ]
    jobs.sort(key=lambda j: -(j[2]["shots"] * j[0] ** 2 * 2 ** (j[0] - 1)))
    cells: list[DecoderCell] = []
    runner = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        it = runner.map(_job, jobs) if runner else map(_job, jobs)
        for c in it:
            cells.append(c)
            if verbose:
                print(
                    f"d={c.d:2d} p={c.p:.4f} ML={c.ml_fail / c.shots:.5f} "
                    f"MWPM={c.mwpm_fail / c.shots:.5f} ({c.wall_seconds:.0f}s)",
                    flush=True,
                )
    finally:
        if runner:
            runner.shutdown()
    cells.sort(key=lambda c: (c.d, c.p))
    rows = []
    for c in cells:
        n = c.shots
        row = {
            "d": c.d,
            "p": c.p,
            "shots": n,
            "ml_fail": c.ml_fail,
            "ml_rate": c.ml_fail / n,
            "ml_se": _jeffreys_se(c.ml_fail, n),
            "ml_ties": c.ml_ties,
            "wall_seconds": c.wall_seconds,
        }
        if with_mwpm:
            diff, se, z = _paired_difference(c.ml_fail, c.mwpm_fail, c.both_fail, n, c.ml_ties)
            row.update(
                {
                    "mwpm_fail": c.mwpm_fail,
                    "mwpm_rate": c.mwpm_fail / n,
                    "mwpm_se": _jeffreys_se(c.mwpm_fail, n),
                    "both_fail": c.both_fail,
                    "paired_mwpm_minus_ml": diff,
                    "paired_se": se,
                    "paired_z": z,
                }
            )
        rows.append(row)
    report = {
        "tool": "adaptiverg_qec.planar_ml (Issue #43: exact ML decoder <-> Nishimori point)",
        "claim_tier": (
            "exact per-sample thermal averages (transfer matrix); FSS over small d, "
            "no correction-to-scaling control"
        ),
        "model": (
            "unrotated planar surface code, code-capacity iid bit flips p; ML = compare "
            "Z_RBIM(E) vs Z_RBIM(E Xbar) at beta_N; MWPM = PyMatching on the same checks"
        ),
        "rng_policy": "SeedSequence([base_seed, d, chunk, 'PMLD', p_words]) per cell chunk",
        "parameters": {
            "ds": sorted(set(ds)),
            "ps": sorted(set(ps)),
            "shots": {str(k): v for k, v in sorted(shots.items())},
            "base_seed": base_seed,
            "n_boot": n_boot,
        },
        "environment": _environment(),
        "literature": {
            "ml_pc_nishimori": LITERATURE_PC,
            "ml_pc_honecker": 0.1094,
            "nu_nishimori": LITERATURE_NU,
            "mwpm_pc": 0.103,
            "refs": [
                "Dennis, Kitaev, Landahl, Preskill, J. Math. Phys. 43, 4452 (2002)",
                "Honecker, Picco, Pujol, PRL 87, 047201 (2001)",
                "Hasenbusch, Parisen Toldin, Pelissetto, Vicari, PRE 77, 051115 (2008)",
                "Bravyi, Suchara, Vargo, PRA 90, 032326 (2014)",
            ],
        },
        "cells": rows,
        "ml": threshold_analysis(cells, which="ml", n_boot=n_boot, seed=base_seed + 1),
    }
    if with_mwpm:
        report["mwpm"] = threshold_analysis(cells, which="mwpm", n_boot=n_boot, seed=base_seed + 2)
    return report


def _parse_map(items: Sequence[str]) -> dict[int, int]:
    out = {}
    for it in items:
        k, _, v = it.partition(":")
        if not v:
            raise argparse.ArgumentTypeError(f"entry must be d:shots, got {it!r}")
        out[int(k)] = int(v)
    return out


def _main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ds", type=int, nargs="+", default=[5, 7, 9, 11, 13])
    ap.add_argument(
        "--ps", type=float, nargs="+", default=[0.095, 0.100, 0.105, 0.110, 0.115, 0.120, 0.125]
    )
    ap.add_argument(
        "--shots",
        nargs="+",
        default=["5:200000", "7:200000", "9:100000", "11:50000", "13:25000"],
        help="d:shots pairs",
    )
    ap.add_argument("--no-mwpm", action="store_true")
    ap.add_argument("--n-boot", type=int, default=400)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--seed", type=int, default=20260925)
    ap.add_argument("--json", type=Path, default=Path("results/planar-ml-threshold.json"))
    raw = list(argv) if argv is not None else sys.argv[1:]
    a = ap.parse_args(raw)
    t0 = time.perf_counter()
    report = run_threshold(
        ds=a.ds,
        ps=a.ps,
        shots=_parse_map(a.shots),
        base_seed=a.seed,
        n_boot=a.n_boot,
        workers=a.workers,
        with_mwpm=not a.no_mwpm,
    )
    report["wall_seconds_total"] = time.perf_counter() - t0
    report["command"] = "python -m adaptiverg_qec.planar_ml " + " ".join(raw)
    a.json.parent.mkdir(parents=True, exist_ok=True)
    # Strict JSON: an undetermined collapse is null, never the non-standard NaN token.
    report = _json_safe(report)
    a.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    summary = {k: report[k] for k in report if k in ("ml", "mwpm")}
    print(json.dumps(summary, indent=2, allow_nan=False))
    print(f"wrote {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
