"""Planar-code thresholds with controlled corrections to scaling (d = 5..31, Issue #43).

:mod:`planar_ml` ends at d = 13 and fits the leading scaling form only; its interval is
statistical and the distance bins drift towards the literature value. With the polynomial
exact decoder (:mod:`planar_fermion`) the lever arm grows to d = 31 and the drift can be
modelled instead of quoted. ML and MWPM decode the SAME samples.

Registered plan (:data:`PLAN`, fixed and committed before the first shot was drawn)
-----------------------------------------------------------------------------------
* Grid ``ds x ps`` with the shots per distance given there; fresh base seed.
* Window: ML ``0.100..0.118`` around the Nishimori point, MWPM ``0.094..0.112`` around the
  zero-temperature RBIM threshold (7 values each).
* Models for the failure rate, ``x = (p - p_c) d^{1/nu}``, each on ``d >= d_min``:

  - ``M0``: ``sum_{k<=3} a_k x^k`` (leading order), ``d_min = 5..13``,
  - ``M1(w)``: ``M0`` plus ``(b_0 + b_1 x) d^{-w}`` with ``w`` FIXED at 0.7, 1, 1.5, 2, 3
    and ``d_min = 5, 7, 9``. An open code has boundary corrections (``d -> d + const``), hence
    ``w = 1``; ``w`` is not fitted because ``w``, ``b_0`` and ``p_c`` are nearly degenerate.

* Combination: model averaging with weights ``exp(-(chi^2 + 2 k + 2 N_cut) / 2)`` (``k``
  parameters, ``N_cut`` points removed by ``d_min``; Jay & Neil, PRD 103, 114502 (2021)).
  Central value = weighted mean; statistical error = parametric bootstrap of the weighted
  mean at fixed weights; systematic error = weighted standard deviation of the model values;
  total = quadratic sum. If no model reaches ``P(chi^2) >= 0.01`` the result is undetermined.

The rule was calibrated on PLANTED data only (:func:`coverage_study`). A first version (first
``M0`` with ``P(chi^2) >= 0.1`` as central value) was dropped there, before any shot was
drawn: it often refused ordinary noise and otherwise preferred a biased leading-order fit. A
narrower ``w`` set (1, 1.5, 2) covered only 53 % when the planted exponent was 0.7 or 3; the
registered set covers 87-99 % for planted exponents 0.7..3 (300 data sets per scenario).

Not covered: the choice of the registered model family itself (cubic, window, ``w`` set).

Claim ceiling: finite-size-scaling estimate for THIS code, noise model (code capacity, iid
bit flips, perfect syndromes) and distance range; no circuit-level statement.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import optimize, stats

from .planar_fermion import ml_decode_fails_fermion
from .planar_ml import (
    DecoderCell,
    _jeffreys_se,
    _joint_counts,
    _outcome_counts,
    _paired_difference,
    _rates_supported,
    _resample_rate,
    _sample_errors,
    ml_decode_fails,
    planar_code,
    simulate_decoders,
)
from .rbim_fss import (
    _BOUND_RTOL,
    LITERATURE_NU,
    LITERATURE_PC,
    LITERATURE_PC_ERR,
    _environment,
    _json_safe,
    _percentiles,
    _require_n_boot,
    interval_exists,
    point_in_interval,
    worst_case_ci,
)

__all__ = [
    "PLAN",
    "plan_fingerprint",
    "fit_scaling",
    "analyse_threshold",
    "coverage_study",
    "run_plan",
    "reanalyse",
]

PLAN: dict = {
    "ds": [5, 7, 9, 11, 13, 17, 21, 25, 31],
    "ps": [0.094, 0.097, 0.100, 0.103, 0.106, 0.109, 0.112, 0.115, 0.118],
    "shots": {
        "5": 400_000, "7": 400_000, "9": 400_000, "11": 400_000, "13": 400_000,
        "17": 300_000, "21": 200_000, "25": 150_000, "31": 100_000,
    },
    "base_seed": 20261223,
    "window": {"ml": [0.100, 0.118], "mwpm": [0.094, 0.112]},
    "poly_deg": 3,
    "models": [
        [None, 5], [None, 7], [None, 9], [None, 11], [None, 13],
        [0.7, 5], [0.7, 7], [0.7, 9], [1.0, 5], [1.0, 7], [1.0, 9], [1.5, 5], [1.5, 7],
        [1.5, 9], [2.0, 5], [2.0, 7], [2.0, 9], [3.0, 5], [3.0, 7], [3.0, 9],
    ],
    "p_value_min": 0.01,
    "n_boot": 400,
}  # fmt: skip
"""Registered plan; its fingerprint is pinned in ``tests/test_planar_fss.py``."""

_NU_BOX = (0.3, 5.0)
_IDENT_RTOL = 1e-6  # numeric Jacobian, same reasoning as qec_fss._IDENT_RTOL
_STARTS = tuple((f, nu) for f in (0.25, 0.5, 0.75) for nu in (0.8, 1.5, 3.0))


def plan_fingerprint(plan: dict | None = None) -> str:
    blob = json.dumps(PLAN if plan is None else plan, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


# ---------------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------------
def _basis(
    p: np.ndarray, d: np.ndarray, pc: float, nu: float, omega: float | None, deg: int, norm: float
) -> np.ndarray:
    x = (p - pc) * d ** (1.0 / nu) * norm
    cols = [x**k for k in range(deg + 1)]
    if omega is not None:
        c = (d / d.min()) ** (-omega)
        cols += [c, c * x]
    return np.column_stack(cols)


def fit_scaling(
    p: np.ndarray,
    d: np.ndarray,
    y: np.ndarray,
    sigma: np.ndarray,
    *,
    omega: float | None = None,
    deg: int = 3,
    starts: Sequence[tuple[float, float]] | None = None,
) -> dict:
    """Variable-projection fit of ``M0`` (``omega=None``) or ``M1(omega)``.

    The linear coefficients are eliminated exactly, so only ``(p_c, nu)`` are searched, from
    nine starts spread over the box unless ``starts`` is given; ``n_optima`` counts the
    distinct converged local minima found (a global check the local rank test cannot give).
    """
    p, d, y, sigma = (np.asarray(a, dtype=np.float64) for a in (p, d, y, sigma))
    if not (p.shape == d.shape == y.shape == sigma.shape) or p.ndim != 1:
        raise ValueError("p, d, y, sigma must be 1-D arrays of equal length")
    if not np.all(np.isfinite(np.concatenate([p, d, y, sigma]))) or np.any(sigma <= 0):
        raise ValueError("need finite data and sigma > 0")
    if omega is not None and not (math.isfinite(omega) and omega > 0):
        raise ValueError(f"omega must be finite and > 0, got {omega}")
    n_par = 2 + deg + 1 + (0 if omega is None else 2)
    if p.size <= n_par or np.unique(d).size < (2 if omega is None else 3):
        raise ValueError("too few points or distances for this model")
    span = float(np.ptp(p))
    norm = 1.0 / (span * float(np.median(d)) ** (1.0 / 1.5))
    lo, hi = np.array([p.min(), _NU_BOX[0]]), np.array([p.max(), _NU_BOX[1]])
    yw = y / sigma

    def resid(theta: np.ndarray) -> np.ndarray:
        X = _basis(p, d, theta[0], theta[1], omega, deg, norm) / sigma[:, None]
        q, _ = np.linalg.qr(X)
        return yw - q @ (q.T @ yw)

    if starts is None:
        starts = [(p.min() + f * span, nu) for f, nu in _STARTS]
    fits = [
        optimize.least_squares(resid, s, bounds=(lo, hi), x_scale=[span / 10.0, 0.5])
        for s in starts
    ]
    fits = [f for f in fits if f.success]
    if not fits:  # same keys as a determined fit: callers read them before the reason
        return {
            "pc": math.nan,
            "nu": math.nan,
            "pc_se_lin": math.nan,
            "reason": "optimizer_not_converged",
            "n_par": n_par,
            "chi2": math.nan,
            "dof": int(p.size - n_par),
            "chi2_p_value": math.nan,
            "coef": [],
            "fitted": np.full(p.size, math.nan),
            "n_optima": 0,
        }
    best = min(fits, key=lambda f: f.cost)
    optima: list[np.ndarray] = []
    for f in fits:
        if all(np.any(np.abs(f.x - o) > 1e-2 * (hi - lo)) for o in optima):
            optima.append(f.x)
    jtj = best.jac.T @ best.jac
    s = np.linalg.svd(best.jac * [span / 10.0, 0.5], compute_uv=False)
    reason = None
    if not s[-1] > _IDENT_RTOL * float(np.linalg.norm(yw)):
        reason = "not_identifiable"
    elif np.any(np.minimum(best.x - lo, hi - best.x) <= _BOUND_RTOL * (hi - lo)):
        reason = "at_parameter_bound"
    elif not _rates_supported(y):
        reason = "insufficient_support"
    chi2, dof = 2.0 * float(best.cost), int(p.size - n_par)
    X = _basis(p, d, best.x[0], best.x[1], omega, deg, norm)
    coef = np.linalg.lstsq(X / sigma[:, None], yw, rcond=None)[0]
    return {
        "pc": float(best.x[0]) if reason is None else math.nan,
        "nu": float(best.x[1]) if reason is None else math.nan,
        "pc_se_lin": (float(math.sqrt(np.linalg.inv(jtj)[0, 0])) if reason is None else math.nan),
        "reason": reason,
        "n_par": n_par,
        "chi2": chi2,
        "dof": dof,
        "chi2_p_value": float(stats.chi2.sf(chi2, dof)),
        "coef": [float(a) for a in coef],
        "fitted": X @ coef,
        "n_optima": len(optima),
    }


def _bootstrap(p, d, sigma, yb, point: dict, omega, deg) -> tuple[np.ndarray, np.ndarray]:
    pcs, nus = np.full(len(yb), np.nan), np.full(len(yb), np.nan)
    if point["reason"] is None:
        for i, y in enumerate(yb):
            f = fit_scaling(
                p, d, y, sigma, omega=omega, deg=deg, starts=[(point["pc"], point["nu"])]
            )
            pcs[i], nus[i] = f["pc"], f["nu"]
    return pcs, nus


# ---------------------------------------------------------------------------
# Registered analysis
# ---------------------------------------------------------------------------
def model_name(omega: float | None, d_min: int) -> str:
    return f"M0(d>={d_min})" if omega is None else f"M1(w={omega:g},d>={d_min})"


def average_models(fits: dict[str, dict], n_total: int, p_value_min: float) -> dict | None:
    """AIC weights with the data-cut penalty, weighted mean and between-model spread of p_c."""
    ok = {k: f for k, f in fits.items() if f["reason"] is None}
    if not any(f["chi2_p_value"] >= p_value_min for f in ok.values()):
        return None
    aic = {
        k: f["chi2"] + 2 * f["n_par"] + 2 * (n_total - f["dof"] - f["n_par"]) for k, f in ok.items()
    }
    best = min(aic.values())
    w = {k: math.exp(-0.5 * (v - best)) for k, v in aic.items()}
    tot = sum(w.values())
    w = {k: v / tot for k, v in w.items()}
    out = {"weights": w}
    for key in ("pc", "nu"):
        mean = sum(w[k] * ok[k][key] for k in w)
        out[key] = mean
        out[f"{key}_sys"] = math.sqrt(sum(w[k] * (ok[k][key] - mean) ** 2 for k in w))
    return out


def analyse_threshold(
    cells: Sequence[DecoderCell], *, which: str, plan: dict | None = None, seed: int = 0
) -> dict:
    """Apply the registered models and the averaging rule to one decoder."""
    plan = PLAN if plan is None else plan
    if which not in ("ml", "mwpm"):
        raise ValueError(f"which must be 'ml' or 'mwpm', got {which!r}")
    n_boot = _require_n_boot(plan["n_boot"])
    if len({(c.d, c.p) for c in cells}) != len(cells):
        raise ValueError("duplicate cells")
    p_lo, p_hi = plan["window"][which]
    use = sorted(
        (c for c in cells if p_lo - 1e-12 <= c.p <= p_hi + 1e-12), key=lambda c: (c.d, c.p)
    )
    ds = sorted({c.d for c in use})
    if not use or len(use) != len(ds) * len({c.p for c in use}):
        raise ValueError("cells must form a complete (d x p) grid in the window")
    counts = [_outcome_counts(c, which) for c in use]
    p = np.array([c.p for c in use])
    d = np.array([c.d for c in use], dtype=np.float64)
    k = np.array([n1 + 0.5 * nh for _, nh, n1 in counts])
    y = k / np.array([c.shots for c in use])
    sig = np.array([_jeffreys_se(kk, c.shots) for kk, c in zip(k, use, strict=True)])
    rng = np.random.default_rng(seed)
    yb = np.array([[_resample_rate(rng, c) for c in counts] for _ in range(n_boot)])
    deg = plan["poly_deg"]

    fits: dict[str, dict] = {}
    boots: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for omega, d_min in plan["models"]:
        m, name = d >= d_min, model_name(omega, d_min)
        f = fit_scaling(p[m], d[m], y[m], sig[m], omega=omega, deg=deg)
        boots[name] = _bootstrap(p[m], d[m], sig[m], yb[:, m], f, omega, deg)
        fits[name] = {
            **{k_: v for k_, v in f.items() if k_ != "fitted"},
            "pc_ci": list(worst_case_ci(boots[name][0])),
            "pc_se": _percentiles(boots[name][0])[2],
            "n_boot_ok": int(np.isfinite(boots[name][0]).sum()),
        }
    out = {
        "decoder": which,
        "window": [p_lo, p_hi],
        "n_boot": n_boot,
        "models": fits,
        "interval_covers": "pc_ci_stat: shot noise at fixed model weights; model choice: pc_sys",
    }
    avg = average_models(fits, p.size, plan["p_value_min"])
    if avg is None:
        return {**out, "status": "undetermined", "undetermined_reason": "no acceptable model"}
    w = avg["weights"]
    pc_b = sum(w[m] * boots[m][0] for m in w)
    nu_b = sum(w[m] * boots[m][1] for m in w)
    pc_se, nu_se = _percentiles(pc_b)[2], _percentiles(nu_b)[2]
    for m in fits:
        fits[m]["weight"] = w.get(m, 0.0)
    reason = None
    if not (interval_exists(pc_b) and interval_exists(nu_b)):
        # A replicate counts only if every averaged model accepts it. Without a finite
        # unconditional interval the spread of the accepted rest is no error estimate.
        reason = "refits_refused"
    elif not (
        point_in_interval(avg["pc"], *worst_case_ci(pc_b))
        and point_in_interval(avg["nu"], *worst_case_ci(nu_b))
    ):
        reason = "point_outside_interval"
    if reason is not None:
        return {
            **out,
            "status": "undetermined",
            "undetermined_reason": reason,
            "n_boot_ok": int(np.isfinite(pc_b).sum()),
        }
    return {
        **out,
        "status": "estimated",
        "undetermined_reason": None,
        "pc": avg["pc"],
        "pc_ci_stat": list(worst_case_ci(pc_b)),
        "pc_se_stat": pc_se,
        "pc_sys": avg["pc_sys"],
        "pc_err_total": math.hypot(pc_se, avg["pc_sys"]),
        "nu": avg["nu"],
        "nu_ci_stat": list(worst_case_ci(nu_b)),
        "nu_se_stat": nu_se,
        "nu_sys": avg["nu_sys"],
        "nu_err_total": math.hypot(nu_se, avg["nu_sys"]),
    }


# ---------------------------------------------------------------------------
# Coverage study (ADEMP: Morris, White & Crowther, Stat. Med. 38, 2074 (2019))
# ---------------------------------------------------------------------------
def _coverage_job(args: tuple) -> tuple[float, float, float, float]:
    seed, p, d, n, truth, models, deg, pv, pc0 = args
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0x434F56]))
    k = rng.binomial(n, truth)
    y = k / n
    sig = np.array([_jeffreys_se(kk, nn) for kk, nn in zip(k, n, strict=True)])
    fits = {}
    for omega, d_min in models:
        m = d >= d_min
        fits[model_name(omega, d_min)] = fit_scaling(
            p[m], d[m], y[m], sig[m], omega=omega, deg=deg, starts=[(pc0, 1.5)]
        )
    avg = average_models(fits, p.size, pv)
    lead = fits[model_name(None, int(d.min()))]
    if avg is None:
        return math.nan, math.nan, lead["pc"], lead["pc_se_lin"]
    # Weighted linearised variances: upper bound (Cauchy-Schwarz) of the SE of the mean.
    stat = sum(w * fits[m]["pc_se_lin"] for m, w in avg["weights"].items())
    return avg["pc"], math.hypot(stat, avg["pc_sys"]), lead["pc"], lead["pc_se_lin"]


def coverage_study(
    p: np.ndarray,
    d: np.ndarray,
    shots: np.ndarray,
    truth: np.ndarray,
    pc_true: float,
    *,
    plan: dict | None = None,
    n_outer: int,
    seed: int,
    workers: int = 1,
) -> dict[str, dict]:
    """Coverage of ``p_c +- 1.96 * total error`` for PLANTED rates in the registered design.

    Aim: is the interval of the averaging rule calibrated? Data: independent binomial counts
    with means ``truth`` (known ``pc_true``). Estimand: ``p_c``. Methods: the registered
    average and, for contrast, the leading-order fit on all distances with its statistical
    error only. Performance: coverage (a refusal counts as NOT covering), bias, refusals,
    with Monte Carlo standard errors. The statistical error is linearised here (no inner
    bootstrap); ``analyse_threshold`` uses the bootstrap and also refuses when too many
    refits are refused, which this study cannot see.
    """
    plan = PLAN if plan is None else plan
    n = np.asarray(shots, dtype=np.int64)
    models = tuple(tuple(m) for m in plan["models"])
    jobs = [
        (seed + i, p, d, n, truth, models, plan["poly_deg"], plan["p_value_min"], float(p.mean()))
        for i in range(int(n_outer))
    ]
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            res = np.array(list(ex.map(_coverage_job, jobs, chunksize=8)))
    else:
        res = np.array([_coverage_job(j) for j in jobs])
    out = {}
    for name, (est, se) in {"average": res[:, :2].T, "leading_order": res[:, 2:].T}.items():
        good = np.isfinite(est) & np.isfinite(se)
        cover = float(np.mean(good & (np.abs(est - pc_true) <= 1.96 * np.nan_to_num(se))))
        out[name] = {
            "coverage": cover,
            "coverage_mcse": math.sqrt(cover * (1 - cover) / n_outer),
            "bias": float(np.mean(est[good]) - pc_true),
            "bias_mcse": float(np.std(est[good], ddof=1) / math.sqrt(good.sum())),
            "empirical_se": float(np.std(est[good], ddof=1)),
            "mean_reported_error": float(np.mean(se[good])),
            "refused": int(np.sum(~good)),
            "n_outer": int(n_outer),
        }
    return out


# ---------------------------------------------------------------------------
# Run + re-analysis
# ---------------------------------------------------------------------------
def _job(a: tuple) -> DecoderCell:
    d, p, shots, seed = a
    return simulate_decoders(d, p, shots=shots, base_seed=seed, engine="fermion")


def _row(c: DecoderCell) -> dict:
    diff, se, z = _paired_difference(c.ml_fail, c.mwpm_fail, c.both_fail, c.shots, c.ml_ties)
    return {
        "d": c.d,
        "p": c.p,
        "shots": c.shots,
        "ml_fail": c.ml_fail,
        "ml_ties": c.ml_ties,
        "mwpm_fail": c.mwpm_fail,
        "both_fail": c.both_fail,
        "ml_tie_mwpm_fail": c.ml_tie_mwpm_fail,
        "ml_rate": c.ml_fail / c.shots,
        "mwpm_rate": c.mwpm_fail / c.shots,
        "paired_mwpm_minus_ml": diff,
        "paired_se": se,
        "paired_z": z,
        "wall_seconds": c.wall_seconds,
    }


def _cells(rows: Sequence[dict]) -> list[DecoderCell]:
    keys = ("d", "p", "shots", "ml_fail", "ml_ties", "mwpm_fail", "both_fail", "wall_seconds")
    return [
        DecoderCell(**{k: r[k] for k in keys}, ml_tie_mwpm_fail=r["ml_tie_mwpm_fail"]) for r in rows
    ]


def _analyse(cells: list[DecoderCell], plan: dict) -> dict:
    out = {
        w: analyse_threshold(cells, which=w, plan=plan, seed=plan["base_seed"] + i)
        for i, w in ((1, "ml"), (2, "mwpm"))
    }
    ml = out["ml"]
    if ml["status"] == "estimated":
        ml["minus_literature"] = ml["pc"] - LITERATURE_PC
        ml["minus_literature_over_error"] = ml["minus_literature"] / math.hypot(
            ml["pc_err_total"], LITERATURE_PC_ERR
        )
    return out


def run_plan(plan: dict | None = None, *, workers: int = 1, verbose: bool = True) -> dict:
    """Draw and decode the registered grid, then analyse it."""
    plan = PLAN if plan is None else plan
    jobs = [
        (d, p, plan["shots"][str(d)], plan["base_seed"]) for d in plan["ds"] for p in plan["ps"]
    ]
    jobs.sort(key=lambda j: -j[2] * j[0] ** 3)
    cells = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for c in ex.map(_job, jobs):
            cells.append(c)
            if verbose:
                print(
                    f"d={c.d:2d} p={c.p:.4f} ML={c.ml_fail / c.shots:.5f} "
                    f"MWPM={c.mwpm_fail / c.shots:.5f} ties={c.ml_ties} ({c.wall_seconds:.0f}s)",
                    flush=True,
                )
    cells.sort(key=lambda c: (c.d, c.p))
    return {
        "tool": "adaptiverg_qec.planar_fss",
        "claim_tier": (
            "finite-size scaling d=5..31 with correction-to-scaling variants; code-capacity iid "
            "bit flips, perfect syndromes; no circuit-level statement"
        ),
        "model": "unrotated planar code; ML = exact free-fermion RBIM ratio, MWPM = PyMatching",
        "plan": plan,
        "plan_fingerprint": plan_fingerprint(plan),
        "environment": _environment(),
        "literature": {
            "ml_pc_nishimori": LITERATURE_PC,
            "ml_pc_err": LITERATURE_PC_ERR,
            "nu_nishimori": LITERATURE_NU,
            "ref": "Hasenbusch, Parisen Toldin, Pelissetto, Vicari, PRE 77, 051115 (2008)",
        },
        "cells": [_row(c) for c in cells],
        "analysis": _analyse(cells, plan),
    }


def _max_rel_diff(a, b) -> float:
    """Largest relative difference of two JSON trees; ``inf`` on any structural mismatch.

    Reports store undefined values as ``null``, so a non-finite number (``1e400`` parses to
    infinity) is a mismatch too: its relative difference would be NaN, which ``max`` drops.
    """
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return math.inf
        return max((_max_rel_diff(a[k], b[k]) for k in a), default=0.0)
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return math.inf
        return max((_max_rel_diff(x, y) for x, y in zip(a, b, strict=True)), default=0.0)
    if isinstance(a, bool) != isinstance(b, bool):  # 0 == False in Python, not in a report
        return math.inf
    if isinstance(a, float) and isinstance(b, (int, float)):
        if not (abs(a) <= sys.float_info.max and abs(b) <= sys.float_info.max):
            return math.inf
        return abs(a - b) / max(abs(a), abs(b), 1e-300) if a != b else 0.0
    return 0.0 if a == b else math.inf


def reanalyse(report: dict, *, replay_shots: int = 0) -> dict[str, bool]:
    """Gates on a stored report: everything derivable is recomputed from the raw counts.

    P1 registered plan and grid, P2 joint count table exists, P3 rows and analysis reproduce,
    P4 ML beats MWPM on the same samples wherever the difference is resolved, P5 ML threshold
    compatible with the literature value within 3 total errors, P6 MWPM threshold below ML,
    P7 both exact engines agree sample by sample on fresh errors (needs no stored data).
    """
    cells = _cells(report["cells"])
    plan = report["plan"]
    grid = [(d, p, plan["shots"][str(d)]) for d in plan["ds"] for p in plan["ps"]]
    if [(c.d, c.p, c.shots) for c in cells] != grid:
        return {"P1_registered_plan": False}  # wrong grid: nothing further is comparable
    gates = {
        "P1_registered_plan": plan_fingerprint(plan)
        == report["plan_fingerprint"]
        == plan_fingerprint()
    }
    try:
        for c in cells:
            _joint_counts(c)
        gates["P2_counts_feasible"] = True
    except ValueError:
        return {**gates, "P2_counts_feasible": False}
    fresh = _json_safe({"cells": [_row(c) for c in cells], "analysis": _analyse(cells, plan)})
    # EVERY derived field is compared. Fits move at the optimizer tolerance across BLAS
    # kernels: at most 1e-5 relative over four OpenBLAS core types (2026-12-26).
    gates["P3_reproduces"] = (
        _max_rel_diff(fresh["cells"], report["cells"]) <= 1e-12
        and _max_rel_diff(fresh["analysis"], report["analysis"]) <= 1e-4
    )
    ml, mw = fresh["analysis"]["ml"], fresh["analysis"]["mwpm"]
    both = ml["status"] == mw["status"] == "estimated"
    gates["P4_ml_beats_mwpm"] = all(r["paired_z"] > 3.0 for r in fresh["cells"])
    gates["P5_ml_literature"] = both and abs(ml["minus_literature_over_error"]) < 3.0
    gates["P6_mwpm_below_ml"] = both and mw["pc"] + 3 * mw["pc_err_total"] < ml["pc"]
    gates["P7_engines_agree"] = _engines_agree()
    return gates


# ---------------------------------------------------------------------------
# Post-hoc robustness (NOT part of the registered analysis; changes no headline number)
# ---------------------------------------------------------------------------
_VARIANTS: tuple[tuple[str, dict, tuple[int, ...] | None], ...] = (
    ("quadratic", {"poly_deg": 2}, None),
    ("quartic", {"poly_deg": 4}, None),
    ("full p window", {"window": {"ml": [0.094, 0.118], "mwpm": [0.094, 0.118]}}, None),
    ("inner p window", {"window": {"ml": [0.103, 0.115], "mwpm": [0.097, 0.109]}}, None),
    ("d = 5, 9, 13, 21, 31", {}, (5, 9, 13, 21, 31)),
    ("d = 7, 11, 17, 25", {}, (7, 11, 17, 25)),
    ("d >= 11", {}, (11, 13, 17, 21, 25, 31)),
)


def _variant_job(a: tuple) -> dict:
    cells, which, (name, change, ds), plan = a
    plan = {**plan, **change, "n_boot": 100}
    if ds is not None:
        cells = [c for c in cells if c.d in ds]
        plan["models"] = [[w, min(ds)] for w in (None, 0.7, 1.0, 1.5, 2.0, 3.0)]
    r = analyse_threshold(cells, which=which, plan=plan, seed=3)
    return {"decoder": which, "variant": name, **{k: r.get(k) for k in _HEADLINE}}


def robustness(report: dict, *, n_outer: int = 1000, workers: int = 1) -> dict:
    """Analysis variants on the stored counts + coverage at the fitted working point.

    The coverage truth is the fitted ``M1(w)`` surface itself, for each registered ``w``: it
    answers how often ``p_c +- 1.96 total`` would contain the truth if that model were right.
    Raises ``ValueError`` before any fit if the stored counts are impossible.
    """
    cells, plan = _cells(report["cells"]), report["plan"]
    for c in cells:
        _joint_counts(c)
    jobs = [(cells, w, v, plan) for w in ("ml", "mwpm") for v in _VARIANTS]
    with ProcessPoolExecutor(workers) as ex:
        variants = list(ex.map(_variant_job, jobs))
    coverage = []
    for which in ("ml", "mwpm"):
        lo, hi = plan["window"][which]
        use = [c for c in cells if lo - 1e-12 <= c.p <= hi + 1e-12]
        p, d = np.array([c.p for c in use]), np.array([float(c.d) for c in use])
        n = np.array([c.shots for c in use])
        k = np.array([c.ml_fail if which == "ml" else c.mwpm_fail for c in use])
        sig = np.array([_jeffreys_se(kk, nn) for kk, nn in zip(k, n, strict=True)])
        for w in (0.7, 1.0, 1.5, 2.0, 3.0):
            f = fit_scaling(p, d, k / n, sig, omega=w)
            r = coverage_study(
                p, d, n, f["fitted"], f["pc"], plan=plan, n_outer=n_outer, seed=77_000,
                workers=workers,
            )  # fmt: skip
            coverage.append({"decoder": which, "true_omega": w, "true_pc": f["pc"], **r})
    return {
        "tool": "adaptiverg_qec.planar_fss --robustness",
        "status": "post-hoc check, not registered; changes no headline number",
        "plan_fingerprint": report["plan_fingerprint"],
        "environment": _environment(),
        "variants": variants,
        "coverage_nominal_0.95": coverage,
    }


_HEADLINE = ("status", "pc", "pc_ci_stat", "pc_err_total", "nu", "nu_ci_stat", "nu_err_total")


def _engines_agree() -> bool:
    """Every sample gets the same failure weight (0, 1/2, 1) from both engines.

    Equal sums are not enough: two exchanged outcomes leave them unchanged.
    """
    for d in (3, 6, 9):
        code = planar_code(d)
        for p in (0.03, 0.109):
            for chunk in range(2):
                errors = _sample_errors(code, p, 7, chunk, 1000)
                if not np.array_equal(
                    ml_decode_fails_fermion(code, errors, p), ml_decode_fails(code, errors, p)
                ):
                    return False
    return True


def _main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--json",
        type=Path,
        help="output; default results/planar-fss-d31.json, or REPORT-ci.json / "
        "REPORT-robustness.json next to a stored REPORT",
    )
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--reanalyse", type=Path, help="recompute rows, fits and gates of a stored report"
    )
    mode.add_argument("--robustness", type=Path, help="post-hoc variants + coverage of a report")
    raw = list(argv) if argv is not None else sys.argv[1:]
    a = ap.parse_args(raw)
    source = a.reanalyse or a.robustness
    if a.json is None:
        a.json = Path("results/planar-fss-d31.json")
        if source is not None:
            a.json = source.with_name(f"{source.stem}-{'ci' if a.reanalyse else 'robustness'}.json")
    # samefile, not equal paths: a hard link is another path to the same file
    if source is not None and a.json.exists() and a.json.samefile(source):
        ap.error(f"--json would overwrite the source report {source}")
    a.json.parent.mkdir(parents=True, exist_ok=True)  # before hours of computation
    if a.robustness is not None:
        rep = json.loads(a.robustness.read_text(encoding="utf-8"))
        out = _json_safe(robustness(rep, workers=a.workers))
        a.json.write_text(json.dumps(out, indent=1, allow_nan=False) + "\n", encoding="utf-8")
        return 0
    if a.reanalyse is None:
        t0 = time.perf_counter()
        report = run_plan(workers=a.workers)
        report["wall_seconds_total"] = time.perf_counter() - t0
        report["command"] = "python -m adaptiverg_qec.planar_fss " + " ".join(raw)
        report = _json_safe(report)
        report["gates"] = reanalyse(report)
        out = report
    else:
        report = json.loads(a.reanalyse.read_text(encoding="utf-8"))
        out = {"source": str(a.reanalyse), "gates": reanalyse(report)}
    a.json.write_text(json.dumps(out, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    for w, r in report["analysis"].items():
        print(w, json.dumps({k: r.get(k) for k in (*_HEADLINE, "pc_sys")}))
    for name, ok in out["gates"].items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    return 0 if all(out["gates"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(_main())
