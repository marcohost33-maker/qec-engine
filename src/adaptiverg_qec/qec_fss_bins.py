"""Distance-bin FSS diagnostics: d-dependent threshold estimates and their paired trend.

Why this module exists
----------------------
A leading-order FSS collapse ``p_L = f((p - p_th) d^{1/nu})`` has no correction-to-scaling
term.  Its bootstrap CI measures sampling noise only.  If small distances are not yet
asymptotic, the fitted ``p_th`` moves when the smallest distance is dropped, and the
all-distance CI is not a total-uncertainty interval.

``qec_fss.fss_systematics`` already tests ONE such step (drop the smallest distance).  With
five or more distances that is too coarse: the estimates form a sequence in the minimum
distance.  This module computes that sequence and tests its trend.

* ``distance_bin_sequence``: refit on ``d >= d_min`` for every ``d_min`` that leaves at least
  ``min_distances`` distances.  The bins are nested, so their estimates are correlated; the
  trend ``p_th(last bin) - p_th(first bin)`` is therefore bootstrapped PAIRED (all bins refit
  on the same parametric resample ``k* ~ Bin(n, k/n)``).  Only a trend whose CI excludes 0 is
  a demonstrated drift.  Fitting bins of growing distance instead of an explicit correction
  term follows Xiao, Srivastava, Granath (arXiv:2401.04008).
* ``leave_one_distance_out``: jackknife over distances; the half-range of the point estimates
  is a second, model-free spread (used as the quoted uncertainty in arXiv:2609.40279).

Scope: diagnostics on (d, p, k, n) cells.  Nothing here extrapolates to d -> infinity; a
significant trend says the leading-order interval is too narrow, not what the limit is.

``python -m adaptiverg_qec.qec_fss_bins`` applies both to the committed evidence of the
exact planar ML decoder / MWPM (``results/planar-ml-threshold.json``) and of the
pre-registered phenomenological sweep (``results/qec-sweep-fss.json``) and writes a gate log.
It reads committed counts; it does not re-run any simulation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .qec_decoder_ab import _alpha, _count
from .qec_fss import (
    Cell,
    _arrays,
    _bounds_and_starts,
    _percentile_ci,
    _refit,
    _sigma,
    drifted_repetition_dataset,
    fss_bootstrap,
    fss_fit,
    fss_systematics,
    no_drift_verdict,
    repetition_fss_dataset,
)
from .rbim_fss import _json_safe, point_in_interval

__all__ = [
    "build_evidence",
    "distance_bin_sequence",
    "leave_one_distance_out",
    "load_planar_cells",
    "load_sweep_cells",
]

# A bin whose bootstrap refits fail more often than this is not a determined estimate.
MIN_FIT_SUCCESS = 0.95


def _finite_fit(fit: dict) -> bool:
    return bool(
        fit["status"] == "estimated" and math.isfinite(fit["p_th"]) and math.isfinite(fit["nu"])
    )


def distance_bin_sequence(
    cells: Sequence[Cell],
    *,
    n_boot: int = 200,
    seed: int = 0,
    alpha: float = 0.05,
    min_distances: int = 3,
) -> dict:
    """Threshold estimates on ``d >= d_min`` and the paired trend between first and last bin.

    ``trend["determined"]`` is False when either end bin has no usable point fit or too few
    successful bootstrap refits; an undetermined trend is never reported as "not significant".
    """
    n_boot = _count("n_boot", n_boot)
    if n_boot < 50:
        raise ValueError(f"n_boot must be >= 50, got {n_boot}")
    seed = _count("seed", seed)
    a = _alpha(alpha)
    min_distances = _count("min_distances", min_distances)
    if min_distances < 2:
        raise ValueError(f"min_distances must be >= 2, got {min_distances}")
    cells = list(cells)
    d, p, k, n = _arrays(cells)
    ds = sorted({int(x) for x in d})
    if len(ds) < min_distances + 1:
        raise ValueError(
            f"need at least {min_distances + 1} distinct distances for two bins of "
            f">= {min_distances} distances, got {len(ds)}"
        )
    d_mins = ds[: len(ds) - min_distances + 1]
    masks = [d >= dm for dm in d_mins]

    points = []
    for mask in masks:
        fit = fss_fit([c for c, m in zip(cells, mask, strict=True) if m])
        points.append(fit)

    rng = np.random.Generator(np.random.Philox(seed))
    ph = k / n
    p_th_s = np.full((len(masks), n_boot), np.nan)
    nu_s = np.full((len(masks), n_boot), np.nan)
    bounds = [_bounds_and_starts(p[mask])[0] for mask in masks]
    for b in range(n_boot):
        kb = rng.binomial(n.astype(np.int64), ph).astype(float)
        yb, wb = kb / n, 1.0 / _sigma(kb, n)
        for i, mask in enumerate(masks):
            if not _finite_fit(points[i]):
                continue
            warm = [(points[i]["p_th"], points[i]["nu"])]
            res = _refit(d[mask], p[mask], yb[mask], wb[mask], warm, bounds[i])
            if res is not None:
                p_th_s[i, b], nu_s[i, b] = res.x

    bins = []
    for i, dm in enumerate(d_mins):
        fit = points[i]
        success = float(np.mean(np.isfinite(p_th_s[i])))
        p_ci, nu_ci = _percentile_ci(p_th_s[i], a), _percentile_ci(nu_s[i], a)
        bins.append(
            {
                "d_min": dm,
                "distances": [x for x in ds if x >= dm],
                "n_cells": int(masks[i].sum()),
                "p_th": fit["p_th"] if _finite_fit(fit) else None,
                "p_th_ci": p_ci,
                "nu": fit["nu"] if _finite_fit(fit) else None,
                "nu_ci": nu_ci,
                "chi2_per_dof": fit["chi2_per_dof"],
                "chi2_p_value": fit["chi2_p_value"],
                "p_th_in_window": fit["p_th_in_window"],
                "at_parameter_bound": fit["at_parameter_bound"],
                "fit_success_fraction": success,
                "determined": bool(
                    _finite_fit(fit)
                    and success >= MIN_FIT_SUCCESS
                    and point_in_interval(fit["p_th"], *p_ci)
                    and point_in_interval(fit["nu"], *nu_ci)
                ),
            }
        )

    first, last = bins[0], bins[-1]
    determined = bool(first["determined"] and last["determined"])
    trend: dict = {
        "from_d_min": first["d_min"],
        "to_d_min": last["d_min"],
        "determined": determined,
    }
    if determined:
        paired = p_th_s[-1] - p_th_s[0]
        ci = _percentile_ci(paired, a)
        trend.update(
            {
                "delta": last["p_th"] - first["p_th"],
                "ci": ci,
                "paired_fraction": float(np.mean(np.isfinite(paired))),
                "significant": bool(ci is not None and (ci[0] > 0.0 or ci[1] < 0.0)),
            }
        )
    else:
        trend.update({"delta": None, "ci": None, "paired_fraction": 0.0, "significant": None})

    seq = [b["p_th"] for b in bins]
    if all(x is not None for x in seq):
        steps = [y - x for x, y in zip(seq, seq[1:], strict=False)]
        if all(s > 0.0 for s in steps):
            monotone = "increasing"
        elif all(s < 0.0 for s in steps):
            monotone = "decreasing"
        else:
            monotone = "none"
    else:
        monotone = "undetermined"

    return {
        "bins": bins,
        "trend": trend,
        "monotone_point_estimates": monotone,
        "n_boot": n_boot,
        "seed": seed,
        "alpha": a,
        "min_distances": min_distances,
        "method": (
            "leading-order fit on d >= d_min for each d_min; all bins refit on the same "
            "parametric resample k* ~ Binomial(n, k/n); trend = paired difference last - first"
        ),
    }


def leave_one_distance_out(cells: Sequence[Cell]) -> dict:
    """Jackknife over distances: point fit without each distance, half-range of ``p_th``."""
    cells = list(cells)
    ds = sorted({c.d for c in cells})
    if len(ds) < 3:
        raise ValueError(f"leave-one-distance-out needs >= 3 distances, got {len(ds)}")
    fits = []
    for left_out in ds:
        fit = fss_fit([c for c in cells if c.d != left_out])
        ok = _finite_fit(fit)
        fits.append(
            {
                "left_out_d": left_out,
                "p_th": fit["p_th"] if ok else None,
                "nu": fit["nu"] if ok else None,
                "chi2_p_value": fit["chi2_p_value"],
            }
        )
    vals = [f["p_th"] for f in fits if f["p_th"] is not None]
    complete = len(vals) == len(fits)
    return {
        "fits": fits,
        "complete": complete,
        # An incomplete jackknife understates the spread; report no number rather than a small one.
        # That includes the ends: these are point fits without a bootstrap, and one failure event
        # can leave a single subset whose point fit looks regular while its refits are refused.
        "p_th_min": min(vals) if complete else None,
        "p_th_max": max(vals) if complete else None,
        "half_range": (max(vals) - min(vals)) / 2.0 if complete else None,
    }


# =============================================================================
# Committed evidence -> cells
# =============================================================================


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _integer_count(value, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{what} must be a number, got {type(value).__name__}")
    if not math.isfinite(value) or float(value) != int(value):
        raise ValueError(f"{what} must be an integer count, got {value!r}")
    return int(value)


def load_planar_cells(path: Path) -> dict[str, list[Cell]]:
    """ML and MWPM cells from ``planar_ml`` evidence.

    ``planar_ml`` counts an exact ML tie as half a failure.  A half-integer count is not a
    binomial count, so this loader refuses any cell with ties instead of rounding.
    """
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    out: dict[str, list[Cell]] = {"ml": [], "mwpm": []}
    for c in doc["cells"]:
        if c.get("ml_ties", 0) != 0:
            raise ValueError(
                f"cell d={c['d']} p={c['p']} has {c['ml_ties']} ML ties; binomial cell model "
                "does not apply"
            )
        shots = _integer_count(c["shots"], "shots")
        out["ml"].append(Cell(c["d"], c["p"], _integer_count(c["ml_fail"], "ml_fail"), shots))
        if c.get("mwpm_fail") is not None:
            out["mwpm"].append(
                Cell(c["d"], c["p"], _integer_count(c["mwpm_fail"], "mwpm_fail"), shots)
            )
    return out


def load_sweep_cells(path: Path) -> list[Cell]:
    """Cells of the pre-registered sweep (``qec_sweep`` evidence)."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Cell(r["d"], r["p"], r["k"], r["n"]) for r in doc["sweep"]["rows"]]


# =============================================================================
# Gate log
# =============================================================================

# Oracle grid: one distance more than qec_sweep's F6/F7 grid, so that three bins exist.
_ORACLE_DS = (9, 15, 21, 27, 33)
_ORACLE_PS = tuple(float(x) for x in np.linspace(0.47, 0.53, 7))
_ORACLE_SHOTS = 50_000
_DRIFT_C = 0.3

_ANCHOR_ML = 0.10919  # Hasenbusch et al., PRE 77, 051115 (2008): 1 - 0.89081(7)


def _covers(ci, value: float) -> bool:
    return bool(ci is not None and ci[0] <= value <= ci[1])


def _dataset_block(cells: list[Cell], *, n_boot: int, seed: int) -> dict:
    """Distance bins, jackknife and the one-step shifts of ``fss_systematics`` (drop smallest /
    largest distance, inner p window) with its conservative combined half-width."""
    bins = distance_bin_sequence(cells, n_boot=n_boot, seed=seed)
    stat = fss_bootstrap(cells, n_boot=n_boot, seed=seed + 1000)
    stat_ci = stat["p_th_ci"] or (math.nan, math.nan)  # undetermined: no half-width, no crash
    shifts = fss_systematics(cells, n_boot=n_boot, seed=seed + 2000, stat_ci=stat_ci)
    significant = sorted(
        name for name, sh in shifts["shifts"].items() if sh is not None and sh["significant"]
    )
    if bins["trend"]["significant"]:
        significant.append("distance_bin_trend")
    return {
        "distance_bins": bins,
        "leave_one_distance_out": leave_one_distance_out(cells),
        "one_step_shifts": {
            "shifts": shifts["shifts"],
            "undetermined_shifts": shifts["undetermined_shifts"],
            "no_drift_verdict": no_drift_verdict(shifts),
            "stat_half_width": shifts["stat_half_width"],
            "combined_half_width": shifts["combined_half_width"],
        },
        "significant_systematics": significant,
    }


def _analysis_valid(block: dict) -> bool:
    bins = block["distance_bins"]
    return bool(
        bins["trend"]["determined"]
        and all(b["determined"] and b["p_th_in_window"] for b in bins["bins"])
        and block["leave_one_distance_out"]["complete"]
    )


def build_evidence(
    planar_path: Path,
    sweep_path: Path,
    *,
    n_boot: int = 1000,
) -> dict:
    gates: list[dict] = []

    def gate(gid: str, name: str, passed: bool, detail: dict) -> None:
        gates.append({"id": gid, "name": name, "status": "PASS" if passed else "FAIL", **detail})

    # ---- B1 drift-free oracle: exact p_th = 1/2 at every distance ------------------
    clean_runs = []
    for dseed in (21, 22, 23):
        seq = distance_bin_sequence(
            repetition_fss_dataset(_ORACLE_DS, _ORACLE_PS, _ORACLE_SHOTS, dseed),
            n_boot=n_boot,
            seed=100 + dseed,
        )
        clean_runs.append({"dataset_seed": dseed, **seq})
    n_false = sum(bool(r["trend"]["significant"]) for r in clean_runs)
    gate(
        "B1",
        "drift-free repetition oracle (exact p_th = 1/2): trend determined on 3/3 datasets, "
        "at most 1 of 3 flagged at the 5 % level, largest-distance bin CI covers 1/2 on >= 2/3",
        all(r["trend"]["determined"] for r in clean_runs)
        and n_false <= 1
        and sum(_covers(r["bins"][-1]["p_th_ci"], 0.5) for r in clean_runs) >= 2,
        {"runs": clean_runs, "false_alarms": n_false},
    )

    # ---- B2 known drift: curves shifted by c/d ------------------------------------
    # Curve d passes 1/2 at p = 1/2 + c/d with slope ~ sqrt(d).  Two such lines cross at
    # p = 1/2 - c/sqrt(d1 d2): BELOW 1/2, rising toward 1/2 as the distances grow.  The
    # leading-order estimate must therefore INCREASE with d_min (positive trend).
    drift_runs = []
    for dseed in (21, 22, 23):
        seq = distance_bin_sequence(
            drifted_repetition_dataset(_ORACLE_DS, _ORACLE_PS, _ORACLE_SHOTS, dseed, c=_DRIFT_C),
            n_boot=n_boot,
            seed=200 + dseed,
        )
        drift_runs.append({"dataset_seed": dseed, **seq})
    gate(
        "B2",
        f"known finite-size drift (curves shifted by c/d, c={_DRIFT_C}): trend significant and "
        "positive (crossings at 1/2 - c/sqrt(d1 d2) rise toward 1/2 with d_min) on 3/3 datasets",
        all(
            r["trend"]["determined"] and r["trend"]["significant"] and r["trend"]["delta"] > 0.0
            for r in drift_runs
        ),
        {"c": _DRIFT_C, "runs": drift_runs},
    )

    # ---- B3 two code paths on the same counts --------------------------------------
    planar_path, sweep_path = Path(planar_path), Path(sweep_path)
    planar_doc = json.loads(planar_path.read_text(encoding="utf-8"))
    planar = load_planar_cells(planar_path)
    cross = {}
    for key in ("ml", "mwpm"):
        own = fss_fit(planar[key])
        committed = planar_doc[key]["collapse"]
        cross[key] = {
            "qec_fss_quadratic_p_th": own["p_th"],
            "planar_ml_collapse_pc": committed["pc"],
            "planar_ml_poly_deg": committed["poly_deg"],
            "abs_diff": abs(own["p_th"] - committed["pc"]),
            "planar_ml_boot_se": committed["pc_boot_se"],
        }
    gate(
        "B3",
        "independent fit code (qec_fss, quadratic, variable projection) reproduces the committed "
        "planar_ml collapse p_c (cubic) within one bootstrap SE, for ML and MWPM",
        all(v["abs_diff"] <= v["planar_ml_boot_se"] for v in cross.values()),
        {"cross_check": cross},
    )

    # ---- B4 planar ML / MWPM: d-dependent estimates --------------------------------
    blocks = {
        "planar_ml": _dataset_block(planar["ml"], n_boot=n_boot, seed=301),
        "planar_mwpm": _dataset_block(planar["mwpm"], n_boot=n_boot, seed=302),
    }
    gate(
        "B4",
        "planar ML and MWPM: every distance bin determined (identifiable, in window, bootstrap "
        f"refit success >= {MIN_FIT_SUCCESS}), jackknife complete; the trend itself is a finding",
        all(_analysis_valid(b) for b in blocks.values()),
        {
            name: {
                "trend": b["distance_bins"]["trend"],
                "monotone_point_estimates": b["distance_bins"]["monotone_point_estimates"],
                "leave_one_distance_out_half_range": b["leave_one_distance_out"]["half_range"],
                "significant_systematics": b["significant_systematics"],
            }
            for name, b in blocks.items()
        },
    )

    # ---- B5 literature anchor vs. the bins (post-hoc, declared after the point fits) -
    ml_bins = blocks["planar_ml"]["distance_bins"]["bins"]
    anchor = {
        "anchor": _ANCHOR_ML,
        "in_all_distance_ci": _covers(ml_bins[0]["p_th_ci"], _ANCHOR_ML),
        "in_largest_bin_ci": _covers(ml_bins[-1]["p_th_ci"], _ANCHOR_ML),
        "by_bin": [
            {"d_min": b["d_min"], "p_th": b["p_th"], "p_th_ci": b["p_th_ci"]} for b in ml_bins
        ],
    }
    gate(
        "B5",
        "planar ML: literature p_c = 0.10919 lies in the 95 % CI of the largest-distance bin "
        "(post-hoc consistency check; whether the all-distance CI covers it is reported)",
        anchor["in_largest_bin_ci"],
        anchor,
    )

    # ---- B6 pre-registered sweep (increment 3.4) -----------------------------------
    sweep_doc = json.loads(sweep_path.read_text(encoding="utf-8"))
    sweep_cells = load_sweep_cells(sweep_path)
    blocks["phenomenological_sweep"] = _dataset_block(sweep_cells, n_boot=n_boot, seed=303)
    quoted_hw = float(sweep_doc["sweep"]["systematics"]["combined_half_width"])
    loo = blocks["phenomenological_sweep"]["leave_one_distance_out"]
    sw_trend = blocks["phenomenological_sweep"]["distance_bins"]["trend"]
    gate(
        "B6",
        "increment-3.4 sweep: jackknife half-range <= committed combined half-width and no "
        "significant distance-bin trend (the quoted uncertainty already covers the spread)",
        _analysis_valid(blocks["phenomenological_sweep"])
        and loo["half_range"] <= quoted_hw
        and sw_trend["significant"] is False,
        {
            "leave_one_distance_out_half_range": loo["half_range"],
            "committed_combined_half_width": quoted_hw,
            "trend": sw_trend,
        },
    )

    ml = blocks["planar_ml"]
    return {
        "tool": "adaptiverg_qec.qec_fss_bins.build_evidence",
        "inputs": {
            "planar_ml": {"path": planar_path.as_posix(), "sha256": _sha256(planar_path)},
            "sweep": {"path": sweep_path.as_posix(), "sha256": _sha256(sweep_path)},
        },
        "n_boot": n_boot,
        "gates": gates,
        "datasets": blocks,
        "summary": {
            "planar_ml_all_distance_p_th": ml_bins[0]["p_th"],
            "planar_ml_all_distance_ci": ml_bins[0]["p_th_ci"],
            "planar_ml_largest_bin_p_th": ml_bins[-1]["p_th"],
            "planar_ml_largest_bin_ci": ml_bins[-1]["p_th_ci"],
            "planar_ml_distance_trend": ml["distance_bins"]["trend"],
            "planar_ml_significant_systematics": ml["significant_systematics"],
            "planar_ml_combined_half_width": ml["one_step_shifts"]["combined_half_width"],
            "anchor_in_all_distance_ci": anchor["in_all_distance_ci"],
            "anchor_in_largest_bin_ci": anchor["in_largest_bin_ci"],
            "reading": (
                "the all-distance CI is a statistical interval of the leading-order fit; any "
                "entry in significant_systematics means it is not a total-uncertainty interval"
            ),
        },
        "claim_ceiling": (
            "diagnostic on committed counts; d-dependent leading-order estimates for the "
            "distances simulated; no correction-to-scaling fit, no d -> infinity extrapolation"
        ),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--planar", type=Path, default=Path("results/planar-ml-threshold.json"))
    ap.add_argument("--sweep", type=Path, default=Path("results/qec-sweep-fss.json"))
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args(argv)
    t0 = time.time()
    ev = build_evidence(args.planar, args.sweep, n_boot=args.n_boot)
    ev["wallclock_s"] = round(time.time() - t0, 1)
    for g in ev["gates"]:
        print(f"[{g['status']}] {g['id']} {g['name']}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(_json_safe(ev), indent=2, allow_nan=False)  # refused threshold -> null
        args.json.write_text(text + "\n", encoding="utf-8")
    return 0 if all(g["status"] == "PASS" for g in ev["gates"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
