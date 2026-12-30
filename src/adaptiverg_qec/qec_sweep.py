"""Inkrement 3.4: vorregistrierte p x d-Sweep-Engine + Bootstrap-FSS (phenomenological).

Gate-Log:  python -m adaptiverg_qec.qec_sweep --json results/qec-sweep-fss.json

WARUM EIN EIGENER PLAN-VERTRAG
``QECExperimentManifestV2`` beschreibt EINE Noise-Zeile ueber mehrere Distanzen. Ein
Threshold-Schaetzer braucht ein GITTER, und das Gitter muss VOR dem Lauf feststehen:
sonst kann man p-Punkte, Distanzen oder Shots nachtraeglich so waehlen, dass die Kreuzung
dort liegt, wo man sie haben will. ``SweepPlan`` friert deshalb Gitter, Shot-Budget
(fixed shots, KEIN datenabhaengiges Stoppen), FSS-Modell, Bootstrap-Groesse und Seed
ein; sein SHA-256-Fingerprint steht im Ergebnis und ``verify_result`` prueft, dass die
Zellen genau dieses Gitter abdecken.

NOISE-KONVENTION (die Falle, die dieser Vertrag schliesst)
Die Literatur-Schwelle ~2.9 % fuer MWPM unter phenomenological noise (Wang, Harrington &
Preskill 2003, doi:10.1016/S0003-4916(02)00019-2; zitiert u.a. in Bonilla Ataides et al.,
The XZZX surface code, Nat. Commun. 12:2172 (2021)) gilt fuer UNABHAENGIGE Bit-Flips mit
Wahrscheinlichkeit p je Daten-Qubit und Runde plus Messfehler q = p. Stims
``before_round_data_depolarization=p`` ist dagegen DEPOLARIZE1(p): X, Y, Z je p/3, also
X-Marginale 2p/3. Wer Stim-Depolarisierung mit 2.9 % vergleicht, vergleicht zwei
verschiedene Kanaele (eine oeffentliche Stim-Reproduktion landet so bei ~3.9 %).

``noise_model="phenomenological-bitflip"`` ersetzt deshalb jede DEPOLARIZE1(p)-Instruktion
des Stim-Memory-Circuits durch X_ERROR(p) (rekursiv, auch in REPEAT-Bloecken) und laesst
den Messfehler X_ERROR(p) vor jeder Messung stehen -- das ist der WHP-Kanal. Abweichung
zum WHP-Modell, offen benannt: Stim flippt auch die FINALE Daten-Messung mit p (WHP:
letzte Runde perfekt); das ist eine zusaetzliche Datenfehler-Schicht am Zeitrand und eine
Finite-Size-, keine Kanal-Abweichung.

``noise_model="stim-depolarizing"`` ist der bisherige Stim-Kanal, nur als Gegenkontrolle.

ZELL-IDENTITAET: jede (d, p)-Zelle zieht ihren Seed per SHA-256 aus dem kompletten Plan
plus (d, p); kein geteilter Strom, kein stilles CRN -> Zellen unabhaengig -> der
Zell-Bootstrap in ``qec_fss`` ist gueltig.

CLAIM CEILING: FSS-gestuetzte bounded simulation (Claim-Tier "FSS-supported simulation"
aus docs/SOTA_QEC_2026_NEXT.md) fuer DIESEN Kanal, Rotated-Surface-Memory, rounds = d,
PyMatching-MWPM. Endliche Distanzen (d <= 11): kein L->oo-Beweis, keine Latenz, keine
Hardware-Aussage, keine Uebertragung auf andere Noise-Konventionen.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from . import __version__
from .qec_decoder_ab import clopper_pearson
from .qec_fss import (
    Cell,
    drifted_repetition_dataset,
    exact_coverage,
    fss_bootstrap,
    fss_fit,
    fss_systematics,
    intervals,
    jeffreys_interval,
    no_drift_verdict,
    repetition_fit_target,
    repetition_fss_dataset,
    repetition_nu_oracle,
    wald_interval,
    wilson_interval,
)
from .qec_fss_bins import _covers
from .qec_manifest_v2 import _require_exact_keys
from .rbim_fss import _json_safe

SWEEP_PLAN_SCHEMA = "adaptiverg_qec.qec_sweep_plan/v1"
NOISE_MODELS = ("phenomenological-bitflip", "stim-depolarizing")
PHENOM_MWPM_THRESHOLD_LITERATURE = 0.029  # WHP 2003, MWPM, X-flip p == meas-flip q.
PHENOM_OPTIMAL_THRESHOLD_LITERATURE = 0.033  # RPGM/Nishimori (Ohno et al. 2004), NICHT MWPM.


def _int(name: str, v, lo: int) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or int(v) < lo:
        raise ValueError(f"{name} must be an int >= {lo}, got {v!r}")
    return int(v)


@dataclass(frozen=True)
class SweepPlan:
    """Vorregistrierter Threshold-Sweep. Alles Laufbestimmende steht hier."""

    schema: str = SWEEP_PLAN_SCHEMA
    code_family: str = "surface_code:rotated_memory"
    memory_basis: str = "z"
    noise_model: str = "phenomenological-bitflip"
    distances: tuple[int, ...] = (5, 7, 9, 11)
    p_grid: tuple[float, ...] = (0.024, 0.026, 0.028, 0.030, 0.032, 0.034)
    rounds_policy: str = "distance"
    shots_per_cell: int = 50_000
    stopping_rule: str = "fixed-shots"
    decoder: str = "pymatching-mwpm-dem"
    base_seed: int = 20261103
    seed_policy: str = "sweep-plan-sha256-v1"
    fss_model: str = "whp-quadratic-v1"
    n_boot: int = 400
    alpha: float = 0.05

    def __post_init__(self) -> None:
        if self.schema != SWEEP_PLAN_SCHEMA:
            raise ValueError(f"plan schema mismatch: {self.schema!r}")
        if self.code_family != "surface_code:rotated_memory":
            raise ValueError(f"unsupported code_family {self.code_family!r}")
        if self.memory_basis not in {"x", "z"}:
            raise ValueError("memory_basis must be 'x' or 'z'")
        if self.noise_model not in NOISE_MODELS:
            raise ValueError(f"noise_model must be one of {NOISE_MODELS}")
        ds = tuple(self.distances)
        if len(ds) < 2 or tuple(sorted(set(ds))) != ds:
            raise ValueError("distances: >= 2, unique, strictly increasing")
        for d in ds:
            if isinstance(d, bool) or not isinstance(d, int) or d < 3 or d % 2 == 0:
                raise ValueError(f"distances must be odd ints >= 3, got {ds}")
        object.__setattr__(self, "distances", ds)
        ps = tuple(self.p_grid)
        if len(ps) < 3:
            raise ValueError("p_grid needs >= 3 points")
        for p in ps:
            if isinstance(p, bool) or not isinstance(p, (int, float)):
                raise TypeError("p_grid entries must be real")
            if not math.isfinite(p) or not 0.0 < p < 0.5:
                raise ValueError(f"p_grid entries must be in (0, 0.5), got {p}")
        ps = tuple(float(p) for p in ps)
        if tuple(sorted(set(ps))) != ps:
            raise ValueError("p_grid must be unique and strictly increasing")
        object.__setattr__(self, "p_grid", ps)
        if len(ds) * len(ps) < 6:
            raise ValueError("grid needs >= 6 cells for a 5-parameter FSS fit")
        if self.rounds_policy != "distance":
            raise ValueError("rounds_policy must be 'distance' (rounds = d)")
        _int("shots_per_cell", self.shots_per_cell, 1)
        if self.stopping_rule != "fixed-shots":
            raise ValueError("only the pre-registered 'fixed-shots' rule is supported")
        if self.decoder != "pymatching-mwpm-dem":
            raise ValueError(f"unsupported decoder {self.decoder!r}")
        _int("base_seed", self.base_seed, 0)
        if self.seed_policy != "sweep-plan-sha256-v1":
            raise ValueError(f"unsupported seed_policy {self.seed_policy!r}")
        if self.fss_model != "whp-quadratic-v1":
            raise ValueError(f"unsupported fss_model {self.fss_model!r}")
        _int("n_boot", self.n_boot, 50)
        if isinstance(self.alpha, bool) or not 0.0 < float(self.alpha) < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        object.__setattr__(self, "alpha", float(self.alpha))

    def to_dict(self) -> dict[str, Any]:
        d = {f.name: getattr(self, f.name) for f in fields(self)}
        d["distances"] = list(self.distances)
        d["p_grid"] = list(self.p_grid)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SweepPlan:
        if not isinstance(data, dict):
            raise TypeError("sweep plan must be a JSON object")
        _require_exact_keys("sweep plan", data, set(cls.__dataclass_fields__))
        clean = dict(data)
        clean["distances"] = tuple(clean["distances"])
        clean["p_grid"] = tuple(clean["p_grid"])
        return cls(**clean)

    def _canonical(self, extra: dict | None = None) -> bytes:
        payload: dict[str, Any] = {"plan": self.to_dict()}
        if extra is not None:
            payload.update(extra)
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()

    def fingerprint(self) -> str:
        return hashlib.sha256(self._canonical()).hexdigest()

    def stream_seed(self, stream: str) -> int:
        """Domain-getrennter Seed fuer Auswertungs-Stroeme (kein recycelter Zell-Seed)."""
        if stream not in {"fss-bootstrap", "fss-systematics"}:
            raise ValueError(f"unknown analysis stream {stream!r}")
        digest = hashlib.sha256(self._canonical({"stream": stream})).digest()
        return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)

    def bootstrap_seed(self) -> int:
        return self.stream_seed("fss-bootstrap")

    def cell_seed(self, d: int, p: float) -> int:
        if d not in self.distances or float(p) not in self.p_grid:
            raise ValueError(f"cell (d={d}, p={p}) is not in the registered grid")
        digest = hashlib.sha256(self._canonical({"cell": [int(d), float(p)]})).digest()
        return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


# =============================================================================
# Stim-Pfad (braucht [surface])
# =============================================================================


def _require():
    from . import surface_decoder as sd

    sd._require_surface()
    return sd.stim, sd.pymatching


# Der Flip, gegen den ein Memory-Experiment schuetzt: Z-Memory (logisches Z gemessen)
# wird nur von X-Komponenten gestoert, X-Memory nur von Z-Komponenten. Ein reiner
# X-Flip-Kanal auf einem X-Memory waere physikalisch LEER (nur Messfehler wirken) --
# genau dieser Fehler stand in der ersten Fassung (Review 2026-11-04).
_FLIP_GATE = {"z": "X_ERROR", "x": "Z_ERROR"}


def _depol_to_flip(circuit, stim, gate: str):
    out = stim.Circuit()
    for inst in circuit:
        if isinstance(inst, stim.CircuitRepeatBlock):
            out.append(
                stim.CircuitRepeatBlock(
                    inst.repeat_count, _depol_to_flip(inst.body_copy(), stim, gate)
                )
            )
        elif inst.name == "DEPOLARIZE1":
            args = inst.gate_args_copy()
            out.append(stim.CircuitInstruction(gate, inst.targets_copy(), args))
        else:
            out.append(inst)
    return out


def build_circuit(
    noise_model: str, memory_basis: str, d: int, p: float, *, p_meas: float | None = None
):
    """Rotated-Surface-Memory, rounds = d, Datenfehler p, Messfehler p_meas (Default p).

    ``phenomenological-bitflip`` setzt den Datenfehler basis-dual: X_ERROR(p) fuer das
    Z-Memory, Z_ERROR(p) fuer das X-Memory (Stim setzt den Messflip ohnehin passend:
    X_ERROR vor MR/M, Z_ERROR vor MX).
    """
    stim, _ = _require()
    if noise_model not in NOISE_MODELS:
        raise ValueError(f"noise_model must be one of {NOISE_MODELS}")
    if memory_basis not in _FLIP_GATE:
        raise ValueError(f"memory_basis must be 'x' or 'z', got {memory_basis!r}")
    c = stim.Circuit.generated(
        f"surface_code:rotated_memory_{memory_basis}",
        distance=int(d),
        rounds=int(d),
        before_round_data_depolarization=float(p),
        before_measure_flip_probability=float(p if p_meas is None else p_meas),
    )
    if noise_model == "phenomenological-bitflip":
        c = _depol_to_flip(c, stim, _FLIP_GATE[memory_basis])
        if "DEPOLARIZE" in str(c):  # fail-closed: Konvertierung muss vollstaendig sein
            raise RuntimeError("depolarizing noise survived the bit-flip conversion")
    return c


def decode_cell(
    noise_model: str,
    memory_basis: str,
    d: int,
    p: float,
    shots: int,
    seed: int,
    *,
    p_meas: float | None = None,
) -> int:
    """Ein Sampler-Aufruf, PyMatching-MWPM auf dem graphlike DEM. Gibt k (Fehler) zurueck."""
    circuit = build_circuit(noise_model, memory_basis, d, p, p_meas=p_meas)
    return _decode_circuit(circuit, shots, seed)


def _decode_circuit(circuit, shots: int, seed: int) -> int:
    _, pymatching = _require()
    dem = circuit.detector_error_model(decompose_errors=True)
    matching = pymatching.Matching.from_detector_error_model(dem)
    sampler = circuit.compile_detector_sampler(seed=int(seed))
    det, obs = sampler.sample(int(shots), separate_observables=True)
    failures = np.any(matching.decode_batch(det) != obs, axis=1)
    return int(failures.sum())


def run_sweep(plan: SweepPlan) -> dict:
    """Fuehre den Plan aus (fixed shots), dann Bootstrap-FSS. Keine Datenabhaengigkeit."""
    if not isinstance(plan, SweepPlan):
        raise TypeError("plan must be a SweepPlan")
    stim, pymatching = _require()
    from . import surface_decoder as sd

    t0 = time.time()
    rows = []
    for d in plan.distances:
        for p in plan.p_grid:
            seed = plan.cell_seed(d, p)
            k = decode_cell(plan.noise_model, plan.memory_basis, d, p, plan.shots_per_cell, seed)
            n = plan.shots_per_cell
            rows.append(
                {
                    "d": d,
                    "rounds": d,
                    "p": p,
                    "seed": seed,
                    "k": k,
                    "n": n,
                    "p_logical": k / n,
                    "intervals": intervals(k, n, plan.alpha),
                }
            )
    cells = [Cell(r["d"], r["p"], r["k"], r["n"]) for r in rows]
    fss = fss_bootstrap(
        cells,
        n_boot=plan.n_boot,
        seed=plan.bootstrap_seed(),
        alpha=plan.alpha,
    )
    # Post-hoc-Robustheit (nach der Primaerschaetzung deklariert, aendert sie nicht).
    systematics = fss_systematics(
        cells,
        n_boot=max(50, plan.n_boot // 2),
        seed=plan.stream_seed("fss-systematics"),
        alpha=plan.alpha,
        stat_ci=fss["p_th_ci"] or (math.nan, math.nan),  # unbestimmt: keine Halbbreite
    )
    return {
        "tool": "adaptiverg_qec.qec_sweep.run_sweep",
        "plan": plan.to_dict(),
        "plan_fingerprint": plan.fingerprint(),
        "stim_version": stim.__version__,
        "pymatching_version": pymatching.__version__,
        "runtime_environment": {
            "package_version": __version__,
            "distribution_version": sd._distribution_version(),
            "git_sha": sd._git_sha(),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "reproducibility_tier": "SEEDED_SAME_STIM_VERSION_AND_ARCHITECTURE",
        "rows": rows,
        "fss": fss,
        "systematics": systematics,
        "wallclock_s": round(time.time() - t0, 2),
    }


def rows_hash(rows: list[dict]) -> str:
    """Nur Ergebnisfelder (d, p, k, n) -- Seeds aendern sich mit base_seed immer."""
    blob = json.dumps([(r["d"], r["p"], r["k"], r["n"]) for r in rows], separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


# Fingerprint des Standardplans ``SweepPlan()`` (Inkrement 3.4), HIER festgehalten und nicht
# nur in der Ergebnisdatei: ein Fingerprint, der allein neben dem Plan im selben JSON steht,
# laesst sich zusammen mit dem Plan neu berechnen (Review 2026-12-02: nachtraeglich gekuerztes
# Gitter mit neu berechnetem Fingerprint wurde akzeptiert). Gepinnt in tests/test_qec_sweep.py.
REGISTERED_PLAN_FINGERPRINT = "babf51d36adf057c1ddcd0d15b8b4fdedbf14b8bbe16294b292d10ebef9056da"


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def verify_result(
    result: dict,
    *,
    registered_fingerprint: str | None = None,
    require_fss: bool = False,
) -> list[str]:
    """Fail-closed-Pruefung eines Sweep-Ergebnisses. Leere Liste = konsistent.

    Was geprueft wird: Plan rekonstruierbar, Fingerprint passt zum Plan, Zellmenge ==
    Gitter, Shot-Zahl, Plan-Seeds, Zeilentypen, k in [0, n], abgeleitete Zeilenfelder
    (``p_logical``, ``intervals``), und der GESAMTE FSS-Block: Analyse-Seed, n_boot und
    alpha aus dem Plan, Punktschaetzung, chi^2, dof und die Bootstrap-CIs werden aus den
    Zeilen neu gerechnet (der Bootstrap ist aus Zeilen + Plan deterministisch).

    Ein Block OHNE ``status`` (vor Issue #77 geschrieben) behauptet eine Schwelle. Ein Block
    mit ``status: undetermined`` ist nur konsistent, wenn er weder Werte noch CIs nennt und die
    Neurechnung denselben Grund ergibt; mit ``require_fss`` ist auch er ein Befund.

    Was das NICHT leistet (Reichweite, keine Sicherheitsaussage):
      * Ohne ``registered_fingerprint`` ist es eine SELBSTKONSISTENZ-Pruefung. Plan und
        Fingerprint stehen in derselben Datei; wer das Gitter kuerzt und Fingerprint, Seeds
        und Fit neu berechnet, besteht. Vorregistrierung belegt nur der Vergleich mit einem
        ausserhalb der Datei festgehaltenen Fingerprint (``REGISTERED_PLAN_FINGERPRINT``).
      * Die Zaehler k selbst sind nur durch REPLAY pruefbar (``replay_mismatches``): ein
        geaendertes k mit konsistent neu gerechnetem FSS-Block ist hier nicht erkennbar.
    """
    problems: list[str] = []
    if not isinstance(result, dict):
        return ["result is not a JSON object"]
    try:
        plan = SweepPlan.from_dict(result["plan"])
    except (KeyError, TypeError, ValueError) as exc:
        return [f"plan not reconstructible: {exc}"]
    if plan.fingerprint() != result.get("plan_fingerprint"):
        problems.append("plan fingerprint mismatch (plan edited after registration?)")
    if registered_fingerprint is not None and plan.fingerprint() != registered_fingerprint:
        problems.append(
            "plan is not the registered plan: fingerprint differs from the externally recorded one"
        )
    rows = result.get("rows", [])
    if not isinstance(rows, list) or not all(
        isinstance(r, dict) and r.keys() >= _ROW_KEYS for r in rows
    ):
        # Fail-closed statt KeyError: eine Zeile ohne d/p/seed/k/n ist nicht pruefbar.
        return [*problems, f"rows malformed: every row needs the keys {sorted(_ROW_KEYS)}"]
    for r in rows:
        # Typen zuerst: d=5.0 lief frueher ohne fss-Block durch und warf mit fss-Block
        # ein ValueError aus Cell.
        if not (
            _is_int(r["d"])
            and _is_int(r["n"])
            and _is_int(r["seed"])
            and isinstance(r["p"], float)
            and math.isfinite(r["p"])
        ):
            return [*problems, "rows malformed: d, n, seed must be ints and p a finite float"]
    want = {(d, p) for d in plan.distances for p in plan.p_grid}
    got = [(r["d"], r["p"]) for r in rows]
    if len(got) != len(set(got)):
        problems.append("duplicate cells")
    if set(got) != want:
        problems.append(
            f"cells differ from registered grid: missing={sorted(want - set(got))}, "
            f"extra={sorted(set(got) - want)}"
        )
    for r in rows:
        if (r["d"], r["p"]) not in want:
            continue
        if r["n"] != plan.shots_per_cell:
            problems.append(f"cell {(r['d'], r['p'])}: n={r['n']} != {plan.shots_per_cell}")
        if r["seed"] != plan.cell_seed(r["d"], r["p"]):
            problems.append(f"cell {(r['d'], r['p'])}: seed is not the plan seed")
        k = r.get("k")
        if isinstance(k, bool) or not isinstance(k, int) or not 0 <= k <= r["n"]:
            problems.append(f"cell {(r['d'], r['p'])}: k={k!r} outside [0, n]")
            continue
        # Abgeleitete Felder duerfen den Zaehlern nicht widersprechen.
        if "p_logical" in r and not _matches(r["p_logical"], k / r["n"], 1e-15):
            problems.append(f"cell {(r['d'], r['p'])}: p_logical does not equal k/n")
        if "intervals" in r and r["intervals"] != intervals(k, r["n"], plan.alpha):
            problems.append(f"cell {(r['d'], r['p'])}: stored intervals do not match k, n")
    fss = result.get("fss")
    if fss is None:
        if require_fss:
            problems.append("fss block missing")
        return problems
    if problems:
        return problems
    # Fail-closed: eine FEHLENDE oder nicht-endliche Schaetzung ist ein Befund, kein
    # Freipass -- frueher liess `abs(x - nan) > tol` (False) ein p_th=NaN durch.
    point = fss.get("point") if isinstance(fss, dict) else None
    if not isinstance(point, dict):
        return [*problems, "fss block present but its point estimate is missing"]
    cells = [Cell(r["d"], r["p"], r["k"], r["n"]) for r in rows]
    refit = fss_fit(cells)
    undetermined = fss.get("status") == "undetermined"
    if undetermined and require_fss:
        problems.append(f"fss block reports no threshold: {fss.get('undetermined_reason')!r}")
    for key, tol in (("p_th", 1e-9), ("nu", 1e-6)):
        value = point.get(key)
        if undetermined:
            if not (value is None or (isinstance(value, float) and math.isnan(value))):
                problems.append(f"undetermined FSS block still names {key}={value!r}")
        elif not _matches(value, refit[key], tol):
            problems.append(
                f"stored FSS point estimate {key}={point.get(key)!r} does not match "
                f"a refit of the rows ({refit[key]!r})"
            )
    if problems:
        return problems
    # Ab hier der Rest des Blocks. Frueher blieben CI, chi^2, Seed und n_boot ungeprueft:
    # p_th_ci = [0.02912, 0.02913] und chi2_per_dof = 0.01 wurden akzeptiert.
    for key, expected in (
        ("seed", plan.bootstrap_seed()),
        ("n_boot", plan.n_boot),
        ("alpha", plan.alpha),
    ):
        if fss.get(key) != expected:
            problems.append(f"fss.{key}={fss.get(key)!r} is not the plan value {expected!r}")
    for key, tol in (("chi2", 1e-6), ("chi2_per_dof", 1e-6), ("chi2_p_value", 1e-9)):
        if not _matches(point.get(key), refit[key], tol):
            problems.append(f"stored FSS {key}={point.get(key)!r} does not match a refit")
    if point.get("dof") != refit["dof"]:
        problems.append(f"stored FSS dof={point.get('dof')!r} does not match a refit")
    if problems:
        return problems
    boot = fss_bootstrap(cells, n_boot=plan.n_boot, seed=plan.bootstrap_seed(), alpha=plan.alpha)
    for block in (fss, point):
        verdict = (block.get("status", "estimated"), block.get("undetermined_reason"))
        if verdict != (boot["status"], boot["undetermined_reason"]):
            problems.append(
                f"stored FSS status {verdict} does not match the recomputed one "
                f"{(boot['status'], boot['undetermined_reason'])}"
            )
    for key in ("p_th_ci", "nu_ci"):
        stored, expected = fss.get(key), boot[key]
        rtol, atol = _CI_TOL[key]
        ok = (
            isinstance(stored, list)
            and expected is not None
            and len(stored) == 2
            and all(_matches(s, e, atol, rtol=rtol) for s, e in zip(stored, expected, strict=True))
        )
        if not ok and not (stored is None and expected is None):
            problems.append(
                f"stored {key}={stored!r} does not match the bootstrap recomputed from the "
                f"rows and the plan ({expected!r})"
            )
    return problems


def replay_mismatches(result: dict, cells: list[tuple[int, float]]) -> list[str]:
    """Simuliere die genannten Zellen aus dem Plan-Seed neu und vergleiche k.

    Das ist die einzige Pruefung der ZAEHLER selbst. Gilt innerhalb der
    ``reproducibility_tier`` (gleiche Stim-Version und Architektur); auf einer anderen
    Plattform ist eine Abweichung kein Beleg fuer eine Manipulation.
    """
    plan = SweepPlan.from_dict(result["plan"])
    by = {(r["d"], r["p"]): r for r in result["rows"]}
    out = []
    for d, p in cells:
        row = by.get((d, p))
        if row is None:
            out.append(f"cell {(d, p)} not in result")
            continue
        k = decode_cell(
            plan.noise_model, plan.memory_basis, d, p, plan.shots_per_cell, plan.cell_seed(d, p)
        )
        if k != row["k"]:
            out.append(f"cell {(d, p)}: stored k={row['k']} but replay gives {k}")
    return out


_ROW_KEYS = frozenset({"d", "p", "seed", "k", "n"})

# Toleranz der Bootstrap-CI-Endpunkte gegen den Neu-Lauf: (rtol, atol), rtol bezogen auf die
# OPERANDEN max(|stored|, |expected|), nicht auf ihre Differenz.
# Rundungsboden, gemessen 2026-12-04 (PR #76, numpy 2.5.5 / scipy 1.18.1, Windows): Raten
# y = k/n und Gewichte w je Fit relativ um rho*N(0,1) gestoert, rho = 1e-16/1e-15/1e-14
# (je 20 Laeufe) und 1e-15 (100 Laeufe), fss_bootstrap auf results/qec-sweep-fss.json neu.
# Max. Abweichung der Endpunkte: nu_ci 1.6e-8 (relativ 1.4e-8), p_th_ci 2.9e-12, unabhaengig
# von rho. Der Boden ist also nicht die Kondition der Daten, sondern das Abbruchkriterium des
# Optimierers: alle 409 Refits enden auf ftol (least_squares-Default 1e-8, status 2); jede
# Rundungsdifferenz (BLAS-Kernel, CPU) aendert den Iterationspfad und damit den Haltepunkt.
# Belegt in CI: Lauf 47391570088 wich bei nu_ci um 9.5e-9 ab, lokal (Windows) um 8.2e-9 --
# beide ueber der frueheren absoluten Toleranz 1e-9, die UNTER dem Boden lag.
# nu_ci: rtol 1e-6 = ~70x ueber dem gemessenen Boden, dieselbe Groesse wie die Punkt-Toleranz
# fuer nu (1e-6). p_th_ci: rtol 3e-8 (= ~1e-9 absolut bei p_th ~ 0.029 wie bisher, ~300x ueber
# dem Boden). atol nur gegen Werte nahe 0.
_CI_TOL: dict[str, tuple[float, float]] = {
    "p_th_ci": (3e-8, 1e-12),
    "nu_ci": (1e-6, 1e-12),
}


def _matches(stored, expected: float, tol: float, *, rtol: float = 0.0) -> bool:
    """True nur fuer eine ENDLICHE reelle Zahl innerhalb ``tol + rtol*max(|stored|,
    |expected|)`` -- NaN/inf/None/str/bool fallen, ebenso ein nicht-endliches ``expected``
    (sonst waere mit rtol > 0 die Grenze inf und inf <= inf ein Freipass)."""
    if isinstance(stored, bool) or not isinstance(stored, (int, float)):
        return False
    s, e = float(stored), float(expected)
    if not (math.isfinite(s) and math.isfinite(e)):
        return False
    return abs(s - e) <= tol + rtol * max(abs(s), abs(e))


# =============================================================================
# Gate-Log
# =============================================================================


def _two_proportion_z(k1: int, k2: int, n: int) -> float:
    p = (k1 + k2) / (2 * n)
    se = math.sqrt(2 * p * (1 - p) / n)
    return (k1 - k2) / (n * se) if se > 0 else 0.0


def _brackets(rows, d_list, p, *, increasing: bool, alpha: float) -> tuple[bool, dict]:
    """Punktschaetzer streng monoton in d UND 99%-CP von d_min/d_max disjunkt."""
    by = {(r["d"], r["p"]): r for r in rows}
    ph = [by[(d, p)]["k"] / by[(d, p)]["n"] for d in d_list]
    mono = all((b > a) if increasing else (b < a) for a, b in zip(ph, ph[1:], strict=False))
    lo_iv = clopper_pearson(by[(d_list[0], p)]["k"], by[(d_list[0], p)]["n"], alpha)
    hi_iv = clopper_pearson(by[(d_list[-1], p)]["k"], by[(d_list[-1], p)]["n"], alpha)
    disjoint = (lo_iv[1] < hi_iv[0]) if increasing else (lo_iv[0] > hi_iv[1])
    return bool(mono and disjoint), {
        "p_logical_by_d": ph,
        "cp99_d_min": list(lo_iv),
        "cp99_d_max": list(hi_iv),
    }


def build_evidence(*, quick: bool = False, replicates: int = 100) -> dict:
    gates: list[dict] = []

    def gate(gid: str, name: str, passed: bool, detail: dict) -> None:
        gates.append({"id": gid, "name": name, "status": "PASS" if passed else "FAIL", **detail})

    # ---- F1 Intervall-Formeln gegen unabhaengige Referenzen ----------------------
    diffs = []
    for k, n in [(0, 10), (3, 10), (10, 10), (0, 50_000), (17, 50_000), (2500, 50_000)]:
        z = float(stats.norm.ppf(0.975))
        # Wilson als Inversion des Score-Tests: Wurzeln von (ph-p)^2 = z^2 p(1-p)/n.
        ph = k / n
        a2, a1, a0 = 1 + z * z / n, -(2 * ph + z * z / n), ph * ph
        roots = np.sort(np.roots([a2, a1, a0]).real)
        w = wilson_interval(k, n)
        diffs.append(abs(w[0] - max(roots[0], 0.0)) + abs(w[1] - min(roots[1], 1.0)))
        j = jeffreys_interval(k, n)
        ref_lo = 0.0 if k == 0 else stats.beta(k + 0.5, n - k + 0.5).ppf(0.025)
        ref_hi = 1.0 if k == n else stats.beta(k + 0.5, n - k + 0.5).ppf(0.975)
        diffs.append(abs(j[0] - ref_lo) + abs(j[1] - ref_hi))
    gate(
        "F1",
        "Wilson == score-test roots, Jeffreys == Beta(k+1/2, n-k+1/2) quantiles",
        max(diffs) < 1e-10,
        {"max_abs_diff": max(diffs)},
    )

    # ---- F2 exakte Coverage bei seltenen Fehlern (beidseitig) ---------------------
    n_cov = 20_000
    grid = np.geomspace(2e-5, 2e-3, 25)
    cov = {
        m: [exact_coverage(m, n_cov, float(p)) for p in grid]
        for m in ("wilson", "jeffreys", "clopper_pearson", "wald")
    }
    mean = {m: float(np.mean(v)) for m, v in cov.items()}
    mins = {m: float(np.min(v)) for m, v in cov.items()}
    f2 = (
        0.94 <= mean["wilson"] <= 0.96
        and 0.94 <= mean["jeffreys"] <= 0.97
        and mins["clopper_pearson"] >= 0.95
        and mean["wald"] < 0.85
        and wald_interval(0, n_cov) == (0.0, 0.0)
    )
    gate(
        "F2",
        "exact coverage, n=20000, p in [2e-5,2e-3]: Wilson/Jeffreys ~0.95, CP >= 0.95; "
        "Wald collapses (k=0 -> width 0)",
        f2,
        {
            "mean_coverage": mean,
            "min_coverage": mins,
            "n": n_cov,
            "p_grid": [float(p) for p in grid],
        },
    )

    # ---- F3/F4 FSS gegen das geschlossene Repetition-Orakel -----------------------
    ds_rep = (9, 15, 21, 27)
    pg_rep = tuple(float(x) for x in np.linspace(0.47, 0.53, 7))
    nu_or = repetition_nu_oracle(ds_rep)
    # Ziel der nu-Coverage ist der Grenzwert des Fits selbst, nicht die Steigung bei 1/2
    # (die beiden unterscheiden sich um 0.03, ~0.4 Bootstrap-SD -> Coverage sank auf 0.93).
    target = repetition_fit_target(ds_rep, pg_rep)
    rep = fss_bootstrap(repetition_fss_dataset(ds_rep, pg_rep, 50_000, 11), n_boot=400, seed=11)
    f3 = (
        _covers(rep["p_th_ci"], 0.5)
        and _covers(rep["nu_ci"], target["nu"])
        and rep["point"]["chi2_p_value"] > 0.01
        and abs(target["p_th"] - 0.5) < 1e-9
    )
    gate(
        "F3",
        "repetition oracle: 95% CI covers exact p_th=1/2 and the noiseless-fit nu; chi2 p > 0.01",
        f3,
        {
            "fss": rep,
            "fit_target": target,
            "nu_slope_at_half": nu_or,
            "distances": ds_rep,
            "p_grid": pg_rep,
        },
    )

    # Untergrenze 100: bei R=25 bestand eine wahre Coverage von 0.80 das Gate noch mit 42 %.
    R = max(100, replicates // (4 if quick else 1))
    hit_p, hit_nu = 0, 0
    for r in range(R):
        b = fss_bootstrap(
            repetition_fss_dataset(ds_rep, pg_rep, 50_000, 1000 + r), n_boot=200, seed=1000 + r
        )
        hit_p += _covers(b["p_th_ci"], 0.5)  # ein verweigertes Intervall deckt nicht
        hit_nu += _covers(b["nu_ci"], target["nu"])
    cov_p, cov_nu = hit_p / R, hit_nu / R
    # 95%-Nominal; Toleranz = 3 Binomial-SD bei R Replikaten, ZWEISEITIG (zu breite CIs
    # sind auch ein Kalibrierfehler).
    tol = 3.0 * math.sqrt(0.95 * 0.05 / R)
    gate(
        "F4",
        f"bootstrap CI coverage over {R} replicates within 0.95 +- 3 SD (p_th and nu)",
        abs(cov_p - 0.95) <= tol and abs(cov_nu - 0.95) <= tol,
        {"replicates": R, "coverage_p_th": cov_p, "coverage_nu": cov_nu, "tolerance": tol},
    )

    # ---- F5 Negativkontrolle: keine Kreuzung im Fenster ---------------------------
    rng = np.random.Generator(np.random.Philox(5))
    no_cross = [
        Cell(d, p, int(rng.binomial(50_000, min(0.9, p * (1 + 0.05 * d)))), 50_000)
        for d in (5, 7, 9)
        for p in (0.1, 0.12, 0.14, 0.16)
    ]
    nc = fss_bootstrap(no_cross, n_boot=100, seed=5)
    f5 = (
        not nc["point"]["p_th_in_window"]
        or nc["point"]["at_parameter_bound"]
        or nc["point"]["chi2_p_value"] < 1e-3
    ) and all(c["crossing"] is None for c in nc["crossings"])
    gate(
        "F5",
        "negative control (curves ordered everywhere): no crossing, fit flagged",
        f5,
        {"point": nc["point"], "crossings": nc["crossings"]},
    )

    # ---- F6/F7 Systematik-Werkzeug beidseitig -----------------------------------
    sys_or = fss_systematics(repetition_fss_dataset(ds_rep, pg_rep, 50_000, 11), seed=6)
    # Rate statt Einzelfall: ein einzelner fest gewaehlter Datensatz zeigt nicht, dass das
    # Werkzeug sein Niveau haelt. 20 unabhaengige driftfreie Datensaetze, familienweise 5 %:
    # P(mehr als 3 Fehlalarme) = 1.6 %.
    n_clean = 20
    alarms = [
        dseed
        for dseed in range(300, 300 + n_clean)
        if not no_drift_verdict(
            fss_systematics(
                repetition_fss_dataset(ds_rep, pg_rep, 50_000, dseed), n_boot=100, seed=dseed
            )
        )
    ]
    gate(
        "F6",
        f"systematics on the drift-free oracle: at most 3 of {n_clean} independent datasets "
        "flagged (familywise 5 % level, Bonferroni over the variants)",
        no_drift_verdict(sys_or) and len(alarms) <= 3,
        {"systematics": sys_or, "datasets": n_clean, "false_alarm_dataset_seeds": alarms},
    )
    # drop_smallest_d ist der Standard-Diagnostiker; drop_largest_d hat weniger Hebel
    # (gemessen: bei c=0.3 nur 2 von 3 Datensaetzen signifikant) und wird nur berichtet.
    dr_runs = []
    for dseed in (11, 12, 13):
        sy_d = fss_systematics(
            drifted_repetition_dataset(ds_rep, pg_rep, 50_000, dseed, c=0.3), seed=7
        )
        dr_runs.append({"dataset_seed": dseed, "shifts": sy_d["shifts"]})
    gate(
        "F7",
        "known finite-size drift (curves shifted by c/d, c=0.3): drop-smallest-d shift "
        "significant on 3/3 independent datasets (drop-largest-d reported, lower power)",
        all(r["shifts"]["drop_smallest_d"]["significant"] for r in dr_runs),
        {
            "c": 0.3,
            "runs": dr_runs,
            "drop_largest_d_significant": sum(
                r["shifts"]["drop_largest_d"]["significant"] for r in dr_runs
            ),
        },
    )

    sections: dict = {}
    try:
        _require()
    except ImportError as exc:
        return {
            "tool": "adaptiverg_qec.qec_sweep.build_evidence",
            "surface": "NOT_RUN",
            "reason": str(exc),
            "gates": gates,
        }

    # ---- S1 Konventions-Aequivalenz + Gegenrichtung -------------------------------
    n_conv = 40_000 if not quick else 10_000
    q, d_conv = 0.03, 5
    k_bit = decode_cell("phenomenological-bitflip", "z", d_conv, q, n_conv, 101)
    k_dep15 = decode_cell("stim-depolarizing", "z", d_conv, 1.5 * q, n_conv, 102, p_meas=q)
    k_dep = decode_cell("stim-depolarizing", "z", d_conv, q, n_conv, 103)
    z_same = _two_proportion_z(k_bit, k_dep15, n_conv)
    z_trap = _two_proportion_z(k_bit, k_dep, n_conv)
    c = build_circuit("phenomenological-bitflip", "z", 3, q)
    # X/Z-Symmetrie: der basis-duale Kanal muss auf dem X-Memory dieselbe Statistik geben;
    # Gegenrichtung = der Fehler der ersten Fassung (X_ERROR auch auf dem X-Memory).
    stim, _ = _require()
    k_x = decode_cell("phenomenological-bitflip", "x", d_conv, q, n_conv, 104)
    wrong_x = _depol_to_flip(
        stim.Circuit.generated(
            "surface_code:rotated_memory_x",
            distance=d_conv,
            rounds=d_conv,
            before_round_data_depolarization=q,
            before_measure_flip_probability=q,
        ),
        stim,
        "X_ERROR",
    )
    k_wrong_x = _decode_circuit(wrong_x, n_conv, 105)
    z_xz = _two_proportion_z(k_bit, k_x, n_conv)
    z_wrong = _two_proportion_z(k_bit, k_wrong_x, n_conv)
    s1 = (
        abs(z_same) < 3.0
        and z_trap > 5.0
        and "DEPOLARIZE" not in str(c)
        and abs(z_xz) < 3.0
        and z_wrong > 5.0
    )
    gate(
        "S1",
        "bit-flip(q) ~ Stim-depolarizing(data 3q/2, meas q): |z|<3; "
        "Stim-depolarizing(q) is a different, weaker channel (z>5); X-memory with the "
        "basis-dual Z-flip == Z-memory (|z|<3), X-flip on the X-memory is empty (z>5)",
        s1,
        {
            "d": d_conv,
            "q": q,
            "shots": n_conv,
            "k_bitflip_q": k_bit,
            "k_depol_1.5q": k_dep15,
            "k_depol_q": k_dep,
            "z_same": z_same,
            "z_trap": z_trap,
            "k_x_memory_zflip": k_x,
            "k_x_memory_xflip_wrong": k_wrong_x,
            "z_x_vs_z_memory": z_xz,
            "z_wrong_channel": z_wrong,
            "why": "DEPOLARIZE1(p) has X-marginal 2p/3; Z-memory sees only X/Y components",
        },
    )

    # ---- S2..S5 vorregistrierter Sweep --------------------------------------------
    plan = SweepPlan(shots_per_cell=12_500 if quick else 50_000, n_boot=200 if quick else 400)
    registered = plan.fingerprint()
    res = run_sweep(plan)
    sections["sweep"] = res
    rows, fss = res["rows"], res["fss"]
    lo_ok, lo_iv = _brackets(rows, plan.distances, plan.p_grid[0], increasing=False, alpha=0.01)
    hi_ok, hi_iv = _brackets(rows, plan.distances, plan.p_grid[-1], increasing=True, alpha=0.01)
    gate(
        "S2",
        "grid brackets the threshold: at p_min p_L strictly decreasing in d, at p_max "
        "strictly increasing (point estimates; 99% CP of d_min vs d_max disjoint)",
        lo_ok and hi_ok,
        {"p_min": plan.p_grid[0], "at_p_min": lo_iv, "p_max": plan.p_grid[-1], "at_p_max": hi_iv},
    )

    pt = fss["point"]
    s3 = (
        pt["p_th_in_window"]
        and not pt["at_parameter_bound"]
        and pt["chi2_p_value"] > 0.01
        and fss["fit_success_fraction"] >= 0.99
        and fss["p_th_ci"] is not None
        and plan.p_grid[0] < fss["p_th_ci"][0]
        and fss["p_th_ci"][1] < plan.p_grid[-1]
    )
    gate(
        "S3",
        "FSS fit adequate: p_th and its 95% CI inside the window, chi2 p > 0.01, "
        ">= 99% bootstrap refits succeed",
        s3,
        {
            "p_th": pt["p_th"],
            "p_th_ci": fss["p_th_ci"],
            "nu": pt["nu"],
            "nu_ci": fss["nu_ci"],
            "chi2_per_dof": pt["chi2_per_dof"],
            "chi2_p_value": pt["chi2_p_value"],
            "crossings": fss["crossings"],
        },
    )

    lit_tol = 0.002  # VORAB festgelegt; WHP geben 2.9 % ohne engere Fehlerangabe.
    s4 = abs(pt["p_th"] - PHENOM_MWPM_THRESHOLD_LITERATURE) <= lit_tol and (
        fss["p_th_ci"][1] < PHENOM_OPTIMAL_THRESHOLD_LITERATURE
    )
    gate(
        "S4",
        "external anchor: |p_th - 0.029| <= 0.002 (MWPM, WHP 2003) and CI below the "
        "optimal-decoder value 0.033 (MWPM must not reach it)",
        s4,
        {
            "p_th": pt["p_th"],
            "literature_mwpm": PHENOM_MWPM_THRESHOLD_LITERATURE,
            "literature_optimal": PHENOM_OPTIMAL_THRESHOLD_LITERATURE,
            "tolerance": lit_tol,
            "abs_err": abs(pt["p_th"] - PHENOM_MWPM_THRESHOLD_LITERATURE),
        },
    )

    # ---- S6 Post-hoc-Robustheit: Distanz-Bins, Fenster, Case-Resampling ----------
    sy = res["systematics"]
    band = (
        PHENOM_MWPM_THRESHOLD_LITERATURE - lit_tol,
        PHENOM_MWPM_THRESHOLD_LITERATURE + lit_tol,
    )
    vs = [v for v in sy["variants"].values()]
    s6 = (
        len(vs) == 3
        and all(v is not None for v in vs)
        and all(v["p_th_in_window"] and not v["at_parameter_bound"] for v in vs)
        and all(band[0] <= v["p_th"] <= band[1] for v in vs)
        and sy["case_resampling"]["ci"] is not None
        # Der Kern: kein Shift ist signifikant. Die Band-Klausel allein ist ~17 Bootstrap-SD
        # breit und liesse eine Drift vom Zehnfachen des statistischen Fehlers durch.
        and no_drift_verdict(sy)
    )
    gate(
        "S6",
        "post-hoc robustness: drop smallest d / drop largest d / inner window all converge "
        "inside the window and the S4 band, and no shift is significant (paired bootstrap, "
        "Bonferroni)",
        s6,
        {
            "shifts": sy["shifts"],
            "variants": sy["variants"],
            "any_significant_shift": sy["any_significant_shift"],
            "case_resampling_ci": sy["case_resampling"]["ci"],
            "stat_half_width": sy["stat_half_width"],
            "max_abs_shift": sy["max_abs_shift"],
            "combined_half_width": sy["combined_half_width"],
            "band": list(band),
        },
    )

    # ---- S5 Vorregistrierung + Replay ----------------------------------------------
    replay_plan = SweepPlan.from_dict(json.loads(json.dumps(plan.to_dict())))
    small = SweepPlan.from_dict(
        {**plan.to_dict(), "distances": [5, 7], "shots_per_cell": 2_000, "n_boot": 50}
    )
    a = run_sweep(small)
    b = run_sweep(SweepPlan.from_dict(json.loads(json.dumps(small.to_dict()))))
    moved = run_sweep(SweepPlan.from_dict({**small.to_dict(), "base_seed": small.base_seed + 1}))
    tampered = json.loads(json.dumps(res))
    tampered["plan"]["p_grid"] = tampered["plan"]["p_grid"][1:]  # nachtraeglich Gitter kuerzen
    dropped = json.loads(json.dumps(res))
    dropped["rows"] = dropped["rows"][1:]  # unbequeme Zelle weglassen
    edited_k = json.loads(json.dumps(res))
    edited_k["rows"][0]["k"] += 25  # einzelnen Zaehler schoenen, Fingerprint bleibt gleich
    edited_ci = json.loads(json.dumps(res))
    edited_ci["fss"]["p_th_ci"] = [pt["p_th"] - 1e-5, pt["p_th"] + 1e-5]  # CI schoenen
    # Der staerkste Angriff auf die Selbstkonsistenz: Gitter kuerzen UND Fingerprint, Seeds,
    # Fit und Bootstrap konsistent neu rechnen. Nur der extern festgehaltene Fingerprint
    # weist das ab.
    forged_plan = SweepPlan.from_dict({**plan.to_dict(), "distances": list(plan.distances[1:])})
    forged_rows = [
        {**r, "seed": forged_plan.cell_seed(r["d"], r["p"])}
        for r in res["rows"]
        if r["d"] in forged_plan.distances
    ]
    forged = {
        "plan": forged_plan.to_dict(),
        "plan_fingerprint": forged_plan.fingerprint(),
        "rows": forged_rows,
        "fss": fss_bootstrap(
            [Cell(r["d"], r["p"], r["k"], r["n"]) for r in forged_rows],
            n_boot=forged_plan.n_boot,
            seed=forged_plan.bootstrap_seed(),
            alpha=forged_plan.alpha,
        ),
    }
    # Im Vollmodus ist der Plan der Standardplan, sein Fingerprint steht als Konstante im
    # Quelltext. Im Quick-Modus gibt es keinen extern registrierten Plan: dann wird nur die
    # Selbstkonsistenz geprueft und das im Gate-Log gesagt.
    external = REGISTERED_PLAN_FINGERPRINT if not quick else registered
    replay_cells = [(plan.distances[0], plan.p_grid[0]), (plan.distances[-1], plan.p_grid[-1])]
    replay = replay_mismatches(res, replay_cells)
    replay_edited = replay_mismatches(
        edited_k, [(edited_k["rows"][0]["d"], edited_k["rows"][0]["p"])]
    )
    strict = {"registered_fingerprint": external, "require_fss": True}
    s5 = (
        replay_plan.fingerprint() == registered == res["plan_fingerprint"] == external
        and verify_result(res, **strict) == []
        and rows_hash(a["rows"]) == rows_hash(b["rows"])
        and rows_hash(a["rows"]) != rows_hash(moved["rows"])
        and verify_result(tampered, **strict) != []
        and verify_result(dropped, **strict) != []
        and verify_result(edited_k, **strict) != []
        and verify_result(edited_ci, **strict) != []
        and verify_result(forged) == []  # ohne externen Fingerprint NICHT erkennbar
        and verify_result(forged, **strict) != []
        and replay == []
        and replay_edited != []
    )
    gate(
        "S5",
        "pre-registration: plan fingerprint equals the one recorded in the source; replay "
        "bit-identical; base_seed+1 changes results; edited plan / dropped cell / edited "
        "count / edited CI rejected; a consistently re-derived trimmed grid is rejected only "
        "by the external fingerprint; counts confirmed by replaying two cells",
        s5,
        {
            "registered_fingerprint": registered,
            "external_fingerprint_source": (
                "REGISTERED_PLAN_FINGERPRINT (source constant)"
                if not quick
                else "none (quick mode: self-consistency only)"
            ),
            "verify_ok": verify_result(res, **strict),
            "verify_tampered": verify_result(tampered, **strict),
            "verify_dropped": verify_result(dropped, **strict),
            "verify_edited_k": verify_result(edited_k, **strict),
            "verify_edited_ci": verify_result(edited_ci, **strict),
            "verify_forged_self_consistency_only": verify_result(forged),
            "verify_forged_with_external_fingerprint": verify_result(forged, **strict),
            "replayed_cells": [list(c) for c in replay_cells],
            "replay_mismatches": replay,
            "replay_of_edited_count": replay_edited,
        },
    )

    gates.sort(key=lambda g: (g["id"][0], int(g["id"][1:])))
    return {
        "tool": "adaptiverg_qec.qec_sweep.build_evidence",
        "surface": "RUN",
        "quick": quick,
        "gates": gates,
        **sections,
        "claim_ceiling": (
            "FSS-supported bounded simulation for the declared phenomenological bit-flip "
            "channel (X-flip p, measurement flip p, rounds=d, d<=11, PyMatching MWPM); no "
            "L->oo proof, no latency, no hardware claim, no other noise convention"
        ),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--quick", action="store_true", help="smaller budgets (CI smoke)")
    ap.add_argument("--replicates", type=int, default=100)
    args = ap.parse_args(argv)
    t0 = time.time()
    ev = build_evidence(quick=args.quick, replicates=args.replicates)
    ev["wallclock_s"] = round(time.time() - t0, 1)
    for g in ev["gates"]:
        print(f"[{g['status']}] {g['id']} {g['name']}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        # Eine verweigerte Schwelle ist null, nie das nicht-standardkonforme NaN.
        text = json.dumps(_json_safe(ev), indent=2, allow_nan=False)
        args.json.write_text(text + "\n", encoding="utf-8")
    if ev.get("surface") == "NOT_RUN":
        print(f"surface gates NOT_RUN: {ev['reason']}")
        return 2 if all(g["status"] == "PASS" for g in ev["gates"]) else 1
    return 0 if all(g["status"] == "PASS" for g in ev["gates"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
