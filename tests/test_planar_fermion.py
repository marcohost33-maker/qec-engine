"""Free-fermion ML decoder: checked against two independent exact computations.

- FF1: stabiliser-group enumeration (pure GF(2) combinatorics), d = 2..4.
- FF2: ``2^(d-1)`` state-vector transfer matrix, d up to 11, incl. low and high noise.
- FF3: metamorphic at large d: multiplying with stabilisers changes nothing, with Xbar the sign.
- FF4: certificate fires, invalid input is rejected.
- FF5: same samples -> same counts as the committed transfer-matrix artefact.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from adaptiverg_qec import planar_fermion as F
from adaptiverg_qec import planar_ml as M


@pytest.mark.parametrize("d", [2, 3, 4])
def test_ratio_matches_stabiliser_enumeration(d: int) -> None:
    code, rng = M.planar_code(d), np.random.default_rng(d)
    for p in (0.02, 0.109, 0.4):
        E = (rng.random((12, code.n)) < 0.3).astype(np.uint8)
        r, _ = F.domain_wall_ratio(code, E, p)
        for e, ri in zip(E, r, strict=True):
            a, b = M.exact_coset_log_probs(code, e, p)
            assert ri == pytest.approx(math.tanh((a - b) / 2), abs=1e-12)


@pytest.mark.parametrize(("d", "p"), [(5, 0.001), (5, 0.45), (8, 0.109), (11, 0.03), (11, 0.109)])
def test_ratio_matches_state_vector(d: int, p: float) -> None:
    code = M.planar_code(d)
    E = (np.random.default_rng(d).random((60, code.n)) < p).astype(np.uint8)
    E[0], E[1] = 0, code.xbar
    r, defect = F.domain_wall_ratio(code, E, p)
    lz = M.log_partition(code, np.concatenate([E, E ^ code.xbar]), 0.5 * math.log((1 - p) / p))
    np.testing.assert_allclose(r, np.tanh((lz[:60] - lz[60:]) / 2), rtol=0, atol=1e-12)
    assert defect.max() < 1e-9
    assert r[0] > 0 > r[1]


def test_stabiliser_and_logical_action_at_large_distance() -> None:
    code, rng = M.planar_code(21), np.random.default_rng(0)
    E = (rng.random((20, code.n)) < 0.109).astype(np.uint8)
    g = (rng.integers(0, 2, (20, len(code.stars))) @ code.stars.astype(np.int64) % 2).astype(
        np.uint8
    )
    r = F.domain_wall_ratio(code, E, 0.109)[0]
    np.testing.assert_allclose(F.domain_wall_ratio(code, E ^ g, 0.109)[0], r, atol=1e-12)
    np.testing.assert_allclose(F.domain_wall_ratio(code, E ^ code.xbar, 0.109)[0], -r, atol=1e-12)
    assert np.all(np.abs(r) <= 1.0)


def test_lost_orthogonality_raises_instead_of_deciding(monkeypatch) -> None:
    code = M.planar_code(3)
    E = np.zeros((1, code.n), dtype=np.uint8)
    bad = ((0.5, 1e-6), (float("nan"), 0.0), (0.5, float("nan")), (1.8e16, 0.0), (-1.001, 0.0))
    for r, defect in bad:
        monkeypatch.setattr(
            F, "domain_wall_ratio", lambda *a, r=r, q=defect: (np.array([r]), np.array([q]))
        )
        with pytest.raises(RuntimeError, match="orthogonality"):
            F.ml_decode_fails_fermion(code, E, 0.1)
    monkeypatch.setattr(F, "domain_wall_ratio", lambda *a: (np.array([0.0]), np.array([0.0])))
    assert F.ml_decode_fails_fermion(code, E, 0.1).tolist() == [0.5]


def test_unphysical_ratio_is_never_a_verdict() -> None:
    """Real input whose orthogonality defect is small (2e-10) although r = -1.8e16."""
    code = M.planar_code(3)
    E = np.zeros((1, code.n), dtype=np.uint8)
    E[0, 6] = 1
    with pytest.raises((RuntimeError, np.linalg.LinAlgError)):  # exactly singular on some BLAS
        F.ml_decode_fails_fermion(code, E, 1.1736798862650745e-10)


def test_invalid_input_is_rejected() -> None:
    code = M.planar_code(3)
    ok = np.zeros((1, code.n), dtype=np.uint8)
    for errors, p in ((ok, 0.5), (ok, 0.0), (ok, math.nan), (ok[:, :-1], 0.1), (ok + 2, 0.1)):
        with pytest.raises(ValueError):
            F.domain_wall_ratio(code, errors, p)
    with pytest.raises(ValueError, match="engine"):
        M.simulate_decoders(3, 0.1, shots=1, base_seed=0, engine="mps")


def test_committed_transfer_matrix_counts_are_reproduced() -> None:
    """Two full cells of the committed artefact, same samples, other algorithm. (All 35 cells
    were compared once on 2026-12-23: identical ML and MWPM counts.)"""
    path = Path(__file__).resolve().parents[1] / "results" / "planar-ml-threshold.json"
    rep = json.loads(path.read_text(encoding="utf-8"))
    for c in rep["cells"]:
        if (c["d"], c["p"]) in {(5, 0.11), (13, 0.11)}:
            new = M.simulate_decoders(
                c["d"], c["p"], shots=c["shots"], base_seed=rep["parameters"]["base_seed"],
                with_mwpm=False, engine="fermion",
            )  # fmt: skip
            assert (new.ml_fail, new.ml_ties) == (c["ml_fail"], c["ml_ties"])
