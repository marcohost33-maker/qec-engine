"""Polynomial-time EXACT ML decoding of the planar surface code (free fermions, Issue #43).

:mod:`planar_ml` sums the 2D +/-J RBIM of a planar-code coset with a ``2^(d-1)`` state
vector, which ends at ``d ~ 13``. For pure bit-flip noise the model is a planar Ising model
without field, i.e. a free-fermion problem: the same number is available exactly (up to
rounding) in ``O(d^4)`` operations. That this decoder is polynomial for X noise is due to
Bravyi, Suchara & Vargo, PRA 90, 032326 (2014) (matchgates); fermionic transfer matrices for
the RBIM go back to Merz & Chalker, PRB 65, 054425 (2002). The formulation below
(orthogonal-matrix recursion, one two-point function) is derived here and verified against
the independent state-vector contraction and stabiliser enumeration, not copied from there.

Derivation
----------
Add the left and right rough boundary as two extra spins, sites ``0`` and ``N-1`` of a chain
of ``N = d + 1`` sites, that are constant over all rows. With all spins summed freely,

    r := <sigma_L sigma_R> = (Z_true - Z_flip) / (Z_true + Z_flip) = tanh(dF / 2),

because flipping the left boundary negates the ``Xbar`` column. The ML decoder fails iff
``r < 0``. Row transfer matrix: ``D_r = prod exp(K_j Z_j Z_{j+1})``, ``K = beta J^h`` and, per
vertical bond, ``e^{beta J} + e^{-beta J} X ~ X^{[J<0]} exp(K* X)``, ``tanh K* = e^{-2 beta}``.

Majoranas ``a_j = (prod_{k<j} X_k) Z_j``, ``B_j = i (prod_{k<j} X_k) Y_j`` (``a^2 = 1``,
``B^2 = -1``) give ``Z_j Z_{j+1} = B_j a_{j+1}`` and ``X_j = a_j B_j``. Every state reached from
``|+...+>`` is annihilated by ``a_j - sum_k O_jk B_k`` with a real ORTHOGONAL ``N x N`` matrix
``O`` (``O = 1`` initially). Conjugation with the gates boosts pairs ``(B_j, a_{j+1})`` by
``2 K_j`` and ``(a_j, B_j)`` by ``-2 K*``, hence

    row   : O <- (diag(ca) - O S)^{-1} (O diag(cb) - S^T),   S[j, j+1] = sinh 2K_j,
    bonds : O <- (diag(ch) + O diag(sh))^{-1} (O diag(ch) + diag(sh)),  O <- F O F  (F = sign J).

Finally ``Z_0 Z_{N-1} = P a_0 B_{N-1}`` with the total parity ``P`` (``<+|P = <+|``), and
``<+|(a_j + B_j) = 0`` yields ``<a_j B_k> = 2 [(1 + O^T)^{-1}]_{jk}``, so

    r = 2 [(1 + O)^{-1}]_{N-1, 0}.

No partition function, no overflow and no sign ambiguity of a Pfaffian enters. Numerical
health is observable: ``|O^T O - 1|`` is measured after every row, before ``O`` is projected
back onto the orthogonal group; its maximum over the rows is returned as certificate.
"""

from __future__ import annotations

import math

import numpy as np

from .planar_ml import PlanarCode

__all__ = ["domain_wall_ratio", "ml_decode_fails_fermion"]


def domain_wall_ratio(
    code: PlanarCode, errors: np.ndarray, p: float
) -> tuple[np.ndarray, np.ndarray]:
    """``r = (Z_true - Z_flip)/(Z_true + Z_flip)`` and the orthogonality defect per sample."""
    if not (0.0 < p < 0.5):
        raise ValueError(f"p must be in (0, 0.5), got {p}")
    E = np.asarray(errors)
    if E.ndim != 2 or E.shape[1] != code.n:
        raise ValueError(f"errors must have shape (B, {code.n}), got {E.shape}")
    if not np.all((E == 0) | (E == 1)):
        raise ValueError("errors must contain only 0 and 1")
    R, N, B = code.R, code.C + 2, E.shape[0]
    J = 1.0 - 2.0 * E.astype(np.float64)
    two_beta = math.log((1.0 - p) / p)
    c, s = math.cosh(two_beta), math.sinh(two_beta)
    ca, cb = np.full(N, c), np.full(N, c)
    ca[0] = cb[N - 1] = 1.0
    ch, sh = np.full(N, c / s), np.full(N, 1.0 / s)  # cosh 2K*, sinh 2K*
    ch[[0, N - 1]], sh[[0, N - 1]] = 1.0, 0.0
    i = np.arange(N)
    k = np.arange(N - 1)
    eye = np.eye(N)
    q = np.broadcast_to(eye, (B, N, N)).copy()  # the matrix O of the derivation
    defect = np.zeros(B)
    for r in range(R):
        sj = s * J[:, code.h_index[r]]  # (B, N-1)
        lhs = np.zeros((B, N, N))
        lhs[:, :, 1:] = -q[:, :, :-1] * sj[:, None, :]
        lhs[:, i, i] += ca
        rhs = q * cb
        rhs[:, k + 1, k] -= sj
        q = np.linalg.solve(lhs, rhs)
        if r < R - 1:
            lhs = q * sh
            lhs[:, i, i] += ch
            rhs = q * ch
            rhs[:, i, i] += sh
            q = np.linalg.solve(lhs, rhs)
            f = np.ones((B, N))
            f[:, 1:-1] = J[:, code.v_index[r]]
            q *= f[:, :, None] * f[:, None, :]
        # One Newton step of the polar iteration: rounding errors normal to the orthogonal
        # group are otherwise amplified from row to row (measured: up to 1e-9 at d = 9).
        gram = q.transpose(0, 2, 1) @ q
        defect = np.maximum(defect, np.abs(gram - eye).max(axis=(1, 2)))
        q = q @ (1.5 * eye - 0.5 * gram)
    e0 = np.zeros((B, N, 1))
    e0[:, 0, 0] = 1.0
    return 2.0 * np.linalg.solve(q + eye, e0)[:, N - 1, 0], defect


_TIE_TOL = 1e-8
_MAX_DEFECT = 1e-9


def ml_decode_fails_fermion(code: PlanarCode, errors: np.ndarray, p: float) -> np.ndarray:
    """Per-sample ML failure weight in {0, 1/2, 1}; same contract as ``ml_decode_fails``.

    Two necessary conditions are checked and raise instead of returning a verdict: the
    orthogonality defect of the recursion (``_MAX_DEFECT``) and ``|r| <= 1``, which catches an
    ill-conditioned final solve that the defect cannot see (seen for p < 1e-9, e.g.
    r = -1.8e16 at d = 3).
    They are no error bound for ``r``: against the state vector the error is ~1e-15 around
    p = 0.1 but was measured up to 1e-6 at p = 1e-3 (d = 9), i.e. above the tie tolerance.
    """
    r, defect = domain_wall_ratio(code, errors, p)
    if not (np.all(np.abs(r) <= 1.0 + _TIE_TOL) and np.all(defect <= _MAX_DEFECT)):
        raise RuntimeError(
            f"free-fermion result rejected: orthogonality defect {np.max(defect):.1e}, "
            f"max |r| {np.max(np.abs(r)):.3g} (d={code.d}, p={p})"
        )
    return np.where(r < -_TIE_TOL, 1.0, np.where(r > _TIE_TOL, 0.0, 0.5))
