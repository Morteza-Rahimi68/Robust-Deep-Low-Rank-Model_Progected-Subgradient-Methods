"""Alignment diagnostics for the compact gauge orbit of a balanced DMF/DNMF solution.

Applies when all hidden widths equal the exact rank r:
  - nonnegative=False (X = W):   compact orthogonal orbit O(r)^{N-1}.
  - nonnegative=True  (X = W_+): finite permutation orbit P(r)^{N-1}, where
    P(r) = {Q in O(r) : Q >= 0}.

Computes an upper bound on dist(W, W^*) via cyclic gauge minimization.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from objective import compute_tuple_norm


def orbit_representative(W_star, Q):
    """Return (Q_j W_j^* Q_{j-1}^T)_j; endpoints are identities."""
    n = len(W_star)
    return [
        ((Q[j] @ W_star[j] if j < n - 1 else W_star[j])
         @ (Q[j - 1].T if j > 0 else np.eye(W_star[0].shape[1])))
        for j in range(n)
    ]


def orbit_distance(W, W_star, Q_start=None, sweeps=20, tolerance=1e-11, nonnegative=False):
    """Cyclic exact single-gauge minimization over O(r) or P(r) = {Q in O(r) : Q >= 0}.

    Returns (estimated distance, gauges). Warm-starts from preceding iterate
    to make dense tracking inexpensive.
    """
    N = len(W)
    if N != len(W_star) or N < 2:
        raise ValueError('Factor lists must have the same depth >= 2.')
    r = W_star[0].shape[0]
    if any(w.shape != ws.shape for w, ws in zip(W, W_star)):
        raise ValueError('Factor dimensions differ.')
    if any(W_star[j].shape != (r, r) for j in range(1, N - 1)) or W_star[-1].shape[1] != r:
        raise ValueError('Equal-width hidden layers required.')

    Q = [np.eye(r) for _ in range(N - 1)] if Q_start is None else [a.copy() for a in Q_start]
    for _ in range(sweeps):
        change = 0.0
        for j in range(N - 1):
            B = W_star[j] @ Q[j - 1].T if j > 0 else W_star[0]
            A = Q[j + 1] @ W_star[j + 1] if j + 1 < N - 1 else W_star[-1]
            C = W[j] @ B.T + W[j + 1].T @ A
            if nonnegative:
                # Exact maximization of <Q_j, C> over P(r) = {Q in O(r) : Q >= 0}
                row_ind, col_ind = linear_sum_assignment(C, maximize=True)
                newQ = np.zeros((r, r), dtype=float)
                newQ[row_ind, col_ind] = 1.0
            else:
                # Exact maximization of <Q_j, C> over O(r)
                U, _, Vt = np.linalg.svd(C, full_matrices=False)
                newQ = U @ Vt
            change = max(change, np.linalg.norm(newQ - Q[j], 'fro'))
            Q[j] = newQ
        if change < tolerance:
            break

    rep = orbit_representative(W_star, Q)
    d = compute_tuple_norm([a - b for a, b in zip(W, rep)])
    return float(d), Q