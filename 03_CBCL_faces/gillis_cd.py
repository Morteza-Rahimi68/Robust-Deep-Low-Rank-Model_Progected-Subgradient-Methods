"""Cyclic weighted-median coordinate descent for entrywise L1 low-rank approximation.

Problem: min_{U in R^(m x r), V in R^(r x n)} sum_ij |X_ij - (U @ V)_ij|.

Implements the component-update scheme attributed to Gillis--Vavasis
and displayed as Algorithm 1 of Daglayan et al., A&A (2024):
  R <- X - UV
  for component j:
      R <- R + U[:,j] V[j,:]
      U[:,j] <- argmin_u ||R-u V[j,:]||_1
      V[j,:] <- argmin_v ||R-U[:,j] v||_1
      R <- R - U[:,j] V[j,:].
Both subproblems reduce exactly to weighted medians.

This is an INDEPENDENT Python implementation of those mathematical updates,
NOT a line-by-line translation of the original MATLAB archive.

Only dependency: numpy. No changes to PSGA modules are necessary.
"""

import time
import numpy as np


def weighted_median(values, weights):
    """A minimizer of sum_j weights[j]*abs(values[j]-z), for 1-D arrays.

    Ignores zero weights. Returns the smallest weighted median when tied.
    """
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if values.ndim != 1 or weights.shape != values.shape:
        raise ValueError("values and weights must be 1-D with equal lengths")
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("finite values and nonnegative weights are required")
    active = weights > 0
    if not np.any(active):
        raise ValueError("no positive weights: minimizer is not unique")
    x = values[active]
    w = weights[active]
    order = np.argsort(x, kind="stable")
    return float(x[order[np.searchsorted(np.cumsum(w[order]), 0.5 * np.sum(w), side="left")]])


def weighted_medians_rows(data, vector, current):
    """For each row i, minimize sum_j |data[i,j]-z_i*vector[j]|.

    data: (number_of_rows, number_of_observations), vector: (observations,).
    Rows are solved simultaneously using np.argsort along axis 1.
    If every vector entry is zero, retain the old row coefficients.
    """
    nonzero = vector != 0
    if not np.any(nonzero):
        return np.asarray(current, dtype=float).copy()
    w = np.abs(vector[nonzero])
    ratios = data[:, nonzero] / vector[nonzero][None, :]
    order = np.argsort(ratios, axis=1)
    ordered = np.take_along_axis(ratios, order, axis=1)
    sorted_w = w[order]
    indices = np.argmax(np.cumsum(sorted_w, axis=1) >= 0.5 * w.sum(), axis=1)
    return ordered[np.arange(data.shape[0]), indices]


def svd_factors(X, rank):
    """Two factors whose product equals the rank-r truncated SVD."""
    if rank <= 0 or rank > min(X.shape):
        raise ValueError("rank must lie between 1 and min(X.shape)")
    u, s, vt = np.linalg.svd(X, full_matrices=False)
    root = np.sqrt(s[:rank])
    return u[:, :rank] * root[None, :], root[:, None] * vt[:rank, :]


def gillis_cd(X, U0, V0, max_sweeps=30, max_seconds=None, X_clean=None, print_every=5):
    """Run cyclic exact component updates; return U, V, history.

    Each sweep updates all rank-one components once. The objective is the
    entrywise L1 *fidelity*, NOT a factor-space regularized objective.
    Stops when either `max_sweeps` sweeps or `max_seconds` of algorithm-only
    time is reached (at least one must be set).
    Timing excludes RMSE/RE monitoring and printing, as for the PSGA timer.
    """
    X = np.asarray(X, dtype=float)
    U = np.asarray(U0, dtype=float).copy()
    V = np.asarray(V0, dtype=float).copy()
    if X.ndim != 2 or U.ndim != 2 or V.ndim != 2 or U.shape[1] != V.shape[0] or (U.shape[0], V.shape[1]) != X.shape:
        raise ValueError("Expected X(m,n), U(m,r), V(r,n)")
    if max_sweeps is None and max_seconds is None:
        raise ValueError("Specify at least one of max_sweeps or max_seconds")
    if max_sweeps is not None and (
        not isinstance(max_sweeps, int) or isinstance(max_sweeps, bool) or max_sweeps < 0
    ):
        raise ValueError("max_sweeps must be a nonnegative integer or None")
    if max_seconds is not None and (not np.isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError("max_seconds must be positive and finite, or None")
    if not all(np.all(np.isfinite(t)) for t in (X, U, V)):
        raise ValueError("all arrays must be finite")

    X_norm = float(np.linalg.norm(X, "fro"))
    if X_norm == 0.0:
        raise ValueError("X must have nonzero Frobenius norm")

    clean_norm = None
    if X_clean is not None:
        if X_clean.shape != X.shape:
            raise ValueError("X_clean must match X shape")
        clean_norm = float(np.linalg.norm(X_clean, "fro"))
        if clean_norm == 0.0:
            raise ValueError("X_clean must have nonzero Frobenius norm")

    tic = time.perf_counter()
    R = X - U @ V
    objective = float(np.abs(R).sum())
    opt_seconds = time.perf_counter() - tic

    history = {
        "sweep": [0],
        "fidelity": [objective],
        "optimization_time": [opt_seconds],
        "rmse": [],
        "re": [],
        "observed_re": [float(np.linalg.norm(R, "fro") / X_norm)],
    }

    def record_clean_error():
        if X_clean is not None:
            err = float(np.linalg.norm((U @ V) - X_clean, "fro"))
            history["rmse"].append(err / np.sqrt(X_clean.size))
            history["re"].append(err / clean_norm)

    record_clean_error()

    sweep = 0
    stop_reason = "max_sweeps"
    while True:
        if max_sweeps is not None and sweep >= max_sweeps:
            stop_reason = "max_sweeps"
            break
        if max_seconds is not None and opt_seconds >= max_seconds:
            stop_reason = "time_limit"
            break

        sweep += 1
        tic = time.perf_counter()
        for j in range(U.shape[1]):
            R += np.outer(U[:, j], V[j, :])
            U[:, j] = weighted_medians_rows(R, V[j, :], U[:, j])
            V[j, :] = weighted_medians_rows(R.T, U[:, j], V[j, :])
            R -= np.outer(U[:, j], V[j, :])
        new_objective = float(np.abs(R).sum())
        opt_seconds += time.perf_counter() - tic

        # Up to floating-point roundoff, exact coordinate minimization is monotone.
        if new_objective > objective + 1e-8 * max(1.0, objective):
            raise ArithmeticError("L1 fidelity unexpectedly increased: check coordinate updates")
        objective = new_objective

        history["sweep"].append(sweep)
        history["fidelity"].append(objective)
        history["optimization_time"].append(opt_seconds)
        history["observed_re"].append(float(np.linalg.norm(R, "fro") / X_norm))
        record_clean_error()

        reached_sweep_limit = max_sweeps is not None and sweep >= max_sweeps
        reached_time_limit = max_seconds is not None and opt_seconds >= max_seconds
        if print_every and (sweep % print_every == 0 or reached_sweep_limit or reached_time_limit):
            print(
                f"CD sweep {sweep:4d} | L1={objective:.6f}"
                + (f" | RMSE={history['rmse'][-1]:.6f}" if X_clean is not None else "")
                + f" | opt time={opt_seconds:.2f}s",
                flush=True,
            )

    history["optimization_seconds"] = opt_seconds
    history["stop_reason"] = stop_reason
    return U, V, history


def self_test():
    """Confirm weighted medians, monotone updates, and time-budget stopping."""
    rng = np.random.default_rng(123)
    for _ in range(20):
        x = rng.normal(size=8)
        w = rng.uniform(0.1, 2, size=8)
        z = weighted_median(x, w)
        # Piecewise-linear convex function has minima at breakpoints.
        assert np.sum(w * np.abs(x - z)) <= min(
            np.sum(w * np.abs(x - a)) for a in x
        ) + 1e-10
    z = weighted_median([0, 10, 12], [10, 1, 1])
    assert z == 0
    Z = np.array([[1.0, 3.0, 5.0], [2.0, -1.0, 4.0]])
    v = np.array([1.0, 2.0, -1.0])
    new_u = weighted_medians_rows(Z, v, np.zeros(2))
    for i in range(2):
        candidates = Z[i] / v
        assert sum(abs(Z[i] - new_u[i] * v)) <= min(sum(abs(Z[i] - a * v)) for a in candidates) + 1e-12

    M = rng.normal(size=(9, 8))
    U0, V0 = svd_factors(M, 3)
    U, V, h = gillis_cd(M, U0, V0, max_sweeps=4, print_every=None)
    assert all(h["fidelity"][k + 1] <= h["fidelity"][k] + 1e-8 for k in range(4))
    assert abs(h["fidelity"][-1] - np.sum(np.abs(M - U @ V))) < 1e-8

    _, _, h_time = gillis_cd(
        M, U0, V0, max_sweeps=None, max_seconds=0.05, X_clean=M + 0.1, print_every=None
    )
    assert h_time["stop_reason"] == "time_limit"
    assert h_time["optimization_seconds"] >= 0.05
    assert len(h_time["optimization_time"]) == len(h_time["rmse"]) == len(h_time["re"])
    print("Weighted-median and cyclic-CD tests passed.")


if __name__ == "__main__":
    self_test()