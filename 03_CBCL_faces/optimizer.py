"""Normalized projected subgradient method for the RDMF model."""

import time
import numpy as np

from objective import (
    compute_objective, compute_subgradient, compute_tuple_norm, reconstruct_matrix
)
from step_sizes import get_step_size


def project_factors(W, radius=None, nonnegative=False):
    """Project factors onto a Frobenius ball and/or the nonnegative cone."""
    W_proj = [A.copy() for A in W]

    if nonnegative:
        W_proj = [np.maximum(A, 0.0) for A in W_proj]

    if radius is not None:
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("radius must be positive and finite")
        norm_W = compute_tuple_norm(W_proj)
        if norm_W > radius:
            W_proj = [(radius / norm_W) * A for A in W_proj]

    return W_proj


def projected_subgradient_method(
    X_observed,
    W_0,
    reg_lambda,
    step_method,
    alpha_0,
    max_iter=3000,
    max_seconds=None,
    k_0=2,
    q=0.99,
    radius=None,
    nonnegative=False,
    print_every=100,
    X_clean=None,
):
    """Run normalized PSGA; return final factors, best factors, and history.

    Factors are in the order [W_1, ..., W_N]. The default is unconstrained
    RDMF (nonnegative=False, radius=None).

    Stops when either `max_iter` iterations or `max_seconds` of algorithm-only
    time is reached (at least one of `max_iter` or `max_seconds` must be set).

    If X_clean is supplied, record RMSE and relative error at EVERY iterate.
    Clean images are used ONLY for diagnostics, never for the update.
    The history includes iteration 0.
    history["optimization_seconds"] counts only PSGA calculations,
    including the initial objective, subgradients, steps, projections,
    objective evaluations and best-iterate updates. It excludes printing,
    history appends and RMSE/RE diagnostics.
    """
    if max_iter is None and max_seconds is None:
        raise ValueError("Specify at least one of max_iter or max_seconds")
    if max_iter is not None and (
        not isinstance(max_iter, int) or isinstance(max_iter, bool) or max_iter < 0
    ):
        raise ValueError("max_iter must be a nonnegative integer or None")
    if max_seconds is not None and (
        not np.isfinite(max_seconds) or max_seconds <= 0
    ):
        raise ValueError("max_seconds must be positive and finite, or None")
    if print_every is not None and (
        not isinstance(print_every, int) or isinstance(print_every, bool) or print_every <= 0
    ):
        raise ValueError("print_every must be positive or None")
    if len(W_0) < 2:
        raise ValueError("At least two factor matrices are required")

    observed_norm = np.linalg.norm(X_observed, "fro")
    if observed_norm == 0:
        raise ValueError("X_observed must have nonzero Frobenius norm")

    if X_clean is not None:
        if X_clean.shape != X_observed.shape:
            raise ValueError("X_clean and X_observed must have identical shapes")
        clean_norm = np.linalg.norm(X_clean, "fro")
        if clean_norm == 0:
            raise ValueError("X_clean must have nonzero Frobenius norm")

    # Time only the computations performed by PSGA, not optional monitoring.
    tic = time.perf_counter()
    W = project_factors(W_0, radius=radius, nonnegative=nonnegative)
    f, fidelity, penalty = compute_objective(W, X_observed, reg_lambda)
    if not np.isfinite(f):
        raise FloatingPointError("Initial objective is not finite")

    best_f = f
    W_best = [A.copy() for A in W]
    optimization_seconds = time.perf_counter() - tic

    history = {
        "iteration": [0],
        "loss": [f],
        "fidelity": [fidelity],
        "regularizer": [penalty],
        "best_loss": [best_f],
        "step_size": [],
        "optimization_time": [optimization_seconds],
        "rmse": [],
        "re": [],
        "observed_re": [],
    }

    def record_diagnostics():
        # Diagnostic only; excluded from reported optimization time.
        X_rec = reconstruct_matrix(W)
        if X_clean is not None:
            difference = X_rec - X_clean
            error = np.linalg.norm(difference, "fro")
            history["rmse"].append(error / np.sqrt(X_clean.size))
            history["re"].append(error / clean_norm)
        residual = X_rec - X_observed
        history["observed_re"].append(np.linalg.norm(residual, "fro") / observed_norm)

    record_diagnostics()

    k = 0
    stop_reason = "max_iter"
    while True:
        if max_iter is not None and k >= max_iter:
            stop_reason = "max_iter"
            break
        if max_seconds is not None and optimization_seconds >= max_seconds:
            stop_reason = "time_limit"
            break

        tic = time.perf_counter()
        G = compute_subgradient(W, X_observed, reg_lambda)
        g_norm = compute_tuple_norm(G)
        if not np.isfinite(g_norm):
            raise FloatingPointError(f"Nonfinite subgradient norm at iteration {k}")
        if g_norm == 0.0:
            optimization_seconds += time.perf_counter() - tic
            stop_reason = "zero_subgradient"
            print(f"Selected subgradient is zero at iteration {k}.")
            break

        alpha_k = get_step_size(step_method, k, alpha_0, k_0=k_0, q=q)
        W_new = [A - (alpha_k / g_norm) * G_k for A, G_k in zip(W, G)]
        W = project_factors(W_new, radius=radius, nonnegative=nonnegative)

        f, fidelity, penalty = compute_objective(W, X_observed, reg_lambda)
        if not np.isfinite(f):
            raise FloatingPointError(f"Nonfinite objective at iteration {k + 1}")

        if f < best_f:
            best_f = f
            W_best = [A.copy() for A in W]
        optimization_seconds += time.perf_counter() - tic

        # Excluded from timing: history, RMSE/RE, and console printing.
        history["iteration"].append(k + 1)
        history["loss"].append(f)
        history["fidelity"].append(fidelity)
        history["regularizer"].append(penalty)
        history["best_loss"].append(best_f)
        history["step_size"].append(alpha_k)
        history["optimization_time"].append(optimization_seconds)
        record_diagnostics()  # Iteration k+1: after the update.

        reached_iter_limit = max_iter is not None and (k + 1) >= max_iter
        reached_time_limit = max_seconds is not None and optimization_seconds >= max_seconds
        if print_every is not None and (
            (k + 1) % print_every == 0 or reached_iter_limit or reached_time_limit
        ):
            print(
                f"{step_method:7s} | iter {k + 1:6d} | t = {optimization_seconds:6.2f}s | "
                f"f = {f:.6f} | best = {best_f:.6f}"
            )

        k += 1

    history["optimization_seconds"] = optimization_seconds
    history["stop_reason"] = stop_reason
    return W, W_best, history


if __name__ == "__main__":
    # Small independent test: no CBCL files required.
    rng = np.random.default_rng(42)
    X = rng.normal(size=(5, 4))
    W0 = [rng.normal(size=(3, 4)), rng.normal(size=(5, 3))]

    W_final, W_best, history = projected_subgradient_method(
        X_observed=X,
        W_0=W0,
        reg_lambda=0.1,
        step_method="Pol",
        alpha_0=0.01,
        max_iter=10,
        print_every=None,
    )

    assert len(history["loss"]) == 11
    assert len(history["step_size"]) == 10
    assert all(A.shape == B.shape for A, B in zip(W0, W_final))
    assert history["best_loss"][-1] <= history["loss"][0]
    assert abs(compute_objective(W_best, X, 0.1)[0] - history["best_loss"][-1]) < 1e-10

    # Diagnostics must match the actual reconstructed matrices.
    _, _, h_clean = projected_subgradient_method(
        X_observed=X, W_0=W0, reg_lambda=0.1,
        step_method="Pol", alpha_0=0.01, max_iter=10,
        print_every=None, X_clean=X + 0.2,
    )
    assert len(h_clean["rmse"]) == len(h_clean["loss"]) == 11
    assert len(h_clean["re"]) == 11
    assert abs(h_clean["rmse"][0] - np.sqrt(np.mean(
        (W0[1] @ W0[0] - (X + 0.2)) ** 2
    ))) < 1e-12
    assert len(history["rmse"]) == 0  # Backwards compatible if no X_clean.
    assert history["optimization_seconds"] >= 0.0
    assert h_clean["optimization_seconds"] >= 0.0

    # Time-budget stopping test.
    _, _, h_time = projected_subgradient_method(
        X_observed=X, W_0=W0, reg_lambda=0.1,
        step_method="Pol", alpha_0=0.01,
        max_iter=None, max_seconds=0.05,
        print_every=None, X_clean=X + 0.2,
    )
    assert h_time["stop_reason"] == "time_limit"
    assert h_time["optimization_seconds"] >= 0.05
    assert len(h_time["optimization_time"]) == len(h_time["rmse"])

    projected = project_factors(W0, radius=1.0, nonnegative=True)
    assert all(np.min(A) >= 0 for A in projected)
    assert compute_tuple_norm(projected) <= 1.0 + 1e-12

    print(f"Initial objective: {history['loss'][0]:.6f}")
    print(f"Final objective:   {history['loss'][-1]:.6f}")
    print(f"Best objective:    {history['best_loss'][-1]:.6f}")
    print("Tests passed.")