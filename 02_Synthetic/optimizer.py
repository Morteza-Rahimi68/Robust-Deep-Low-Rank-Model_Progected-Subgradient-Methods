"""Normalized PSGA for RDMF/RDNMF. One pass; no final-iterate reference or trace storage."""
import time
import numpy as np
from objective import (compute_objective, compute_subgradient,
                       compute_tuple_norm, project_onto_X, reconstruct_matrix)
from step_sizes import get_step_size
from geometry import orbit_distance


def projected_subgradient_method(X_tilde, W_0, reg_lambda, step_method,
        alpha_0, k_0=2, q=0.996, max_iter=10000, nonnegative=True,
        normalize_subgrad=True, tol=1e-14, W_star=None,
        orbit_track_until=2000, orbit_stride=1, orbit_sweeps=12):
    """Return final factors and histories indexed by actual iterate W^k (k=0,..,max_iter).

    Optional orbit estimate uses orthogonal Procrustes diagnostics (valid for
    unconstrained RDMF, nonnegative=False) and does not affect the PSGA trajectory.
    """
    W = project_onto_X(
        [np.array(w, dtype=float, copy=True) for w in W_0],
        nonnegative=nonnegative,
    )
    norm_X = np.linalg.norm(X_tilde, 'fro')
    if not norm_X:
        raise ValueError('X_tilde must have nonzero Frobenius norm')

    history = {k: [] for k in (
        'iteration', 'loss', 'fidelity', 'regularizer',
        'relative_product_error', 'absolute_product_error',
        'orbit_distance_est', 'step_size', 'subgradient_norm',
        'elapsed_sec', 'algorithm_elapsed_sec',
    )}
    gauge = None
    start = time.perf_counter()
    diagnostic_elapsed = 0.0
    reason = 'max_iter'

    for k in range(max_iter + 1):
        f, fidelity, penalty = compute_objective(W, X_tilde, reg_lambda)
        product_error = np.linalg.norm(reconstruct_matrix(W) - X_tilde, 'fro')
        history['iteration'].append(k)
        history['loss'].append(float(f))
        history['fidelity'].append(float(fidelity))
        history['regularizer'].append(float(penalty))
        history['relative_product_error'].append(float(product_error / norm_X))
        history['absolute_product_error'].append(float(product_error))

        if W_star is not None and k <= orbit_track_until and k % orbit_stride == 0:
            diag_start = time.perf_counter()
            d, gauge = orbit_distance(
                W, W_star, Q_start=gauge, sweeps=orbit_sweeps, nonnegative=nonnegative
            )
            diagnostic_elapsed += time.perf_counter() - diag_start
            history['orbit_distance_est'].append(d)
        else:
            history['orbit_distance_est'].append(float('nan'))

        history['elapsed_sec'].append(time.perf_counter() - start)
        history['algorithm_elapsed_sec'].append(
            time.perf_counter() - start - diagnostic_elapsed
        )

        if k == max_iter:
            break

        G = compute_subgradient(W, X_tilde, reg_lambda, eps=1e-15)
        gn = compute_tuple_norm(G)
        if not np.isfinite(gn):
            reason = 'invalid_subgradient'
            break
        if gn <= tol:
            reason = 'zero_selected_subgradient'
            break

        # Step k+1 maps W^k -> W^{k+1} (1-indexed step schedule)
        alpha = get_step_size(step_method, k + 1, alpha_0, k_0=k_0, q=q)
        history['step_size'].append(float(alpha))
        history['subgradient_norm'].append(float(gn))

        scale = alpha / gn if normalize_subgrad else alpha
        W = project_onto_X(
            [wk - scale * gk for wk, gk in zip(W, G)],
            nonnegative=nonnegative,
        )
        if not all(np.all(np.isfinite(w)) for w in W):
            reason = 'nonfinite_iterate'
            break

    history['step_size'].append(float('nan'))
    history['subgradient_norm'].append(float('nan'))
    history['status'] = reason
    return W, history