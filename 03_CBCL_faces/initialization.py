"""Balanced SVD initialization for unconstrained deep matrix factorization."""

import numpy as np

from objective import reconstruct_matrix


def initialize_factors(X_observed, depth=3, rank=10):
    """Return [W_1, ..., W_N] with balanced Gram matrices.

    Every hidden dimension equals ``rank``. The factor product is the
    rank-r truncated SVD of X_observed (up to floating-point error).
    """
    if not isinstance(depth, int) or isinstance(depth, bool) or depth < 2:
        raise ValueError("depth must be an integer at least 2")
    if not isinstance(rank, int) or isinstance(rank, bool) or rank < 1 or rank > min(X_observed.shape):
        raise ValueError("rank must be between 1 and min(X_observed.shape)")

    U, singular_values, Vt = np.linalg.svd(X_observed, full_matrices=False)
    D = np.diag(singular_values[:rank] ** (1.0 / depth))

    W = [D @ Vt[:rank, :]]  # W_1 has shape (r, n).
    for _ in range(depth - 2):
        W.append(D.copy())   # Middle factors have shape (r, r).
    W.append(U[:, :rank] @ D)  # W_N has shape (m, r).
    return W


if __name__ == "__main__":
    # Small tests: works for different depths and rectangular matrices.
    rng = np.random.default_rng(42)
    X = rng.normal(size=(7, 5))
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    X_rank3 = (U[:, :3] * s[:3]) @ Vt[:3, :]

    for N in (2, 3, 4):
        W = initialize_factors(X, depth=N, rank=3)
        X_init = reconstruct_matrix(W)

        product_error = np.linalg.norm(X_init - X_rank3, "fro")
        gram_error = max(
            np.linalg.norm(W[k + 1].T @ W[k + 1] - W[k] @ W[k].T, "fro")
            for k in range(N - 1)
        )

        assert product_error < 1e-10
        assert gram_error < 1e-10
        print(f"N={N}: product error={product_error:.2e}, Gram error={gram_error:.2e}")

    print("Tests passed.")


def initialize_random_near_svd(X_observed, depth=3, rank=10, error=0.1, seed=123, W_reference=None):
    """Random factors at relative factor-space distance `error` from balanced SVD.

    ||W_random - W_svd|| / ||W_svd|| = error, using the product-space
    Frobenius norm of the factor tuple. Only X_observed is used.
    The true optimizer is unknown: this is NOT a perturbation of a known
    global minimizer of the robust loss.
    """
    if not np.isfinite(error) or error < 0:
        raise ValueError("error must be nonnegative and finite")

    W_svd = (initialize_factors(X_observed, depth=depth, rank=rank)
             if W_reference is None else W_reference)
    rng = np.random.default_rng(seed)
    noise = [rng.standard_normal(A.shape) for A in W_svd]
    size_svd = np.sqrt(sum(np.sum(A*A) for A in W_svd))
    size_noise = np.sqrt(sum(np.sum(E*E) for E in noise))
    if size_svd == 0:
        raise ValueError("Observed matrix is zero; relative factor distance undefined")
    scale = error * size_svd / size_noise
    return [A + scale*E for A, E in zip(W_svd, noise)]
