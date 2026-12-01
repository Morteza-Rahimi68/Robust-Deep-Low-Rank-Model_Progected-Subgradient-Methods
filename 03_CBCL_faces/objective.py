"""RDMF objective and a selected subgradient for deep matrix factorization.

Factors are stored as W = [W_1, ..., W_N], and their product is W_N ... W_1.
The fidelity is the ENTRYWISE L1 norm; Gram penalties use UNSQUARED
Frobenius norms. This version is for unconstrained (possibly signed) factors.
"""

import numpy as np


def reconstruct_matrix(W):
    """Compute W_N ... W_1 from the list [W_1, ..., W_N]."""
    X = W[0]
    for W_k in W[1:]:
        X = W_k @ X
    return X


def compute_objective(W, X_observed, reg_lambda):
    """Return (full objective, L1 fidelity, weighted balancing penalty)."""
    if reg_lambda < 0:
        raise ValueError("reg_lambda must be nonnegative")

    X_rec = reconstruct_matrix(W)
    if X_rec.shape != X_observed.shape:
        raise ValueError("Reconstruction and observation have different shapes")

    fidelity = np.sum(np.abs(X_rec - X_observed))

    regularizer = 0.0
    for k in range(len(W) - 1):
        B_k = W[k + 1].T @ W[k + 1] - W[k] @ W[k].T
        regularizer += np.linalg.norm(B_k, ord="fro")
    regularizer *= reg_lambda

    return fidelity + regularizer, fidelity, regularizer


def compute_subgradient(W, X_observed, reg_lambda):
    """Return one valid Fréchet subgradient block for each W_k.

    For the entrywise L1 norm, sign(0) = 0 selects a valid subgradient.
    For a zero Gram residual, U_k = 0 is a valid selection from the unit ball.
    For a nonzero Gram residual, U_k = B_k / ||B_k||_F.

    No numerical tolerance is used to decide whether a Gram residual is zero:
    selecting U_k = 0 at a small but nonzero B_k would generally not be an
    exact subgradient of the unsquared Frobenius norm.
    """
    if reg_lambda < 0:
        raise ValueError("reg_lambda must be nonnegative")

    N = len(W)
    if N < 2:
        raise ValueError("RDMF requires at least two factors")

    # Right products: R[k] = W_{k} ... W_1, with R[0] = identity.
    R = [np.eye(W[0].shape[1])]
    for k in range(1, N):
        R.append(W[k - 1] @ R[k - 1])

    # Left products: L[k] = W_N ... W_{k+2}, with L[N-1] = identity.
    L = [None] * N
    L[N - 1] = np.eye(W[-1].shape[0])
    for k in range(N - 2, -1, -1):
        L[k] = L[k + 1] @ W[k + 1]

    X_rec = W[-1] @ R[-1]
    if X_rec.shape != X_observed.shape:
        raise ValueError("Reconstruction and observation have different shapes")
    S = np.sign(X_rec - X_observed)

    # Fidelity subgradient with respect to each factor.
    G = [L[k].T @ S @ R[k].T for k in range(N)]

    # Balancing-penalty subgradient.
    for k in range(N - 1):
        B_k = W[k + 1].T @ W[k + 1] - W[k] @ W[k].T
        norm_B = np.linalg.norm(B_k, ord="fro")
        if norm_B > 0.0:
            U_k = B_k / norm_B
            G[k] -= 2.0 * reg_lambda * (U_k @ W[k])
            G[k + 1] += 2.0 * reg_lambda * (W[k + 1] @ U_k)
        # At B_k = 0, choose U_k = 0 (so there is no contribution).

    return G


def compute_tuple_norm(G):
    """Frobenius product-space norm of the factor/subgradient tuple."""
    return np.sqrt(sum(np.sum(G_k ** 2) for G_k in G))


if __name__ == "__main__":
    # A small numerical check; no dataset is needed.
    rng = np.random.default_rng(42)
    W = [rng.normal(size=(3, 4)),
         rng.normal(size=(2, 3)),
         rng.normal(size=(5, 2))]
    X_observed = rng.normal(size=(5, 4))
    reg_lambda = 0.2

    f, fidelity, regularizer = compute_objective(W, X_observed, reg_lambda)
    G = compute_subgradient(W, X_observed, reg_lambda)
    print(f"Full objective: {f:.6f}")
    print(f"L1 fidelity: {fidelity:.6f}")
    print(f"Balancing penalty: {regularizer:.6f}")
    print("Factor shapes:", [A.shape for A in W])
    print("Subgradient shapes:", [A.shape for A in G])
    print(f"Subgradient norm: {compute_tuple_norm(G):.6f}")

    # Check the derivative at a point where all terms are differentiable.
    H = [rng.normal(size=A.shape) for A in W]
    h = 1e-6
    W_plus = [A + h * D for A, D in zip(W, H)]
    W_minus = [A - h * D for A, D in zip(W, H)]
    f_plus = compute_objective(W_plus, X_observed, reg_lambda)[0]
    f_minus = compute_objective(W_minus, X_observed, reg_lambda)[0]
    finite_difference = (f_plus - f_minus) / (2 * h)
    inner_product = sum(np.sum(A * D) for A, D in zip(G, H))
    relative_error = abs(finite_difference - inner_product) / max(1.0, abs(finite_difference))
    print(f"Finite-difference relative error: {relative_error:.2e}")
    assert relative_error < 1e-5

    # Check a point where both L1 residual and Gram residual vanish.
    W_balanced = [np.array([[1., 0., 0.], [0., 2., 0.]]),
                  np.array([[1., 0.], [0., 2.], [0., 0.], [0., 0.]])]
    X_exact = reconstruct_matrix(W_balanced)
    G_zero = compute_subgradient(W_balanced, X_exact, reg_lambda)
    assert compute_tuple_norm(G_zero) == 0.0
    print("Tests passed.")
