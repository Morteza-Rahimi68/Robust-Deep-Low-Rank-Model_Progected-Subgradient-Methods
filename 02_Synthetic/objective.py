import numpy as np


def reconstruct_matrix(W):
    """
    Computes the product X = W_N * W_{N-1} * ... * W_1.

    Parameters:
        W: List of N factor matrices [W_1, ..., W_N], where W_k in R^{d_k x d_{k-1}}
    Returns:
        X: Reconstructed matrix in R^{m x n}
    """
    X = W[0]
    for k in range(1, len(W)):
        X = W[k] @ X
    return X


def compute_objective(W, X_tilde, reg_lambda):
    """
    Computes the RDMF/RDNMF objective f(W) = l(W) + R(W).

    Parameters:
        W: List of N factor matrices [W_1, ..., W_N]
        X_tilde: Target observation matrix in R^{m x n}
        reg_lambda: Regularization parameter lambda >= 0
    Returns:
        f_val: Total objective value l(W) + R(W)
        l_val: Data-fidelity term ||W_N ... W_1 - X_tilde||_{1,1}
        R_val: Regularizer term R(W)
    """
    N = len(W)

    # 1. Data-fidelity term: l(W) = ||W_N ... W_1 - X_tilde||_{1,1}
    X_rec = reconstruct_matrix(W)
    l_val = np.sum(np.abs(X_rec - X_tilde))

    # 2. Balancedness regularizer: R(W) = lambda * sum_{k=1}^{N-1} ||W_{k+1}^T W_{k+1} - W_k W_k^T||_F
    R_val = 0.0
    if reg_lambda > 0.0 and N >= 2:
        for k in range(N - 1):
            D_k = (W[k + 1].T @ W[k + 1]) - (W[k] @ W[k].T)
            R_val += np.linalg.norm(D_k, 'fro')
        R_val *= reg_lambda

    f_val = l_val + R_val
    return f_val, l_val, R_val


def compute_subgradient(W, X_tilde, reg_lambda, eps=1e-12):
    """
    Computes a subgradient G = [G_1, ..., G_N] in partial f(W).

    Parameters:
        W: List of N factor matrices [W_1, ..., W_N]
        X_tilde: Target observation matrix in R^{m x n}
        reg_lambda: Regularization parameter lambda >= 0
        eps: Numerical threshold for zero Frobenius norm
    Returns:
        G: List of N subgradient matrices [G_1, ..., G_N] matching shapes of W
    """
    N = len(W)

    # --- Part 1: Subgradient of l(W) = ||W_N ... W_1 - X_tilde||_{1,1} ---
    # Prefix products: R_prods[k] = W_{k-1} ... W_1 (with R_prods[0] = I)
    R_prods = [None] * N
    R_prods[0] = np.eye(W[0].shape[1])
    for k in range(1, N):
        R_prods[k] = W[k - 1] @ R_prods[k - 1]

    # Full reconstruction X = W_N * (W_{N-1} ... W_1)
    X_rec = W[N - 1] @ R_prods[N - 1]

    # Subgradient of ||.||_{1,1} at residual E = X_rec - X_tilde
    S = np.sign(X_rec - X_tilde)

    # Suffix products: L_prods[k] = W_N ... W_{k+1} (with L_prods[N-1] = I)
    L_prods = [None] * N
    L_prods[N - 1] = np.eye(W[N - 1].shape[0])
    for k in range(N - 2, -1, -1):
        L_prods[k] = L_prods[k + 1] @ W[k + 1]

    # Assemble data-fidelity subgradient: G_k^{(l)} = L_k^T * S * R_k^T
    G = []
    for k in range(N):
        G_k = L_prods[k].T @ S @ R_prods[k].T
        G.append(G_k)

    # --- Part 2: Subgradient of R(W) ---
    if reg_lambda > 0.0 and N >= 2:
        for k in range(N - 1):
            D_k = (W[k + 1].T @ W[k + 1]) - (W[k] @ W[k].T)
            norm_D_k = np.linalg.norm(D_k, 'fro')

            if norm_D_k > eps:
                U_k = D_k / norm_D_k
                # Contribution to W_k (from -W_k W_k^T)
                G[k] -= 2.0 * reg_lambda * (U_k @ W[k])
                # Contribution to W_{k+1} (from +W_{k+1}^T W_{k+1})
                G[k + 1] += 2.0 * reg_lambda * (W[k + 1] @ U_k)

    return G


def compute_tuple_norm(T):
    """
    Computes the Euclidean (Frobenius) norm of a matrix tuple T = [T_1, ..., T_N]:
    ||T||_F = sqrt( sum_{k=1}^N ||T_k||_F^2 ).
    """
    return np.sqrt(sum(np.sum(T_k ** 2) for T_k in T))


def project_onto_X(W, nonnegative=True):
    """
    Euclidean projection of W = [W_1, ..., W_N] onto the feasible set X.

    Parameters:
        W: List of N factor matrices [W_1, ..., W_N]
        nonnegative: If True, projects onto X = W_+ via max(W_k, 0).
                     If False, X = W (unconstrained) and returns W unchanged.
    Returns:
        W_proj: Projected list of factor matrices
    """
    if nonnegative:
        return [np.maximum(0.0, W_k) for W_k in W]
    return W