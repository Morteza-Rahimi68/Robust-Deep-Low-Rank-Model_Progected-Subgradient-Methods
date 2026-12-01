"""Exact rank-r nonnegative synthetic observation and balanced warm starts.

Factor indexing: W=[W_1,...,W_N], W_k has shape (d_k,d_{k-1}).
Equal hidden widths d_1=...=d_{N-1}=r are required for this experiment.
Feasible set: X = W_+ (elementwise nonnegative factor tuples).
"""
import numpy as np


def _random_nonnegative_orthonormal(dim, r, rng):
    """Return M in R_+^{dim x r} with M^T M = I_r (disjoint-support unit columns)."""
    M = np.zeros((dim, r), dtype=np.float64)
    perm = rng.permutation(dim)
    chunks = np.array_split(perm, r)
    for j, rows in enumerate(chunks):
        vals = rng.uniform(0.2, 1.0, size=len(rows))
        M[rows, j] = vals / np.linalg.norm(vals)
    return M


def generate_exact_ground_truth(dims, seed=42):
    """Return exact nonnegative X_tilde = U diag(s) V^T and a balanced W^* in W_+."""
    if len(dims) < 3:
        raise ValueError('N must be >= 2')
    n, r, m = dims[0], dims[1], dims[-1]
    N = len(dims) - 1
    if any(d != r for d in dims[1:-1]):
        raise ValueError('This exact synthetic generator requires equal hidden widths')
    if r > min(m, n):
        raise ValueError('r must be <= min(m, n)')

    rng = np.random.default_rng(seed)
    U = _random_nonnegative_orthonormal(m, r, rng)
    V = _random_nonnegative_orthonormal(n, r, rng)
    s = np.linspace(5.0, 1.0, r)
    D = np.diag(s ** (1.0 / N))

    Wstar = [D @ V.T] + [D.copy() for _ in range(N - 2)] + [U @ D]
    X = Wstar[0].copy()
    for layer in Wstar[1:]:
        X = layer @ X
    return X, Wstar


def initialize_factors(X_tilde, W_tilde, dims, init_method='near_optimum',
                       noise_level=0.1, nonnegative=True, seed=100):
    """Perturb exact balanced factors or generate independent factors in W_+."""
    rng = np.random.default_rng(seed)
    N = len(dims) - 1

    if init_method in ('near_optimum', 'perturbed'):
        if len(W_tilde) != N:
            raise ValueError('factor count does not match dims')
        factors = [w.copy() + noise_level * rng.standard_normal(w.shape) for w in W_tilde]

    elif init_method in ('svd', 'perturbed_svd'):
        U, singular_values, Vt = np.linalg.svd(X_tilde, full_matrices=False)
        r = dims[1]
        if len(W_tilde) != N:
            raise ValueError('factor count does not match dims')
        U_r = U[:, :r].copy()
        Vt_r = Vt[:r, :].copy()
        for j in range(r):
            if np.sum(np.maximum(-U_r[:, j], 0.0)) > np.sum(np.maximum(U_r[:, j], 0.0)):
                U_r[:, j] = -U_r[:, j]
                Vt_r[j, :] = -Vt_r[j, :]
        D = np.diag(np.maximum(singular_values[:r], 0.0) ** (1.0 / N))
        factors = [D @ Vt_r] + [D.copy() for _ in range(N - 2)] + [U_r @ D]
        if init_method == 'perturbed_svd':
            factors = [w + noise_level * rng.standard_normal(w.shape) for w in factors]

    elif init_method == 'random':
        scale = (np.linalg.norm(X_tilde, 'fro') / np.sqrt(dims[0] * dims[-1])) ** (1.0 / N)
        if nonnegative:
            factors = [scale * rng.uniform(0.0, 1.0, size=(dims[k + 1], dims[k])) for k in range(N)]
        else:
            factors = [scale * rng.standard_normal((dims[k + 1], dims[k])) for k in range(N)]

    else:
        raise ValueError('Unknown initialization method: ' + str(init_method))

    if nonnegative:
        factors = [np.maximum(0.0, w) for w in factors]

    return factors