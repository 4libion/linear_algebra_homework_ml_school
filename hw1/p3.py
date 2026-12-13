import numpy as np

rng = np.random.default_rng(0)


def rref(A, tol=1e-10):
    R = np.array(A, dtype=float)
    m, n = R.shape
    pivots = []
    r = 0
    for c in range(n):
        if r == m:
            break
        p = r + np.argmax(np.abs(R[r:, c]))
        if abs(R[p, c]) < tol:
            R[r:, c] = 0.0
            continue
        R[[r, p]] = R[[p, r]]
        R[r] = R[r] / R[r, c]
        for i in range(m):
            if i != r:
                R[i] = R[i] - R[i, c] * R[r]
        pivots.append(c)
        r += 1
    R[np.abs(R) < tol] = 0.0
    return R, pivots


def rank(A):
    return len(rref(A)[1])


def null_space_basis(A):
    R, pivots = rref(A)
    n = R.shape[1]
    free = [j for j in range(n) if j not in pivots]
    basis = []
    for f in free:
        v = np.zeros(n)
        v[f] = 1.0
        for i, p in enumerate(pivots):
            v[p] = -R[i, f]
        basis.append(v)
    return basis


def col_space_basis(A):
    A = np.asarray(A, dtype=float)
    return [A[:, p] for p in rref(A)[1]]


A = np.array([[1, 2, -1], [3, -1, 4]])
R, piv = rref(A)
print("rref(A) =\n", R, "\npivots:", piv)

F = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
R, piv = rref(F)
print("rref(F) =\n", R, "\npivots:", piv)

ok = True
for _ in range(20):
    A = rng.normal(size=(5, 7))
    N = null_space_basis(A)
    ok &= all(np.allclose(A @ v, 0) for v in N)
    ok &= rank(A) + len(N) == 7
    ok &= rank(A) == np.linalg.matrix_rank(A)
print("20 random 5x7:", ok)

A = rng.normal(size=(6, 4)) @ rng.normal(size=(4, 8))
N = null_space_basis(A)
print("6x8 rank 4: rank =", rank(A), ", dim null =", len(N),
      ", A v = 0:", all(np.allclose(A @ v, 0) for v in N))
