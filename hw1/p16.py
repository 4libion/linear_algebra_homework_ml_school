import time
import numpy as np

rng = np.random.default_rng(0)


def lu(A):
    U = np.array(A, dtype=float)
    n = U.shape[0]
    L = np.eye(n)
    for k in range(n - 1):
        L[k + 1:, k] = U[k + 1:, k] / U[k, k]
        U[k + 1:, k:] -= np.outer(L[k + 1:, k], U[k, k:])
    return L, np.triu(U)


def solve_lu(L, U, b):
    n = len(b)
    y = np.zeros(n)
    for i in range(n):
        y[i] = b[i] - L[i, :i] @ y[:i]
    x = np.zeros(n)
    for i in reversed(range(n)):
        x[i] = (y[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i]
    return x


# Example 6.107
A = np.array([[2, 1, 1], [4, 3, 3], [8, 7, 9]])
L, U = lu(A)
print("L =\n", L, "\nU =\n", U)
print("x =", solve_lu(L, U, np.array([5, 13, 31])))

ok = True
for _ in range(10):
    A = rng.normal(size=(6, 6))
    b = rng.normal(size=6)
    L, U = lu(A)
    ok &= np.allclose(L @ U, A) and np.allclose(solve_lu(L, U, b), np.linalg.solve(A, b))
print("random 6x6: LU = A, solve_lu = np.linalg.solve:", ok)

# No pivoting
A = np.array([[1e-17, 1.0], [1.0, 1.0]])
b = np.array([1.0, 2.0])
L, U = lu(A)
print("no pivoting:  ", solve_lu(L, U, b))
L, U = lu(A[[1, 0]])
print("rows swapped: ", solve_lu(L, U, b[[1, 0]]))
# l21 = 1e17, u22 = 1 - 1e17 = -1e17 in floating point: the entry a22 = 1 is lost, x1 = 0

# Sherman-Morrison: (A + u u^T)^{-1} = A^{-1} - A^{-1} u u^T A^{-1} / (1 + u^T A^{-1} u)
X = rng.normal(size=(200, 50))
new_rows = rng.normal(size=(100, 50))

t0 = time.perf_counter()
Ainv = np.linalg.inv(X.T @ X)
for r in new_rows:
    Au = Ainv @ r
    Ainv -= np.outer(Au, Au) / (1 + r @ Au)
t1 = time.perf_counter()

Xs = X.copy()
for r in new_rows:
    Xs = np.vstack([Xs, r])
    Ainv_full = np.linalg.inv(Xs.T @ Xs)
t2 = time.perf_counter()

print("Sherman-Morrison = from scratch:", np.allclose(Ainv, Ainv_full))
print(f"Sherman-Morrison {1e3 * (t1 - t0):.2f} ms, from scratch {1e3 * (t2 - t1):.2f} ms")
