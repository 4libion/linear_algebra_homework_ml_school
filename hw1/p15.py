import time
import numpy as np

rng = np.random.default_rng(0)

# Reshaping
T = np.arange(24).reshape(2, 3, 4)
flat = T.reshape(-1)
print("T[i,j,k] = flat[12i+4j+k]:",
      all(T[i, j, k] == flat[12 * i + 4 * j + k] for i in range(2) for j in range(3) for k in range(4)))
U1 = T.reshape(2, 12)
U2 = T.transpose(1, 0, 2).reshape(3, 8)
print("rank T.reshape(2, 12) =", np.linalg.matrix_rank(U1))
print("rank T.transpose(1, 0, 2).reshape(3, 8) =", np.linalg.matrix_rank(U2))

# Table 1
A, B = rng.normal(size=(3, 4)), rng.normal(size=(4, 5))
C = rng.normal(size=(4, 4))
x, y = rng.normal(size=4), rng.normal(size=4)
checks = {
    "AB": np.allclose(np.einsum("ij,jk->ik", A, B), A @ B),
    "tr": np.isclose(np.einsum("ii->", C), np.trace(C)),
    "x.y": np.isclose(np.einsum("i,i->", x, y), x @ y),
    "outer": np.allclose(np.einsum("i,j->ij", x, y), np.outer(x, y)),
    "A^T": np.allclose(np.einsum("ij->ji", A), A.T),
    "x^T C y": np.isclose(np.einsum("i,ij,j->", x, C, y), x @ C @ y),
}
print("Table 1:", {k: bool(v) for k, v in checks.items()})

# Batches
Ab, Bb = rng.normal(size=(100, 4, 4)), rng.normal(size=(100, 4, 4))
t0 = time.perf_counter()
tr_e = np.einsum("bii->b", Ab)
prod_e = np.einsum("bij,bjk->bik", Ab, Bb)
t1 = time.perf_counter()
tr_l = np.array([np.trace(Ab[b]) for b in range(100)])
prod_l = np.array([Ab[b] @ Bb[b] for b in range(100)])
t2 = time.perf_counter()
print("batch traces:", np.allclose(tr_e, tr_l), " batch products:", np.allclose(prod_e, prod_l))
print(f"einsum {1e3 * (t1 - t0):.3f} ms, loop {1e3 * (t2 - t1):.3f} ms")

# Kronecker product
A, B, X = rng.normal(size=(3, 4)), rng.normal(size=(2, 5)), rng.normal(size=(4, 5))
print("vec(A X B^T) = kron(A, B) vec(X):",
      np.allclose((A @ X @ B.T).reshape(-1), np.kron(A, B) @ X.reshape(-1)))
n = 100
print(f"n = {n}: kron(A, B) stores n^4 = {n**4:.0e} numbers ({8 * n**4 / 1e6:.0f} MB),"
      f" kron @ vec(X): n^4 = {n**4:.0e} mult., A @ X @ B.T: 2n^3 = {2 * n**3:.0e} mult.")

# Rank one tensors
def rank_one(u, v, w):
    return np.einsum("i,j,k->ijk", u, v, w)


u, v, w = rng.normal(size=3), rng.normal(size=4), rng.normal(size=5)
T = rank_one(u, v, w)
print("T[:, :, k] = w_k u v^T:", all(np.allclose(T[:, :, k], w[k] * np.outer(u, v)) for k in range(5)))
