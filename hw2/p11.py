import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

C = np.array([[3.0, 1.5], [1.5, 1.0]])
X = rng.multivariate_normal([2, -1], C, size=500)
N = len(X)
Xc = X - X.mean(axis=0)

# Eigenvectors of S vs right singular vectors of X
S = Xc.T @ Xc / N
lam, Q = np.linalg.eigh(S)
lam, Q = lam[::-1], Q[:, ::-1]
_, sig, Vt = np.linalg.svd(Xc, full_matrices=False)
print("lambda =", lam)
print("q_i = +-v_i:", all(np.isclose(abs(Q[:, i] @ Vt[i]), 1) for i in range(2)))
print("lambda_i = sigma_i^2 / N:", np.allclose(lam, sig**2 / N))
lamC, QC = np.linalg.eigh(C)
print("eigenvalues of C =", lamC[::-1])
print("|cos(q_i, eigvec_i(C))| =", np.round(np.abs(np.sum(Q * QC[:, ::-1], axis=0)), 4))
print(f"explained by PC1: {lam[0] / lam.sum():.4f}")

# Projection onto PC1
q1 = Q[:, 0]
proj = np.outer(Xc @ q1, q1)
err = np.mean(np.sum((Xc - proj) ** 2, axis=1))
print(f"average reconstruction error = {err:.6f}, lambda_2 = {lam[1]:.6f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax in axes:
    ax.scatter(*Xc.T, s=6, alpha=0.4)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
for i, col in enumerate(["tab:red", "tab:green"]):
    d = np.sqrt(lam[i]) * Q[:, i]
    axes[0].arrow(0, 0, *d, color=col, width=0.05, length_includes_head=True,
                  label=rf"$\sqrt{{\lambda_{i + 1}}}\, q_{i + 1}$")
axes[0].legend()
axes[1].scatter(*proj.T, s=6, color="tab:red", label=r"projection onto $q_1$")
axes[1].legend()
fig.savefig("plots/p11_pca.png", dpi=150, bbox_inches="tight")

# Data near a 2-dimensional subspace of R^10
Y = rng.normal(size=(500, 2)) @ rng.normal(size=(2, 10))
Y = Y + 0.05 * rng.normal(size=(500, 10))
Yc = Y - Y.mean(axis=0)
ev = np.linalg.eigh(Yc.T @ Yc / len(Yc))[0][::-1]
print("eigenvalues (R^10):", np.array2string(ev, precision=4))

fig, ax = plt.subplots(figsize=(6, 4))
ax.semilogy(np.arange(1, 11), ev, "o-")
ax.set_xlabel("$i$")
ax.set_ylabel(r"$\lambda_i$")
ax.grid(alpha=0.3, which="both")
fig.savefig("plots/p11_eigenvalues_r10.png", dpi=150, bbox_inches="tight")
# 2 large eigenvalues, 8 of size ~0.05^2 = 0.0025 (noise)  =>  essentially 2-dimensional
