import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)


def inverse(A):
    """Gauss-Jordan with partial pivoting."""
    A = np.array(A, dtype=float)
    n = A.shape[0]
    M = np.hstack([A, np.eye(n)])
    for c in range(n):
        p = c + np.argmax(np.abs(M[c:, c]))
        M[[c, p]] = M[[p, c]]
        M[c] /= M[c, c]
        for i in range(n):
            if i != c:
                M[i] -= M[i, c] * M[c]
    return M[:, n:]


def dual_basis(P):
    return inverse(P)


def vandermonde(t, d):
    return np.asarray(t, dtype=float)[:, None] ** np.arange(d + 1)


def poly_eval(coef, x):
    return vandermonde(x, len(coef) - 1) @ coef


# Dual basis of a random basis
P = rng.normal(size=(5, 5))
Rows = dual_basis(P)
x = rng.normal(size=5)
print("r_i b_j = I:", np.allclose(Rows @ P, np.eye(5)))
print("x = sum (r_i x) b_i:", np.allclose(sum((Rows[i] @ x) * P[:, i] for i in range(5)), x))

# Lagrange polynomials: V L = I  =>  columns of V^{-1}
t = np.array([-1.0, 0.0, 1.0])
L = inverse(vandermonde(t, 2))
print("Lagrange coefficients (columns, basis 1, t, t^2):\n", L)
print("Example 8.9:", np.allclose(L, np.array([[0, 1, 0], [-0.5, 0, 0.5], [0.5, -1, 0.5]])))


def interpolate(f, nodes):
    Lk = inverse(vandermonde(nodes, len(nodes) - 1))
    return Lk @ f(nodes)


fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
cases = [(lambda s: np.sin(3 * s), np.linspace(-1, 1, 9), r"$\sin 3t$, 9 nodes", "sin(3t)"),
         (lambda s: 1 / (1 + s**2), np.linspace(-5, 5, 21), r"$1/(1+t^2)$, 21 nodes", "1/(1+t^2)")]
for ax, (f, nodes, title, name) in zip(axes, cases):
    s = np.linspace(nodes[0], nodes[-1], 1000)
    p = interpolate(f, nodes)
    ax.plot(s, f(s), label="$f$")
    ax.plot(s, poly_eval(p, s), "--", label="$p$")
    ax.plot(nodes, f(nodes), "ko", ms=4)
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    print(f"{name}: max |f - p| = {np.max(np.abs(f(s) - poly_eval(p, s))):.3e}")
axes[1].set_ylim(-1, 2)
fig.tight_layout()
fig.savefig("plots/p12_interpolation.png", dpi=150)

# Runge: large oscillations of p near t = +-5, error grows with the number of nodes
