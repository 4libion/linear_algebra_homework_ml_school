import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

m, n = 200, 300
xx, yy = np.meshgrid(np.linspace(0, 10, n), np.linspace(0, 10, m))
A = np.sin(xx) * np.cos(yy) + xx / 10 + 0.1 * rng.normal(size=(m, n))

U, s, Vt = np.linalg.svd(A, full_matrices=False)

fig, ax = plt.subplots(figsize=(6, 4))
ax.semilogy(s, ".-")
ax.set_xlabel("$i$")
ax.set_ylabel(r"$\sigma_i$")
ax.grid(alpha=0.3, which="both")
fig.savefig("plots/p10_singular_values.png", dpi=150, bbox_inches="tight")


def rank_k(U, s, Vt, k):
    return (U[:, :k] * s[:k]) @ Vt[:k]


ks = [1, 5, 20, 50]
fig, axes = plt.subplots(1, len(ks) + 1, figsize=(18, 3.2))
axes[0].imshow(A, cmap="gray")
axes[0].set_title("A")
print(f"{'k':>3} {'||A - A_k||_F':>14} {'sqrt(sum s_i^2, i>k)':>21} {'storage':>8}")
for ax, k in zip(axes[1:], ks):
    Ak = rank_k(U, s, Vt, k)
    ax.imshow(Ak, cmap="gray")
    ax.set_title(f"$k = {k}$")
    err = np.linalg.norm(A - Ak)
    tail = np.sqrt(np.sum(s[k:] ** 2))
    print(f"{k:3d} {err:14.6f} {tail:21.6f} {k * (m + n + 1) / (m * n):8.4f}")
for ax in axes:
    ax.axis("off")
fig.savefig("plots/p10_rank_k.png", dpi=150, bbox_inches="tight")

print("||A||_2 = sigma_1:", np.isclose(np.linalg.norm(A, 2), s[0]))
print("||A||_F^2 = sum sigma_i^2:", np.isclose(np.linalg.norm(A) ** 2, np.sum(s**2)))
