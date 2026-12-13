import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

SQUARE = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]], dtype=float)
F_SHAPE = np.array([[0.2, 0.1], [0.4, 0.1], [0.4, 0.45], [0.65, 0.45], [0.65, 0.6],
                    [0.4, 0.6], [0.4, 0.75], [0.8, 0.75], [0.8, 0.9], [0.2, 0.9], [0.2, 0.1]])
GRID = [np.array([[t, 0], [t, 1]]) for t in (0.25, 0.5, 0.75)] + \
       [np.array([[0, t], [1, t]]) for t in (0.25, 0.5, 0.75)]


def plot_transformation(A, ax=None, title=None):
    A = np.asarray(A, dtype=float)
    if ax is None:
        ax = plt.gca()
    for g in GRID:
        ax.plot(*g.T, color="lightgray", lw=0.8)
        ax.plot(*(g @ A.T).T, color="tab:blue", lw=0.8, alpha=0.5)
    ax.plot(*SQUARE.T, "k--", lw=1)
    ax.plot(*F_SHAPE.T, color="gray", lw=2)
    img = SQUARE @ A.T
    ax.fill(*img.T, color="tab:blue", alpha=0.2)
    ax.plot(*img.T, color="tab:blue", lw=1.5)
    ax.plot(*(F_SHAPE @ A.T).T, color="tab:orange", lw=2)
    ax.arrow(0, 0, *A[:, 0], color="tab:red", width=0.02, length_includes_head=True)
    ax.arrow(0, 0, *A[:, 1], color="tab:green", width=0.02, length_includes_head=True)
    ax.axhline(0, color="k", lw=0.5)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_aspect("equal")
    if title:
        ax.set_title(title)
    return ax


def shoelace(P):
    x, y = P[:, 0], P[:, 1]
    return 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)


mats = {
    "stretch": np.array([[2, 0], [0, 1]]),
    "rotation": np.array([[0, -1], [1, 0]]),
    "reflection": np.array([[1, 0], [0, -1]]),
    "shear": np.array([[1, 1], [0, 1]]),
    "singular": np.array([[1, 2], [2, 4]]),
    "figure 4": np.array([[3, 1], [1, 2]]),
}

fig, axes = plt.subplots(2, 3, figsize=(13, 9))
for ax, (name, A) in zip(axes.ravel(), mats.items()):
    plot_transformation(A, ax, name)
fig.tight_layout()
fig.savefig("plots/p6_transformations.png", dpi=150)

corners = SQUARE[:-1]
for name, A in mats.items():
    area = shoelace(corners @ A.T)
    print(f"{name:10s}: area = {area:6.2f}, det = {np.linalg.det(A):6.2f}")
