import numpy as np
import matplotlib.pyplot as plt

# Unit circles
t = np.linspace(0, 2 * np.pi, 2000)
c, s = np.cos(t), np.sin(t)
l1 = np.abs(c) + np.abs(s)
linf = np.maximum(np.abs(c), np.abs(s))

fig, ax = plt.subplots(figsize=(5, 5))
ax.plot(c / l1, s / l1, label=r"$\|x\|_1 = 1$")
ax.plot(c, s, label=r"$\|x\|_2 = 1$")
ax.plot(c / linf, s / linf, label=r"$\|x\|_\infty = 1$")
ax.set_aspect("equal")
ax.grid(alpha=0.3)
ax.legend()
fig.savefig("plots/unit_circles.png", dpi=150, bbox_inches="tight")

# Extreme values on 10 000 unit vectors
theta = np.linspace(0, 2 * np.pi, 10_000, endpoint=False)
U = np.column_stack([np.cos(theta), np.sin(theta)])
norm1 = np.sum(np.abs(U), axis=1)
norminf = np.max(np.abs(U), axis=1)

print(f"||u||_1  : min = {norm1.min():.6f}, max = {norm1.max():.6f}   (1, sqrt(2) = {np.sqrt(2):.6f})")
print(f"||u||_inf: min = {norminf.min():.6f}, max = {norminf.max():.6f}   (1/sqrt(2) = {1 / np.sqrt(2):.6f}, 1)")
