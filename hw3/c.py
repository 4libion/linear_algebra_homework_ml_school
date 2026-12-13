import numpy as np
import matplotlib.pyplot as plt


def u(x):
    return x**3


du = 3.0
hs = 10.0 ** -np.arange(1, 13)

fwd = np.abs((u(1 + hs) - u(1)) / hs - du)
cen = np.abs((u(1 + hs) - u(1 - hs)) / (2 * hs) - du)

print(f"{'h':>8} {'forward':>12} {'central':>12}")
for h, ef, ec in zip(hs, fwd, cen):
    print(f"{h:8.0e} {ef:12.3e} {ec:12.3e}")

k = slice(0, 4)
print("slope forward:", round(np.polyfit(np.log10(hs[k]), np.log10(fwd[k]), 1)[0], 4))
print("slope central:", round(np.polyfit(np.log10(hs[k]), np.log10(cen[k]), 1)[0], 4))

fig, ax = plt.subplots(figsize=(6, 4.5))
ax.loglog(hs, fwd, "o-", label="forward")
ax.loglog(hs, cen, "s-", label="central")
ax.loglog(hs, 3 * hs, "--", color="gray", label=r"$3h$")
ax.loglog(hs, hs**2, ":", color="gray", label=r"$h^2$")
ax.set_xlabel("$h$")
ax.set_ylabel("error")
ax.grid(alpha=0.3, which="both")
ax.legend()
fig.savefig("plots/finite_differences.png", dpi=150, bbox_inches="tight")
