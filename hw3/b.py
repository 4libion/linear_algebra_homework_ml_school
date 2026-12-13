import numpy as np

rng = np.random.default_rng(0)


def numerical_jacobian(F, x, h=1e-6):
    x = np.asarray(x, dtype=float)
    m = np.atleast_1d(F(x)).size
    J = np.empty((m, x.size))
    for j in range(x.size):
        e = np.zeros_like(x)
        e[j] = h
        J[:, j] = (np.atleast_1d(F(x + e)) - np.atleast_1d(F(x - e))) / (2 * h)
    return J


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# Problem 7(a)
def F7a(v):
    x, y = v
    return np.array([x + y**2, x * y])


def DF7a(v):
    x, y = v
    return np.array([[1.0, 2 * y], [y, x]])


# Problem 7(c)
W = np.array([[1.0, 2.0], [-1.0, 1.0]])
b = np.array([-3.0, 0.0])


def f7c(x):
    return sigmoid(W @ x + b)


def Df7c(x):
    s = sigmoid(W @ x + b)
    return np.diag(s * (1 - s)) @ W


# Problem 8(c)
y = 1.0


def L(w, x):
    return (sigmoid(w @ x) - y) ** 2


def grad_L(w, x):
    p = sigmoid(w @ x)
    return 2 * (p - y) * p * (1 - p) * x


err7a = max(np.abs(numerical_jacobian(F7a, p) - DF7a(p)).max() for p in rng.normal(size=(5, 2)))
err7c = max(np.abs(numerical_jacobian(f7c, p) - Df7c(p)).max() for p in rng.normal(size=(5, 2)))
err8c = max(
    np.abs(numerical_jacobian(lambda w_: L(w_, x), w).ravel() - grad_L(w, x)).max()
    for w, x in zip(rng.normal(size=(5, 2)), rng.normal(size=(5, 2)))
)

print(f"7(a): max error = {err7a:.2e}")
print(f"7(c): max error = {err7c:.2e}")
print(f"8(c): max error = {err8c:.2e}")
