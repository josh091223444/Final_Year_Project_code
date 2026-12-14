import numpy as np


def sigma_points(x, P, alpha, beta, kappa):
    n = len(x)
    lambda_ = alpha**2 * (n + kappa) - n

    L = np.linalg.cholesky((n + lambda_) * P)

    points = np.zeros((2*n + 1, n))
    points[0] = x
    for i in range(n):
        points[i + 1] = x + L[:, i]
        points[n + i + 1] = x - L[:, i]

    Wm = np.full(2*n + 1, 1 / (2 * (n + lambda_)))
    Wc = np.full(2*n + 1, 1 / (2 * (n + lambda_)))

    Wm[0] = lambda_ / (n + lambda_)
    Wc[0] = Wm[0] + (1 - alpha**2 + beta)

    return points, Wm, Wc