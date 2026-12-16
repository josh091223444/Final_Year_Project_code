import numpy as np
from models import f, h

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

def unscented_transform(mean, P, g, alpha, beta, kappa):
    points, Wm, Wc = sigma_points(mean, P, alpha, beta, kappa)
    
    Y = np.array([g(point) for point in points])
    y_mean = np.sum(Wm[:, None] * Y, axis=0)
    diff = Y - y_mean
    y_cov = (Wc[:, None] * diff).T @ diff
    return y_mean, y_cov


def wrap_angle(a):
    return np.arctan2(np.sin(a), np.cos(a))

class UKF:

    def __init__(self):
        self.x = np.array([0.0, 0.0, 0.0])
        self.P = np.eye(3)
        self.Q = np.array([
            [0.1, 0, 0],
            [0, 0.1, 0],
            [0, 0, 0.05]
        ])
        self.R = np.array([
            [0.5, 0],
            [0, 0.5]
        ])
        self.alpha = 1.0
        self.beta = 2.0
        self.kappa = 0.0

    def predict(self, v, omega, dt):
        points, Wm, Wc = sigma_points(self.x, self.P, self.alpha, self.beta, self.kappa)

        Y = np.array([f(p, v, omega, dt) for p in points])

        x_pred = Wm @ Y
        x_pred[2] = np.arctan2(Wm @ np.sin(Y[:, 2]), Wm @ np.cos(Y[:, 2]))

        diff = Y - x_pred
        diff[:, 2] = wrap_angle(diff[:, 2])

        self.P = (Wc[:, None] * diff).T @ diff + self.Q
        self.x = x_pred
    def update(self, gps):
       
        H = np.array([
            [1, 0, 0],
            [0, 1, 0]
        ])

        z = gps
        y = z - h(self.x)

        S = H @ self.P @ H.T + self.R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y

        I = np.eye(3)
        self.P = (I - K @ H) @ self.P

    def state(self):
        return self.x