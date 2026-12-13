import numpy as np
from models import f, h

class EKF:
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

    def predict(self, v, omega, dt):

        x, y, theta = self.x


        self.x = f(self.x, v, omega, dt)


        F = np.array([
            [1, 0, -v*np.sin(theta)*dt],
            [0, 1, v*np.cos(theta)*dt],
            [0, 0, 1]
        ])
        self.P = F @ self.P @ F.T + self.Q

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