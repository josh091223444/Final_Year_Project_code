import numpy as np

def f(state, v, omega, dt):
# the function f state is [x (m), y(m), theta (rad)], v is in m/s, omega is in rad/s 
# dt is in seconds and returns the next state 
    x, y, theta = state

    x_new = x + v * np.cos(theta) * dt
    y_new = y + v * np.sin(theta) * dt
    theta_new = theta + omega * dt

    return np.array([x_new, y_new, theta_new])


def h(state):
# function h returns the position [x,y] in metres and the heading is not measured 
    x, y, theta = state

    return np.array([x, y])

