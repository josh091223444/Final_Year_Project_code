import numpy as np
from ukf import sigma_points


x = np.array([1.0, 2.0, 0.5])
P = np.array([[0.4, 0.1, 0.0],
            [0.1, 0.3, 0.05], 
            [0.0, 0.05, 0.2]])
alpha, beta, kappa = 1.0, 2.0, 0.0

def test_mean_weights_sum_to_one():
    points, Wm, Wc = sigma_points(x, P, alpha, beta, kappa)
    assert np.isclose(Wm.sum(), 1.0)

def test_weighted_mean_equals_x():
    points, Wm, Wc = sigma_points(x, P, alpha, beta, kappa)
    assert np.allclose(Wm @ points, x)

def test_weighted_covariance_equals_P():
    points, Wm, Wc = sigma_points(x, P, alpha, beta, kappa)
    diff = points - x
    cov = (Wc[:, None] * diff).T @ diff 
    assert np.allclose(cov, P)