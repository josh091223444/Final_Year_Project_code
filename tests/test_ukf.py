import numpy as np
from ukf import  unscented_transform


# Test 1 
def test_unscented_transform ():
    mean = np.array([1.0, 2.0, 0.5])
    P = np.array([[0.4, 0.1, 0.0], [0.1, 0.3, 0.05], [0.0,0.05, 0.2]])
    alpha, beta, kappa = 1.0, 2.0, 0.0
    
    A = np.array([[1.0, 2.0, 0.0], [0.0, 1.0, -1.0]])
    g = lambda p: A @ p 

    y_mean, y_cov = unscented_transform(mean, P, g, alpha, beta, kappa)

    assert np.allclose(y_mean, A @ mean)
    assert np.allclose(y_cov, A @ P @ A.T)