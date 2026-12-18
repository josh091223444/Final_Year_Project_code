import numpy as np
from ukf import  UKF, unscented_transform, wrap_angle
from ekf import EKF 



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

# Test 2 - non linear testing 

def test_unscented_transform_nonlinear_vs_monte_carlo():
    mean = np.array([1.0, 2.0, 0.5])
    P = np.array ([[0.4, 0.1, 0.0], [0.1, 0.3, 0.05], [0.0,0.05, 0.2]])
    P_small = P * 0.1
    alpha, beta, kappa = 1.0, 2.0, 0.0

    g = lambda p: np.array([p[0]*np.cos(p[2]), p[0]*np.sin(p[2])])


    ut_mean, ut_cov = unscented_transform(mean, P_small, g, alpha, beta, kappa)
    
    rng = np.random.default_rng(0)
    samples = rng.multivariate_normal(mean, P_small, size=200000)
    transformed = np.array([g(s) for s in samples])
    mc_mean = np.mean(transformed, axis=0)
    mc_cov = np.cov(transformed, rowvar=False)

    print("mean difference:", ut_mean - mc_mean)
    print("cov difference:\n", ut_cov - mc_cov)

    assert np.allclose(ut_mean, mc_mean, atol=2e-3)
    assert np.allclose(ut_cov, mc_cov, atol=2e-3)


# Test 3 - angle wrapping test 
def test_wrap_angle_leaves_small_angles_alone():
    assert np.isclose(wrap_angle(0.3), 0.3)

def test_wrap_angle_wraps_large_positive_angles():
    assert np.isclose(wrap_angle(3 * np.pi / 2), -np.pi / 2)

def test_wrap_angle_wraps_large_negative_angles():
    assert np.isclose(wrap_angle(-3 * np.pi / 2), np.pi / 2)

def test_wrap_angle_full_turn_is_zero():
    assert np.isclose(wrap_angle(2 * np.pi), 0.0, atol=1e-12)

def test_wrap_angle_works_on_arrays():
    result = wrap_angle(np.array([0.3, 3 * np.pi / 2]))
    assert np.allclose(result, [0.3, -np.pi / 2])


def test_ukf_predict_matches_ekf_for_tiny_covariance():
    ukf = UKF()
    ekf = EKF()

    start = np.array([0.0, 0.0, 0.5])
    P0 = np.eye(3) * 1e-6
    ukf.x, ekf.x = start.copy(), start.copy()
    ukf.P, ekf.P = P0.copy(), P0.copy()

    ukf.predict(v=1.0, omega=0.1, dt=0.1)
    ekf.predict(v=1.0, omega=0.1, dt=0.1)

    print("x difference:", ukf.x - ekf.x)
    print("P difference: \n", ukf.P - ekf.P)

    assert np.allclose(ukf.x, ekf.x, atol= 1e-6)
    assert np.allclose(ukf.P, ekf.P, atol= 1e-10)

def test_ukf_predict_heading_wraps_across_pi():

    ukf = UKF()
    ukf.x = np.array([0.0, 0.0, 3.1])
    ukf.P = np.eye(3) * 1e-6

    ukf.predict(v=1.0, omega=1.0, dt=0.1)

    assert np.isclose(ukf.x[2], wrap_angle(3.2), atol=1e-3)
    assert np.abs(ukf.P).max() < 0.2

def test_ukf_update_matches_ekf_for_linear_measurement():
    ukf = UKF()
    ekf = EKF()
    x0 = np.array([1.0, 2.0, 0.5])
    P0 = np.array([[0.4, 0.1, 0.0], [0.1, 0.3, 0.05], [0.0, 0.05, 0.2]])
    gps = np.array([1.3,1.8])
    ukf.x, ekf.x = x0.copy(), x0.copy()
    ukf.P, ekf.P = P0.copy(), P0.copy()

    ukf.update(gps)
    ekf.update(gps)

    print("x difference:", ukf.x - ekf.x)
    print("P difference:\n", ukf.P - ekf.P)

    assert np.allclose(ukf.x, ekf.x, atol=1e-10)
    assert np.allclose(ukf.P, ekf.P, atol=1e-10)