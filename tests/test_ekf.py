import numpy as np
from ekf import EKF

def test_ekf_matches_snapshot():
    ekf = EKF()

    for i in range(20):
        ekf.predict(v = 1.0, omega = 0.1, dt = 1.0)
        if (i + 1) % 5 == 0:
            ekf.update(np.array([0.1 * (i + 1), 0.1 * (i + 1)]))

    expected_x = np.array([0.5165839741, 3.707846318612, 2.945602558754])
    expected_P = np.array([[ 0.402163229031,  0.072192150584, -0.056807167364],
                           [ 0.072192150584,  0.386789431485, -0.072222596201],
                           [-0.056807167364, -0.072222596201,  0.162753711213]])

    assert np.allclose(ekf.x, expected_x, atol=1e-10)
    assert np.allclose(ekf.P, expected_P, atol=1e-10)
