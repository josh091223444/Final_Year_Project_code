import numpy as np
from models import f, h

# Test 1 - straight ahead motion
def test_f_straight_ahead():
 result = f(np.array([0,0,0]), v=1, omega=0, dt=1)
 assert np.allclose(result, [1,0,0])

# Test 2 - uses old heading

def test_f_uses_old_heading():
    result = f(np.array([0,0,0]), v=1, omega=np.pi/2, dt=1)
    assert np.allclose(result,[1, 0, np.pi/2])

# Test 3 - 90-degree heading change

def test_f_heading_90_degrees():
    result = f(np.array([0,0,np.pi/2]), v=1, omega=0, dt=1)
    assert np.allclose(result,[0,1, np.pi/2])

# Test 4 - h function returns position 

def test_h_position():
    result = h(np.array([3,4,1]))
    assert np.allclose(result, [3,4])

#Test 5 - does not modify input 

def test_f_does_not_modify_input():
    state =np.array([1.0, 2.0, 0.5])
    state_before = state.copy()
    f(state, v=1, omega=0 , dt=0.1)
    assert np.array_equal(state, state_before)

# expected1 = np.array([1, 0, 0])