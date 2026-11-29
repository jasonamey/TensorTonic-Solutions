import numpy as np

def solve_linear_system(A: list, B: list) -> np.ndarray:
    """
    Returns the float64 solution vector.
    """
    a_arr = np.array(A, dtype=np.float64)
    b_arr = np.array(B, dtype=np.float64)

    return np.linalg.solve(a_arr, b_arr)