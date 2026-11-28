import numpy as np

def vector_projection(u: list, v: list) -> np.ndarray:
    """
    Returns the float64 projection of u onto v.
    """
    u_arr = np.array(u, dtype=np.float64)
    v_arr = np.array(v, dtype=np.float64)

    c = np.dot(u_arr, v_arr) / np.dot(v_arr, v_arr)

    return c * v_arr