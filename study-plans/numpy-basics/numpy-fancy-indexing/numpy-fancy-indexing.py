import numpy as np

def select_by_index(arr: list, indices: list, axis: int) -> np.ndarray:
    """
    Returns a 2D float64 array of the selected rows or columns.
    """
    np_arr = np.asarray(arr, dtype=np.float64)

    return np_arr[:,indices] if axis else np_arr[indices,:]
