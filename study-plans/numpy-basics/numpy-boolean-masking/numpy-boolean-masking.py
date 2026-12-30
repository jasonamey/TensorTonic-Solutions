import numpy as np

def row_summary(data: list, threshold: float) -> np.ndarray:
    """
    Returns a float64 array of shape (3, m, n): mask, any-row, all-row.
    """
    arr = np.asarray(data, dtype=np.float64)
    mask = arr > threshold 

    element_mask = mask.astype(np.float64)
    any_row = np.where(mask.any(axis=1, keepdims=True), arr, 0.0)
    all_row = np.where(mask.all(axis=1, keepdims=True), arr, 0.0)

    return np.stack([element_mask, any_row, all_row], axis=0)
