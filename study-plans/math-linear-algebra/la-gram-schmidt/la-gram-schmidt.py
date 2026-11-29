import numpy as np

def gram_schmidt(vectors: list) -> np.ndarray:
    """
    Returns a float64 array whose rows form the ordered orthonormal basis.
    """
    v_arr = np.array(vectors)
    if v_arr.size == 0:
        return np.empty((0, 0), dtype=np.float64)
    k,n = v_arr.shape
    Q = np.zeros((k,n))

    for i in range(k):
        r = v_arr[i].astype(np.float64).copy()
        for j in range(i):
            r = r - np.dot(Q[j],r)*Q[j]
        Q[i] = r / np.linalg.norm(r)
    return Q 
            