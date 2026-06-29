import numpy as np
def resolution_score(image):
    """Return a normalized resolution score."""
    arr=np.asarray(image,dtype='float32')
    return float(max(0.0,min(1.0,arr.std()/64 if arr.size else 0.0)))
