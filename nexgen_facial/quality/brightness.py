import numpy as np
def brightness_score(image):
    """Return a normalized brightness score."""
    arr=np.asarray(image,dtype='float32')
    return float(max(0.0,min(1.0,arr.std()/64 if arr.size else 0.0)))
