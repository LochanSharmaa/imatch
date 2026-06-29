import numpy as np
def artifact_score(image):
    arr=np.asarray(image,dtype='float32'); return float(max(0.0,min(1.0,arr.std()/64)))
