import numpy as np
from utils.tensor_ops import l2_normalize_np
def cosine_similarity(a,b):
    aa=l2_normalize_np(a); bb=l2_normalize_np(b); return float(np.sum(aa*bb))
def euclidean_distance(a,b): return float(np.linalg.norm(np.asarray(a)-np.asarray(b)))
