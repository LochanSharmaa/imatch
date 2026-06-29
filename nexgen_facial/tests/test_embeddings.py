import numpy as np
from inference.embedder import DeterministicEmbedder
def test_embedding():
    e=DeterministicEmbedder().extract(np.zeros((112,112,3),dtype=np.uint8))
    assert e.shape == (512,)
    assert abs(float(np.linalg.norm(e))-1.0) < 1e-5
