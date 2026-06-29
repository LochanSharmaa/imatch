import numpy as np
from inference.verifier import verify_embeddings
def test_verify():
    e=np.ones(512,dtype=np.float32)
    assert verify_embeddings(e,e)['match']
