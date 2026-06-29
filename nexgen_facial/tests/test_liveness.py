import numpy as np
from liveness.passive_liveness import passive_liveness_score
def test_liveness():
    r=passive_liveness_score(np.full((112,112,3),128,dtype=np.uint8), threshold=0.0)
    assert 0 <= r.score <= 1 and r.live
