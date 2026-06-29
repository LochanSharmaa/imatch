import numpy as np
from quality.quality_score import assess_quality
def test_quality():
    r=assess_quality(np.full((112,112,3),128,dtype=np.uint8), threshold=0.0)
    assert 0 <= r.score <= 1 and r.accepted
