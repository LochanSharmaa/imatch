from dataclasses import dataclass
import numpy as np
@dataclass(frozen=True)
class LivenessResult: score: float; live: bool; components: dict; reasons: list
def passive_liveness_score(image, threshold=0.68):
    arr=np.asarray(image,dtype='float32'); texture=min(1.0,float(arr.std()/64)); brightness=1-abs(float(arr.mean()/255)-0.5)*2
    score=max(0.0,min(1.0,0.6*texture+0.4*brightness)); reasons=[] if score>=threshold else ['passive_liveness_low']
    return LivenessResult(score, score>=threshold, {'texture':texture,'brightness':brightness}, reasons)
