from dataclasses import dataclass
import numpy as np
@dataclass(frozen=True)
class QualityResult:
    score: float; accepted: bool; reasons: list; components: dict
def assess_quality(image, threshold: float=0.62):
    arr=np.asarray(image,dtype='float32')
    brightness=1-abs(float(arr.mean()/255)-0.5)*2
    contrast=min(1.0,float(arr.std()/64))
    resolution=min(1.0,min(arr.shape[:2])/112)
    score=max(0.0,min(1.0,0.35*brightness+0.35*contrast+0.30*resolution))
    reasons=[]
    if brightness<0.35: reasons.append('lighting_low')
    if contrast<0.25: reasons.append('contrast_low')
    if resolution<0.75: reasons.append('resolution_low')
    return QualityResult(score, score>=threshold, reasons, {'brightness':brightness,'contrast':contrast,'resolution':resolution})
