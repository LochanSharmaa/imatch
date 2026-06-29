import math
def calibrated_confidence(similarity, threshold, quality=1.0, liveness=1.0):
    return max(0.0,min(1.0,(1/(1+math.exp(-12*(similarity-threshold))))*quality*liveness))
