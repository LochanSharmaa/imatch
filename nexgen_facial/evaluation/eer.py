from evaluation.metrics import metrics_at_threshold
def calculate_eer(labels, scores, num_thresholds=2001):
    best={'eer':1.0,'threshold':0.5,'far':1.0,'frr':0.0}
    for i in range(num_thresholds):
        t=i/(num_thresholds-1); m=metrics_at_threshold(labels,scores,t)
        if abs(m['far']-m['frr']) < abs(best['far']-best['frr']): best={'eer':(m['far']+m['frr'])/2,'threshold':t,'far':m['far'],'frr':m['frr']}
    return best
