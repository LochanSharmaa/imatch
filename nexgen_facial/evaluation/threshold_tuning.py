from evaluation.metrics import metrics_at_threshold
from evaluation.eer import calculate_eer
def tune_threshold_for_far(labels, scores, far_target):
    best={'threshold':1.0,'far':0.0,'tar':0.0}
    for i in range(2001):
        t=i/2000; m=metrics_at_threshold(labels,scores,t)
        if m['far'] <= far_target and m['tar'] >= best['tar']: best={'threshold':t,'far':m['far'],'tar':m['tar']}
    return best
def balanced_eer_threshold(labels, scores): return calculate_eer(labels,scores)
