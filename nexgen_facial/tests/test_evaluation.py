from evaluation.metrics import metrics_at_threshold
def test_metrics(): assert metrics_at_threshold([1,0],[.9,.1],.5)['accuracy']==1.0
