from evaluation.threshold_tuning import tune_threshold_for_far, balanced_eer_threshold
def test_thresholds():
    assert tune_threshold_for_far([1,0],[.9,.1],0.0)['far'] == 0.0
    assert 0 <= balanced_eer_threshold([1,0],[.9,.1])['eer'] <= 1
