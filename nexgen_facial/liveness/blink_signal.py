def blink_sequence_score(values, closed_threshold=0.2):
    vals=[float(v) for v in values]
    return 1.0 if vals and min(vals)<closed_threshold and max(vals)>closed_threshold+0.08 else 0.0
