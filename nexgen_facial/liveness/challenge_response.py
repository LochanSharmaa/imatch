def score_head_turn(yaw_values, min_delta=18.0):
    vals=[float(v) for v in yaw_values]; score=0.0 if not vals else min(1.0,(max(vals)-min(vals))/min_delta); return {'challenge':'turn_head','score':score,'passed':score>=1.0}
