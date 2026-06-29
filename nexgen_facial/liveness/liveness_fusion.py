from liveness.passive_liveness import passive_liveness_score
def fuse_liveness(image, challenge_score=None, threshold=0.68):
    p=passive_liveness_score(image, threshold); score=p.score if challenge_score is None else 0.65*p.score+0.35*float(challenge_score)
    return {'score':score,'live':score>=threshold,'passive_score':p.score,'challenge_score':challenge_score}
