def estimate_pose_from_landmarks(landmarks=None):
    return {'yaw':0.0,'pitch':0.0,'roll':0.0}
def pose_score(pose):
    return max(0.0, min(1.0, 1.0-max(abs(pose.get('yaw',0))/35,abs(pose.get('pitch',0))/30,abs(pose.get('roll',0))/25)))
