def face_area_ratio(box, image_shape):
    x1,y1,x2,y2=box; h,w=image_shape[:2]; return max(0,x2-x1)*max(0,y2-y1)/max(1,h*w)
def validate_face_size(box, image_shape, min_ratio=0.04, max_ratio=0.95):
    r=face_area_ratio(box,image_shape); return min_ratio <= r <= max_ratio
