from PIL import Image, ImageOps
import numpy as np
from utils.validation import validate_image_path
def load_image(path: str):
    p=validate_image_path(path)
    with Image.open(p) as img: return np.asarray(ImageOps.exif_transpose(img).convert('RGB'))
def save_image(path: str, image):
    Image.fromarray(image.astype('uint8')).save(path)
