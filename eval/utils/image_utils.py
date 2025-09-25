import math
import base64
from PIL import Image



def check_and_resize_image(image_path, max_pixels=2048*2048, min_pixels=224*224):
    image = Image.open(image_path).convert("RGB")
    image.load()
    if (image.width * image.height) > max_pixels:
        resize_factor = math.sqrt(max_pixels / (image.width * image.height))
        image = image.resize((int(image.width * resize_factor), int(image.height * resize_factor)))
    if (image.width * image.height) < min_pixels:
        resize_factor = math.sqrt(min_pixels / (image.width * image.height))
        image = image.resize((int(image.width * resize_factor), int(image.height * resize_factor)))
    return image

def encode_image(image_path):
    img = check_and_resize_image(image_path)
    from io import BytesIO
    buffered = BytesIO()
    img.save(buffered, format="JPEG")
    return base64.b64encode(buffered.getvalue()).decode("utf-8")