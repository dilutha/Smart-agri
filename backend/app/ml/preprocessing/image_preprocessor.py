
import cv2
import numpy as np

IMAGE_SIZE = (224, 224)  


def load_and_preprocess_image(image_path_or_bytes, target_size: tuple = IMAGE_SIZE) -> np.ndarray:
    """
    Loads an image from a path or raw bytes, resizes it, and returns it
    as float32 in [0, 255] — deliberately UNNORMALIZED. Normalization is
    the model's responsibility now, not this function's.
    """
    if isinstance(image_path_or_bytes, (bytes, bytearray)):
        arr = np.frombuffer(image_path_or_bytes, dtype=np.uint8)
        image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    else:
        image = cv2.imread(str(image_path_or_bytes))

    if image is None:
        raise ValueError("Could not decode image — file may be corrupted or unsupported format")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)

    
    return image.astype(np.float32)


def prepare_for_model(image: np.ndarray) -> np.ndarray:
   
    return np.expand_dims(image, axis=0)