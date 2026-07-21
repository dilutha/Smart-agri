
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def get_train_augmentation() -> ImageDataGenerator:
    return ImageDataGenerator(
        rotation_range=25,          # leaves photographed at arbitrary angles
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.1,
        zoom_range=0.15,
        horizontal_flip=True,
        vertical_flip=True,         # leaves have no fixed "up" orientation
        fill_mode="nearest",
        rescale=1.0 / 255.0,
    )


def get_validation_augmentation() -> ImageDataGenerator:
   
    return ImageDataGenerator(rescale=1.0 / 255.0)