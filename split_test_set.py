from pathlib import Path
import random
import shutil

random.seed(42)

DATASET = Path("datasets/PlantVillage")

train_dir = DATASET / "train"
test_dir = DATASET / "test"

TEST_RATIO = 0.10

for class_dir in train_dir.iterdir():
    if not class_dir.is_dir():
        continue

    target_class = test_dir / class_dir.name
    target_class.mkdir(parents=True, exist_ok=True)

    images = list(class_dir.glob("*"))
    random.shuffle(images)

    num_test = int(len(images) * TEST_RATIO)

    for img in images[:num_test]:
        shutil.move(str(img), str(target_class / img.name))

print("Test set created successfully!")