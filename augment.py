import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array

def augment_class(folder, target=80):
    gen = ImageDataGenerator(
        rotation_range=20,
        zoom_range=0.2,
        horizontal_flip=True,
        brightness_range=[0.7, 1.3],
        width_shift_range=0.1,
        height_shift_range=0.1
    )
    images = [f for f in os.listdir(folder) if f.lower().endswith(('.jpg','.png','.jpeg'))]
    if len(images) == 0:
        print(f"⚠ No images in {folder}, skipping")
        return
    needed = target - len(images)
    if needed <= 0:
        print(f" {os.path.basename(folder)}: already has {len(images)} images")
        return
    for i in range(needed):
        src = os.path.join(folder, images[i % len(images)])
        img = img_to_array(load_img(src, target_size=(64, 64)))
        img = np.expand_dims(img, 0)
        aug = next(gen.flow(img))
        out = os.path.join(folder, f"aug_{i}.jpg")
        tf.keras.utils.save_img(out, aug[0])
    print(f" {os.path.basename(folder)}: {len(images)} → {target} images")

for cls in os.listdir("dataset"):
    path = os.path.join("dataset", cls)
    if os.path.isdir(path):
        augment_class(path)

print("\nDone! Now run: python train.py")