import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

IMG_SIZE = 64
BATCH = 32
EPOCHS = 20
DATA_DIR = "dataset"

datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2,
    rotation_range=15, zoom_range=0.2, horizontal_flip=True)

train = datagen.flow_from_directory(DATA_DIR, target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH, subset="training")
val = datagen.flow_from_directory(DATA_DIR, target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH, subset="validation")

model = models.Sequential([
    layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
    layers.Conv2D(32, (3,3), activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.4),
    layers.Dense(train.num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(train, validation_data=val, epochs=EPOCHS)
model.save("model.h5")
print("Classes:", train.class_indices)