import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

# =========================
# CONFIG
# =========================

IMG_SIZE = 224
BATCH = 32
EPOCHS = 20
DATA_DIR = "dataset"

# =========================
# DATA GENERATOR
# =========================

datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.2,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

# =========================
# TRAIN DATA
# =========================

train = datagen.flow_from_directory(
    DATA_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH,
    subset="training"
)

# =========================
# VALIDATION DATA
# =========================

val = datagen.flow_from_directory(
    DATA_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH,
    subset="validation"
)

# =========================
# BASE MODEL
# =========================

base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)

base_model.trainable = False

# =========================
# FINAL MODEL
# =========================

model = models.Sequential([

    base_model,

    layers.GlobalAveragePooling2D(),

    layers.Dense(128, activation='relu'),

    layers.Dropout(0.3),

    layers.Dense(train.num_classes, activation='softmax')
])

# =========================
# COMPILE
# =========================

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# =========================
# CALLBACKS
# =========================

checkpoint = ModelCheckpoint(
    "model.h5",
    monitor="val_accuracy",
    save_best_only=True,
    mode="max"
)

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
)

# =========================
# TRAIN
# =========================

model.fit(
    train,
    validation_data=val,
    epochs=EPOCHS,
    callbacks=[checkpoint, early_stop]
)

# =========================
# SAVE
# =========================

model.save("model.h5")

print("\nTraining completed!")
print("Classes:", train.class_indices)

