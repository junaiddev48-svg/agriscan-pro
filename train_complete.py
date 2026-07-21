# train_complete.py - Complete training script
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import matplotlib.pyplot as plt
import os
import json

print("="*60)
print("🌿 PLANT DISEASE DETECTION - TRAINING")
print("="*60)

# Configuration
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 20

# Paths - using train and valid folders
train_dir = "dataset/train"
valid_dir = "dataset/valid"

# Check if paths exist
if not os.path.exists(train_dir):
    print("❌ Train folder not found!")
    exit()

if not os.path.exists(valid_dir):
    print("⚠️ Valid folder not found, using 20% of train for validation")
    use_validation_split = True
else:
    use_validation_split = False
    print(f"✅ Using validation folder: {valid_dir}")

# Get disease classes
classes = [d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))]
classes.sort()
print(f"\n📋 Found {len(classes)} disease classes")
print(f"📊 Sample classes: {classes[:5]}")

# Count images
total_train_images = sum(len(os.listdir(os.path.join(train_dir, c))) for c in classes)
print(f"📸 Total training images: {total_train_images}")

# Data Augmentation with Normalization
train_datagen = ImageDataGenerator(
    rescale=1./255,  # Images already normalized, but safe to apply again
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

valid_datagen = ImageDataGenerator(rescale=1./255)

# Load training data
print("\n🔄 Loading training data...")
train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True
)

# Load validation data
if use_validation_split:
    # Use 20% of training for validation
    print("Using 20% of training data for validation...")
    # Recreate with validation split
    train_datagen_with_val = ImageDataGenerator(
        rescale=1./255,
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=0.2
    )
    
    train_generator = train_datagen_with_val.flow_from_directory(
        train_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training',
        shuffle=True
    )
    
    val_generator = train_datagen_with_val.flow_from_directory(
        train_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
        shuffle=False
    )
else:
    val_generator = valid_datagen.flow_from_directory(
        valid_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )

print(f"\n✅ Training samples: {train_generator.samples}")
print(f"✅ Validation samples: {val_generator.samples}")

# Save class names
class_indices = train_generator.class_indices
with open('class_names.json', 'w') as f:
    json.dump(list(class_indices.keys()), f, indent=2)
print(f"✅ Saved class names")

# Build Model
print("\n🏗️ Building MobileNetV2 model...")
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(512, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(train_generator.num_classes, activation='softmax')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# Callbacks
os.makedirs('models', exist_ok=True)
callbacks = [
    EarlyStopping(patience=5, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(factor=0.2, patience=3, min_lr=0.00001, verbose=1),
    ModelCheckpoint('models/best_model.h5', save_best_only=True, verbose=1)
]

# Train
print("\n🏋️ Starting training...")
print("⏱️ This will take 30-60 minutes\n")

history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)

# Save final model
model.save('models/plant_disease_model.h5')
print("\n✅ Model saved to models/plant_disease_model.h5")

# Plot results
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Model Loss')
plt.legend()

plt.tight_layout()
os.makedirs('static', exist_ok=True)
plt.savefig('static/training_history.png')
print("✅ Training plot saved")

print("\n" + "="*60)
print("🎉 TRAINING COMPLETE!")
print("="*60)
print(f"📊 Final Validation Accuracy: {history.history['val_accuracy'][-1]*100:.2f}%")
print("\n🚀 Next: Run 'python app.py' to start the web app")