# # train_model.py - Complete training script for Plant Disease Dataset
# import tensorflow as tf
# from tensorflow.python.keras import layers, models
# from tensorflow.keras.preprocessing.image import ImageDataGenerator
# from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
# import matplotlib.pyplot as plt
# import os

# print("="*60)
# print("🌿 PLANT DISEASE DETECTION - TRAINING")
# print("="*60)

# # Configuration
# IMG_SIZE = 224
# BATCH_SIZE = 32
# EPOCHS = 20

# # Paths - using your dataset structure
# train_dir = "dataset/train" if os.path.exists("dataset/train") else "dataset"
# val_dir = "dataset/val" if os.path.exists("dataset/val") else None

# print(f"📂 Using dataset from: {train_dir}")

# # Check if dataset exists
# if not os.path.exists(train_dir):
#     print("❌ Dataset not found!")
#     print("Please make sure your dataset is in the 'dataset' folder")
#     exit()

# # Count classes and images
# classes = [d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))]
# print(f"📋 Found {len(classes)} disease classes")
# print(f"📊 Sample classes: {classes[:5]}")

# # Count total images
# total_images = sum(len(os.listdir(os.path.join(train_dir, c))) for c in classes)
# print(f"📸 Total images: {total_images}")

# # Data augmentation for better accuracy
# train_datagen = ImageDataGenerator(
#     rescale=1./255,
#     rotation_range=20,
#     width_shift_range=0.2,
#     height_shift_range=0.2,
#     shear_range=0.2,
#     zoom_range=0.2,
#     horizontal_flip=True,
#     fill_mode='nearest',
#     validation_split=0.2  # Use 20% for validation
# )

# # Load training data
# print("\n🔄 Loading training data...")
# train_generator = train_datagen.flow_from_directory(
#     train_dir,
#     target_size=(IMG_SIZE, IMG_SIZE),
#     batch_size=BATCH_SIZE,
#     class_mode='categorical',
#     subset='training',
#     shuffle=True
# )

# val_generator = train_datagen.flow_from_directory(
#     train_dir,
#     target_size=(IMG_SIZE, IMG_SIZE),
#     batch_size=BATCH_SIZE,
#     class_mode='categorical',
#     subset='validation',
#     shuffle=False
# )

# print(f"✅ Training samples: {train_generator.samples}")
# print(f"✅ Validation samples: {val_generator.samples}")
# print(f"📋 Total classes: {train_generator.num_classes}")

# # Save class names for later use
# class_names = list(train_generator.class_indices.keys())
# with open('class_names.txt', 'w') as f:
#     for name in class_names:
#         f.write(f"{name}\n")
# print(f"✅ Saved {len(class_names)} class names")

# # Build Model (MobileNetV2 - lightweight and accurate)
# print("\n🏗️ Building model...")
# base_model = tf.keras.applications.MobileNetV2(
#     input_shape=(IMG_SIZE, IMG_SIZE, 3),
#     include_top=False,
#     weights='imagenet'
# )
# base_model.trainable = False

# model = models.Sequential([
#     base_model,
#     layers.GlobalAveragePooling2D(),
#     layers.Dense(256, activation='relu'),
#     layers.Dropout(0.3),
#     layers.Dense(128, activation='relu'),
#     layers.Dropout(0.2),
#     layers.Dense(train_generator.num_classes, activation='softmax')
# ])

# # Compile
# model.compile(
#     optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
#     loss='categorical_crossentropy',
#     metrics=['accuracy']
# )

# model.summary()

# # Callbacks
# callbacks = [
#     EarlyStopping(patience=5, restore_best_weights=True, verbose=1),
#     ReduceLROnPlateau(factor=0.2, patience=3, min_lr=0.00001, verbose=1),
#     ModelCheckpoint('models/best_plant_model.h5', save_best_only=True, verbose=1)
# ]

# # Create models folder
# os.makedirs('models', exist_ok=True)

# # Train
# print("\n🏋️ Starting training...")
# print("⏱️ This may take 30-60 minutes on CPU\n")

# history = model.fit(
#     train_generator,
#     validation_data=val_generator,
#     epochs=EPOCHS,
#     callbacks=callbacks,
#     verbose=1
# )

# # Save final model
# model.save('models/plant_disease_model.h5')
# print("\n✅ Model saved to models/plant_disease_model.h5")

# # Plot results
# plt.figure(figsize=(12, 4))

# plt.subplot(1, 2, 1)
# plt.plot(history.history['accuracy'], label='Train Accuracy')
# plt.plot(history.history['val_accuracy'], label='Val Accuracy')
# plt.title('Model Accuracy')
# plt.xlabel('Epoch')
# plt.ylabel('Accuracy')
# plt.legend()

# plt.subplot(1, 2, 2)
# plt.plot(history.history['loss'], label='Train Loss')
# plt.plot(history.history['val_loss'], label='Val Loss')
# plt.title('Model Loss')
# plt.xlabel('Epoch')
# plt.ylabel('Loss')
# plt.legend()

# plt.tight_layout()
# plt.savefig('static/training_history.png')
# print("✅ Training plot saved to static/training_history.png")

# print("\n" + "="*60)
# print("🎉 TRAINING COMPLETE!")
# print("="*60)
# print(f"📊 Final Validation Accuracy: {history.history['val_accuracy'][-1]*100:.2f}%")
# print("\n🚀 Next step: Run 'python app.py' to start the web application")