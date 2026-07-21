# convert_to_tflite.py
# Converts your trained model to TensorFlow Lite for the Android app.
# Works with your EXISTING model - no retraining needed.
#
# Run inside your project folder (where models/ and class_names.txt are):
#   python convert_to_tflite.py
#
# Produces: model.tflite, labels.txt, preprocess.txt
# If the AgriScanLite folder exists here, they are copied into its assets automatically.

import tensorflow as tf
import os
import shutil
import sys

# Pick model: prefer the new v2, fall back to your original h5
if os.path.exists('models/plant_disease_model_v2.keras'):
    MODEL_PATH = 'models/plant_disease_model_v2.keras'
    PREPROCESS = 'imagenet'   # model expects [-1, 1]
elif os.path.exists('models/plant_disease_model.h5'):
    MODEL_PATH = 'models/plant_disease_model.h5'
    PREPROCESS = 'rescale'    # model expects [0, 1]
else:
    raise SystemExit("No model found in models/. Run this from your project folder.")

if not os.path.exists('class_names.txt'):
    raise SystemExit("class_names.txt not found - run this from your project folder.")

print(f"Converting: {MODEL_PATH}")
model = tf.keras.models.load_model(MODEL_PATH)

converter = tf.lite.TFLiteConverter.from_keras_model(model)
if '--no-quant' not in sys.argv:
    # Dynamic-range quantization: ~4x smaller file, minimal accuracy loss (lite mode)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    print("Quantization: ON (run with --no-quant to disable)")

tflite_model = converter.convert()

with open('model.tflite', 'wb') as f:
    f.write(tflite_model)
shutil.copy('class_names.txt', 'labels.txt')
with open('preprocess.txt', 'w') as f:
    f.write(PREPROCESS)

print(f"model.tflite created: {len(tflite_model) / 1024 / 1024:.1f} MB")
print(f"preprocess mode: {PREPROCESS}")

assets_dir = os.path.join('AgriScanLite', 'app', 'src', 'main', 'assets')
if os.path.isdir('AgriScanLite'):
    os.makedirs(assets_dir, exist_ok=True)
    for fname in ['model.tflite', 'labels.txt', 'preprocess.txt']:
        shutil.copy(fname, os.path.join(assets_dir, fname))
    print(f"Copied all 3 files -> {assets_dir}")
else:
    print("\nAgriScanLite folder not found here. Copy these 3 files manually into:")
    print("  AgriScanLite/app/src/main/assets/")
