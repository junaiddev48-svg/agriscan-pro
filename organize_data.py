# organize_data.py
import os
import shutil
import random
from sklearn.model_selection import train_test_split

print("="*60)
print("📂 ORGANIZING DATASET FOR TRAINING")
print("="*60)

# Paths
source_dir = "dataset"
train_dir = "dataset_splits/train"
val_dir = "dataset_splits/val"
test_dir = "dataset_splits/test"

# Check if source exists
if not os.path.exists(source_dir):
    print(f"❌ Source folder '{source_dir}' not found!")
    print("Run check_dataset.py first")
    exit()

# Create directories
os.makedirs(train_dir, exist_ok=True)
os.makedirs(val_dir, exist_ok=True)
os.makedirs(test_dir, exist_ok=True)

# Get all classes
classes = [f for f in os.listdir(source_dir) if os.path.isdir(os.path.join(source_dir, f))]

if len(classes) == 0:
    print("❌ No class folders found in 'dataset'!")
    exit()

print(f"\n📋 Found {len(classes)} classes")

for class_name in classes:
    class_path = os.path.join(source_dir, class_name)
    images = [f for f in os.listdir(class_path) if f.endswith(('.jpg', '.jpeg', '.png'))]
    
    if len(images) == 0:
        print(f"⚠️ No images in {class_name}, skipping...")
        continue
    
    # Split 70% train, 15% val, 15% test
    train_imgs, temp_imgs = train_test_split(images, test_size=0.3, random_state=42)
    val_imgs, test_imgs = train_test_split(temp_imgs, test_size=0.5, random_state=42)
    
    # Create folders
    os.makedirs(os.path.join(train_dir, class_name), exist_ok=True)
    os.makedirs(os.path.join(val_dir, class_name), exist_ok=True)
    os.makedirs(os.path.join(test_dir, class_name), exist_ok=True)
    
    # Copy images
    for img in train_imgs:
        shutil.copy(os.path.join(class_path, img), os.path.join(train_dir, class_name, img))
    for img in val_imgs:
        shutil.copy(os.path.join(class_path, img), os.path.join(val_dir, class_name, img))
    for img in test_imgs:
        shutil.copy(os.path.join(class_path, img), os.path.join(test_dir, class_name, img))
    
    print(f"✅ {class_name}: {len(train_imgs)} train, {len(val_imgs)} val, {len(test_imgs)} test")

print("\n" + "="*60)
print("✅ DATASET ORGANIZED!")
print(f"📁 Training data: {train_dir}")
print(f"📁 Validation data: {val_dir}")
print(f"📁 Test data: {test_dir}")