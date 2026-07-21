# normalize_dataset.py
import os
import cv2
import numpy as np
from tqdm import tqdm

print("="*60)
print("🔄 NORMALIZING DATASET")
print("="*60)

# Paths - your dataset is already in correct structure!
base_dir = "dataset"
splits = ['train', 'valid', 'test']

total_normalized = 0

for split in splits:
    split_path = os.path.join(base_dir, split)
    if not os.path.exists(split_path):
        print(f"⚠️ {split_path} not found, skipping...")
        continue
    
    disease_folders = [d for d in os.listdir(split_path) if os.path.isdir(os.path.join(split_path, d))]
    
    print(f"\n📂 Processing {split} folder...")
    print(f"📋 Found {len(disease_folders)} disease categories")
    
    for disease in tqdm(disease_folders, desc=f"Normalizing {split}"):
        src_path = os.path.join(split_path, disease)
        
        for img_file in os.listdir(src_path):
            if img_file.endswith(('.jpg', '.jpeg', '.png')):
                img_path = os.path.join(src_path, img_file)
                
                # Read image
                img = cv2.imread(img_path)
                if img is None:
                    continue
                
                # Normalize: Resize to 224x224
                img = cv2.resize(img, (224, 224))
                
                # Normalize: Convert to 0-1 range
                img_normalized = img.astype(np.float32) / 255.0
                
                # Convert back to uint8 for saving
                img_uint8 = (img_normalized * 255).astype(np.uint8)
                
                # Save back to same location (overwrite with normalized version)
                cv2.imwrite(img_path, img_uint8)
                total_normalized += 1

print(f"\n✅ Normalization complete!")
print(f"📊 Total images normalized: {total_normalized}")
print(f"📁 Dataset ready for training!")