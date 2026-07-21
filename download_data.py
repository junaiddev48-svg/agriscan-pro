# download_data.py
import os
import zipfile
import urllib.request
from pathlib import Path

print("="*70)
print("🌿 PLANT DISEASE DATASET DOWNLOADER")
print("="*70)

# Create dataset folder
os.makedirs("dataset", exist_ok=True)

# Option 1: Download from Kaggle (requires API)
# Option 2: Manual download link
print("\n📥 Downloading PlantVillage Dataset...")
print("This is a large dataset (800MB). Please wait...")

# Alternative direct download (smaller version)
url = "https://storage.googleapis.com/kaggle-data-sets/183471/429795/compressed/plantdisease.zip?X-Goog-Algorithm=GOOG4-RSA-SHA256"

print("\n⚠️ If download fails, please manually download from:")
print("   https://www.kaggle.com/datasets/emmarex/plantdisease")
print("\nAfter downloading, extract the 'plantdisease.zip' file into the 'dataset' folder")
print("Then run: python train_model.py")

input("\nPress Enter after you have the dataset in the 'dataset' folder...")