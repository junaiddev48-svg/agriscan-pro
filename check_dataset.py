# check_dataset.py
import os

print("="*60)
print("📂 CHECKING YOUR DATASET")
print("="*60)

dataset_path = "dataset"

if os.path.exists(dataset_path):
    print(f"✅ Dataset folder found at: {dataset_path}")
    
    # Get all folders
    folders = [f for f in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, f))]
    
    if len(folders) == 0:
        print("\n⚠️ No folders found in 'dataset' directory!")
        print("📌 Your dataset should have folders like:")
        print("   dataset/Apple__Apple_scab/")
        print("   dataset/Apple__healthy/")
        print("   dataset/Corn__Common_rust/")
        print("   ... etc")
    else:
        print(f"\n📁 Found {len(folders)} crop/disease folders")
        
        total_images = 0
        for folder in folders[:15]:  # Show first 15
            folder_path = os.path.join(dataset_path, folder)
            images = [f for f in os.listdir(folder_path) if f.endswith(('.jpg', '.jpeg', '.png'))]
            total_images += len(images)
            print(f"   📂 {folder}: {len(images)} images")
        
        if len(folders) > 15:
            print(f"   ... and {len(folders)-15} more folders")
        
        print(f"\n📊 Total images: {total_images}")
        
        if total_images > 0:
            print("\n✅ Dataset is ready for training!")
        else:
            print("\n❌ No images found! Please check your dataset.")
else:
    print(f"❌ Dataset folder not found at: {dataset_path}")
    print("\n📌 Please create a 'dataset' folder and place your images:")
    print("   1. Create folder: dataset/")
    print("   2. Inside, create subfolders for each disease")
    print("   3. Put images in respective subfolders")