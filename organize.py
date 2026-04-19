import os
import shutil

# Path to your videos folder
VIDEOS_DIR = "videos"

for filename in os.listdir(VIDEOS_DIR):
    if filename.endswith(".mp4"):
        # Get label (before underscore)
        label = filename.split("_")[0]

        # Create label folder if not exists
        label_folder = os.path.join(VIDEOS_DIR, label)
        os.makedirs(label_folder, exist_ok=True)

        # Move file
        src = os.path.join(VIDEOS_DIR, filename)
        dst = os.path.join(label_folder, filename)

        shutil.move(src, dst)

print("✅ Videos organized successfully!")