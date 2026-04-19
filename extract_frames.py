import os
import cv2
import numpy as np

VIDEOS_DIR = "videos"
FRAMES_DIR = "frames"

TARGET_FRAMES = 30  # fixed frames per video

os.makedirs(FRAMES_DIR, exist_ok=True)

for label in os.listdir(VIDEOS_DIR):
    label_path = os.path.join(VIDEOS_DIR, label)

    if not os.path.isdir(label_path):
        continue

    for video in os.listdir(label_path):
        if not video.endswith(".mp4"):
            continue

        video_path = os.path.join(label_path, video)
        cap = cv2.VideoCapture(video_path)

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Skip broken videos
        if total_frames <= 0:
            print(f"⚠️ Skipped (no frames): {video}")
            continue

        video_name = video.split(".")[0]
        save_path = os.path.join(FRAMES_DIR, label, video_name)
        os.makedirs(save_path, exist_ok=True)

        # evenly spaced frames
        frame_indices = np.linspace(0, total_frames - 1, TARGET_FRAMES, dtype=int)

        current_frame = 0
        saved_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if current_frame in frame_indices:
                frame = cv2.resize(frame, (224, 224))

                # ✅ FIXED HERE
                frame_file = os.path.join(save_path, f"frame_{saved_count:04d}.jpg")

                cv2.imwrite(frame_file, frame)
                saved_count += 1

            current_frame += 1

        cap.release()

        # safety check
        if saved_count == 0:
            print(f"❌ No frames saved: {video}")
        else:
            print(f"✅ {video} --> {saved_count} frames")

print("🔥 All videos processed correctly!")