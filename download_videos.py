import os
import json

os.makedirs("videos", exist_ok=True)

with open("filtered.json") as f:
    data = json.load(f)

for item in data:
    word = item["gloss"]

    for instance in item["instances"]:
        url = instance.get("url")
        video_id = instance.get("video_id")

        if not url or not video_id:
            continue

        filename = f"videos/{word}_{video_id}.mp4"

        # skip if already downloaded
        if os.path.exists(filename):
            continue

        print(f"Downloading: {filename}")

        command = f'python -m yt_dlp -f mp4 -o "{filename}" "{url}" >nul 2>&1'
        os.system(command)