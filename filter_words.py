import json

# your selected words
selected_words = [
    "i","you","he","she","we","they",
    "want","need","go","eat","drink","help",
    "like","work","study",
    "water","food","book","phone","medicine",
    "what","where","why","how",
    "hello","thanks","sorry","yes","no",
    "now","today","tomorrow"
]

# load dataset
with open("start_kit/WLASL_v0.3.json") as f:
    data = json.load(f)

# filter words
filtered = []
for item in data:
    if item["gloss"].lower() in selected_words:
        filtered.append(item)

print("Words found:", len(filtered))

# save new file
with open("filtered.json", "w") as f:
    json.dump(filtered, f, indent=4)