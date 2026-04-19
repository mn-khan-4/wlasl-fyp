import os
import cv2
import time
import torch
import numpy as np
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

# =====================
# CONFIG
# =====================
DATA_DIR = "frames"
IMG_SIZE = 224
SEQUENCE_LENGTH = 30
BATCH_SIZE = 8
EPOCHS = 15
LR = 0.0001

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =====================
# DATASET
# =====================
class SignDataset(Dataset):
    def __init__(self, data_dir):
        self.data = []
        self.labels = []
        self.class_names = sorted(os.listdir(data_dir))

        for label, class_name in enumerate(self.class_names):
            class_path = os.path.join(data_dir, class_name)

            for video in os.listdir(class_path):
                video_path = os.path.join(class_path, video)
                self.data.append(video_path)
                self.labels.append(label)

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.data)

    def load_frames(self, folder):
        frames = sorted(os.listdir(folder))

        valid_frames = []
        for f in frames:
            img_path = os.path.join(folder, f)
            img = cv2.imread(img_path)
            if img is not None:
               valid_frames.append(f)

        total = len(valid_frames)

        if total == 0:
           raise ValueError(f"No valid images in {folder}")

        if total >= SEQUENCE_LENGTH:
            idxs = np.linspace(0, total - 1, SEQUENCE_LENGTH).astype(int)
        else:
            idxs = list(range(total)) + [total - 1] * (SEQUENCE_LENGTH - total)

        sequence = []
        for i in idxs:
            img_path = os.path.join(folder, valid_frames[i])
            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = self.transform(img)
            sequence.append(img)

        return torch.stack(sequence)
    
    def __getitem__(self, idx):
        frames = self.load_frames(self.data[idx])
        label = self.labels[idx]
        return frames, label

# =====================
# MODEL
# =====================
class CNNLSTM(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        base_model = models.mobilenet_v2(weights="IMAGENET1K_V1")
        self.cnn = base_model.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.lstm = nn.LSTM(
            input_size=1280,
            hidden_size=256,
            num_layers=1,
            batch_first=True
        )

        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        batch_size, seq_len, c, h, w = x.size()

        x = x.view(batch_size * seq_len, c, h, w)
        x = self.cnn(x)
        x = self.pool(x)
        x = x.view(batch_size, seq_len, -1)

        lstm_out, _ = self.lstm(x)
        out = lstm_out[:, -1, :]
        out = self.fc(out)

        return out

# =====================
# TRAIN
# =====================
def train():
    dataset = SignDataset(DATA_DIR)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = CNNLSTM(num_classes=len(dataset.class_names)).to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    # Resume training if checkpoint exists
    start_epoch = 0
    best_acc = 0

    if os.path.exists("checkpoint.pth"):
        checkpoint = torch.load("checkpoint.pth")
        model.load_state_dict(checkpoint['model_state'])
        optimizer.load_state_dict(checkpoint['optimizer_state'])
        start_epoch = checkpoint['epoch'] + 1
        best_acc = checkpoint.get('best_acc', 0)
        print(f"🔁 Resuming from epoch {start_epoch}")

    start_time = time.time()

    for epoch in range(start_epoch, EPOCHS):
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for frames, labels in dataloader:
            frames = frames.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(frames)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        acc = 100 * correct / total

        print(f"Epoch [{epoch+1}/{EPOCHS}] Loss: {total_loss:.4f} | Accuracy: {acc:.2f}%")

        # Save checkpoint every epoch
        torch.save({
            'epoch': epoch,
            'model_state': model.state_dict(),
            'optimizer_state': optimizer.state_dict(),
            'best_acc': best_acc
        }, "checkpoint.pth")

        # Save best model
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), "best_model.pth")
            print("🔥 Best model saved!")

    end_time = time.time()
    total_time = (end_time - start_time) / 60

    print(f"\n⏱️ Total Training Time: {total_time:.2f} minutes")
    print(f"🏆 Best Accuracy: {best_acc:.2f}%")

    # Final save
    torch.save(model.state_dict(), "final_model.pth")
    print("✅ Final model saved!")

# =====================
# RUN
# =====================
if __name__ == "__main__":
    train()