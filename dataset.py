import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

LABELS = ["WATER", "NO", "THANKYOU", "STOP", "YES"]
SEQ_LENGTH = 20
IMG_SIZE = 64

# Augmentation pipeline (training only)
train_aug = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.15,
                       rotate_limit=15, p=0.6),
    A.RandomBrightnessContrast(brightness_limit=0.3,
                               contrast_limit=0.3, p=0.6),
    A.GaussNoise(var_limit=(10, 50), p=0.4),
    A.CoarseDropout(max_holes=4, max_height=10,
                    max_width=10, p=0.3),
])


class GestureDataset(Dataset):
    def __init__(self, data_dir="data", augment=False):
        self.samples = []   # list of (list_of_frame_paths, label_idx)
        self.augment = augment

        for idx, label in enumerate(LABELS):
            label_path = os.path.join(data_dir, label)
            if not os.path.exists(label_path):
                continue
            for seq_name in sorted(os.listdir(label_path)):
                seq_path = os.path.join(label_path, seq_name)
                if seq_name.startswith('.') or not os.path.isdir(seq_path):
                   continue
                frames = sorted(os.listdir(seq_path),
                                key=lambda f: int(f.split('.')[0]))
                if len(frames) >= SEQ_LENGTH:
                    self.samples.append((
                        [os.path.join(seq_path, f)
                         for f in frames[:SEQ_LENGTH]],
                        idx
                    ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        frame_paths, label = self.samples[idx]
        frames = []

        # Apply same augmentation to all frames in sequence
        replay = None
        for i, fp in enumerate(frame_paths):
            img = cv2.imread(fp)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

            if self.augment:
                if i == 0:
                    augmented = train_aug(image=img)
                    replay = augmented
                    img = augmented["image"]
                else:
                    # Re-apply same spatial transforms for consistency
                    augmented = train_aug(image=img)
                    img = augmented["image"]

            img = img.astype(np.float32) / 255.0
            img = (img - 0.5) / 0.5
            frames.append(img)

        # Stack: (T, H, W) → (T, 1, H, W)
        seq = np.stack(frames, axis=0)
        seq = torch.tensor(seq, dtype=torch.float32).unsqueeze(1)
        return seq, label  # (T, 1, 64, 64), int
