import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torch.optim.lr_scheduler import CosineAnnealingLR
from dataset import GestureDataset, LABELS
from model import FullModel

# -------- Config --------
EPOCHS = 20
BATCH_SIZE = 16
LR = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Training on: {DEVICE}")

# -------- Data --------
full_dataset = GestureDataset(data_dir="data", augment=True)
val_size = int(0.15 * len(full_dataset))
train_size = len(full_dataset) - val_size
train_ds, val_ds = random_split(full_dataset, [train_size, val_size])
val_ds.dataset.augment = False  # no augmentation on val

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                          shuffle=True, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE,
                        shuffle=False, num_workers=0)

print(f"Train: {train_size} | Val: {val_size} | Classes: {len(LABELS)}")

# -------- Model --------
model = FullModel(num_classes=len(LABELS)).to(DEVICE)

optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS)
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

# -------- Training loop --------
best_val_acc = 0.0

for epoch in range(EPOCHS):
    # --- Train ---
    model.train()
    train_loss, correct, total = 0, 0, 0
    for seqs, labels in train_loader:
        seqs = seqs.to(DEVICE)       # (B, T, 1, 64, 64)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(seqs)
        loss = criterion(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        train_loss += loss.item()
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    train_acc = correct / total

    # --- Validate ---
    model.eval()
    val_loss, val_correct, val_total = 0, 0, 0
    with torch.no_grad():
        for seqs, labels in val_loader:
            seqs = seqs.to(DEVICE)
            labels = labels.to(DEVICE)
            outputs = model(seqs)
            loss = criterion(outputs, labels)
            val_loss += loss.item()
            preds = outputs.argmax(dim=1)
            val_correct += (preds == labels).sum().item()
            val_total += labels.size(0)

    val_acc = val_correct / val_total
    scheduler.step()

    print(f"Epoch [{epoch+1:02d}/{EPOCHS}] "
          f"Train Loss: {train_loss/len(train_loader):.3f} "
          f"Train Acc: {train_acc:.3f} | "
          f"Val Loss: {val_loss/len(val_loader):.3f} "
          f"Val Acc: {val_acc:.3f}")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), "model.pth")
        print(f"  ✅ Saved best model (val_acc={val_acc:.3f})")

print(f"\nBest Val Accuracy: {best_val_acc:.3f}")
