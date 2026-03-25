# 🤟 Sign Language Gesture Recognition

A real-time sign language gesture recognition system using computer vision and deep learning. The system detects hand gestures via webcam and speaks the recognized word aloud using text-to-speech.

---

## 📽️ Demo

> Point your hand at the camera → gesture is detected → word is spoken aloud in real time.

**Supported Gestures:**

| Label | Gesture |
|-------|---------|
| ✋ STOP | Stop / Halt |
| 💧 WATER | Water |
| ✅ YES | Yes |
| ❌ NO | No |
| 🙏 THANKYOU | Thank You |

---

## 🗂️ Project Structure

```
SignLanguageProject/
│
├── data/                        # Collected training data
│   ├── WATER/
│   │   ├── seq_0/
│   │   │   ├── 0.jpg ... 29.jpg
│   │   └── seq_1/ ...
│   ├── NO/
│   ├── THANKYOU/
│   ├── STOP/
│   └── YES/
│
├── model.py                     # CNN architecture
├── collect.py                   # Data collection script (webcam)
├── train.py                     # Model training script (Kaggle/GPU)
├── inference.py                 # Real-time inference script
├── model.pth                    # Trained model weights
└── README.md
```

---

## ⚙️ How It Works

```
Webcam Feed
    │
    ▼
Motion Detection (frame diff)
    +
Skin Detection (HSV masking)
    │
    ▼
Hand Contour Extraction
    │
    ▼
1/3 Screen Area Crop (centered on hand)
    │
    ▼
Preprocess: Resize 64×64 → RGB → Normalize
    │
    ▼
CNN Model (trained on Kaggle)
    │
    ▼
Temporal Smoothing (15-frame window, 10/15 votes)
    │
    ▼
Text-to-Speech Output (pyttsx3)
```

---

## 🚀 Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/your-username/SignLanguageProject.git
cd SignLanguageProject
```

### 2. Install dependencies

```bash
pip install opencv-python torch torchvision numpy pyttsx3 albumentations
```

### 3. Collect your own data (optional)

Run the data collection script and press `r` to record each gesture sequence:

```bash
python collect.py
```

- Edit `label = "WATER"` at the top to switch gesture class
- Each press of `r` records **30 frames** as one sequence
- Aim for **20–30 sequences per class** for good coverage

### 4. Train the model

Upload the `data/` folder to Kaggle and run `train.py` on a GPU instance.

```bash
python train.py
```

Download the output `model.pth` and place it in the project root.

### 5. Run inference

```bash
python inference.py
```

| Key | Action |
|-----|--------|
| `q` | Quit |

---

## 🧠 Model Architecture

```
Input: (3, 64, 64)  — RGB image

Conv2d(3 → 16, 3×3)  → ReLU → MaxPool(2×2)   # 64→32
Conv2d(16 → 32, 3×3) → ReLU → MaxPool(2×2)   # 32→16

Flatten → Linear(32×16×16 → 128) → ReLU → Linear(128 → 5)

Output: 5-class logits
```

**Training details:**
- Optimizer: Adam (lr=0.001)
- Loss: CrossEntropyLoss
- Epochs: 10
- Batch size: 16
- Train/Val split: 85/15
- Augmentation: Affine, GaussNoise, CoarseDropout

---

## 📦 Dependencies

| Package | Purpose |
|---------|---------|
| `opencv-python` | Webcam capture, motion & skin detection |
| `torch` + `torchvision` | Model training and inference |
| `albumentations` | Training augmentations |
| `numpy` | Array operations |
| `pyttsx3` | Offline text-to-speech |

---

## ⚠️ Known Issues & Tips

- **Poor lighting** degrades skin detection significantly — use a well-lit environment
- **Dark skin tones** may need HSV range tuning in `collect.py` and `inference.py`
- The model is trained on your own hand — it may not generalize to other people without retraining
- If only 1–2 gestures are predicted, check that `model.py` architecture matches training exactly (especially `Conv2d(3, ...)` — RGB input, not grayscale)

---

## 🔧 Troubleshooting

**Model only predicts 2 out of 5 classes:**
- Make sure `model.py` uses `Conv2d(3, ...)` (RGB), not `Conv2d(1, ...)` (grayscale)
- Ensure inference preprocessing matches training: `BGR→RGB → /255 → normalize(0.5, 0.5)`

**No hand detected:**
- Ensure good lighting and a plain background
- Adjust HSV thresholds in the skin detection block if needed

**Text-to-speech not working on Linux:**
```bash
sudo apt-get install espeak
```

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

## 🙌 Acknowledgements

- Model trained on [Kaggle](https://www.kaggle.com/) using free GPU
- Augmentation via [Albumentations](https://albumentations.ai/)
- Hand detection via OpenCV HSV skin segmentation + motion detection
