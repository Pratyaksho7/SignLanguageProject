import cv2
import torch
import numpy as np
import pyttsx3
import time
from collections import deque
from model import CNN

# ===== CONFIG =====
labels = ["WATER", "NO", "THANKYOU", "STOP", "YES"]
device = torch.device("cpu")

# ===== LOAD MODEL (FIXED) =====
model = CNN(num_classes=len(labels))   # ✅ FIX HERE
model.load_state_dict(torch.load("model.pth", map_location=device))
model.eval()

# ===== TEXT TO SPEECH =====
engine = pyttsx3.init()

# ===== SMOOTHING =====
window = deque(maxlen=15)
last_spoken_time = 0
last_spoken_label = ""

# ===== CAMERA =====
cap = cv2.VideoCapture(0)

ret, prev_frame = cap.read()
prev_frame = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
prev_frame = cv2.GaussianBlur(prev_frame, (5, 5), 0)

# ===== PREPROCESS FUNCTION =====
def preprocess(roi):
    roi = cv2.resize(roi, (64, 64))
    roi = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)

    roi = roi.astype(np.float32) / 255.0
    roi = (roi - 0.5) / 0.5   # SAME as training

    roi = np.transpose(roi, (2, 0, 1))
    roi = np.expand_dims(roi, axis=0)

    return torch.tensor(roi, dtype=torch.float32)

# ===== MAIN LOOP =====
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h_frame, w_frame, _ = frame.shape

    # -------- MOTION DETECTION --------
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    diff = cv2.absdiff(prev_frame, gray)
    _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
    thresh = cv2.dilate(thresh, None, iterations=2)

    # -------- SKIN DETECTION --------
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower = np.array([0, 30, 60], dtype=np.uint8)
    upper = np.array([20, 150, 255], dtype=np.uint8)
    skin_mask = cv2.inRange(hsv, lower, upper)

    combined = cv2.bitwise_and(thresh, skin_mask)
    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        max_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(max_contour)

        if area < 5000:
            cv2.putText(frame, "No Hand", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        else:
            x, y, w, h = cv2.boundingRect(max_contour)

            # ROI box
            box_size = int((w_frame * h_frame / 3) ** 0.5)
            cx, cy = x + w // 2, y + h // 2
            x1 = max(0, cx - box_size // 2)
            y1 = max(0, cy - box_size // 2)
            x2 = min(w_frame, x1 + box_size)
            y2 = min(h_frame, y1 + box_size)

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            roi = frame[y1:y2, x1:x2]

            if roi.size != 0:
                input_tensor = preprocess(roi)

                with torch.no_grad():
                    output = model(input_tensor)
                    probs = torch.softmax(output, dim=1)
                    pred = torch.argmax(probs).item()
                    confidence = probs[0][pred].item()

                window.append(pred)

                # Show live prediction
                cv2.putText(frame, f"{labels[pred]} {confidence:.2f}",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.9, (0, 255, 0), 2)

                # -------- SMOOTHING --------
                if len(window) == 15:
                    final_pred = max(set(window), key=window.count)
                    stable = window.count(final_pred) >= 10
                    window.clear()

                    current_time = time.time()

                    if (stable and confidence > 0.6 and
                        (current_time - last_spoken_time > 2)):

                        print(f"OUTPUT: {labels[final_pred]} ({confidence:.2f})")

                        engine.say(labels[final_pred])
                        engine.runAndWait()

                        last_spoken_time = current_time
                        last_spoken_label = labels[final_pred]
    else:
        cv2.putText(frame, "No Hand", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # Show last spoken
    if last_spoken_label:
        cv2.putText(frame, f"Last: {last_spoken_label}",
                    (50, h_frame - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

    cv2.imshow("Sign Detection", frame)
    prev_frame = gray

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()