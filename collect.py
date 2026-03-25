import cv2
import os
import numpy as np

LABELS = ["NO", "WATER", "THANKYOU", "STOP", "YES"]

SEQ_LENGTH = 20          # frames per sequence
SEQUENCES_PER_CLASS = 60 # collect 60 sequences per label
IMG_SIZE = 64

base_path = "data"
os.makedirs(base_path, exist_ok=True)

cap = cv2.VideoCapture(0)
ret, prev_frame = cap.read()
prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
prev_gray = cv2.GaussianBlur(prev_gray, (5, 5), 0)

def get_hand_box(frame, prev_gray):
    h_frame, w_frame = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    diff = cv2.absdiff(prev_gray, gray)
    _, motion = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
    motion = cv2.dilate(motion, None, iterations=2)

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    skin = cv2.inRange(hsv,
                       np.array([0, 30, 60], dtype=np.uint8),
                       np.array([20, 150, 255], dtype=np.uint8))
    combined = cv2.bitwise_and(motion, skin)

    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, gray

    max_c = max(contours, key=cv2.contourArea)
    if cv2.contourArea(max_c) < 5000:
        return None, gray

    x, y, w, h = cv2.boundingRect(max_c)
    box_size = int((w_frame * h_frame / 3) ** 0.5)
    cx, cy = x + w // 2, y + h // 2
    x1 = max(0, cx - box_size // 2)
    y1 = max(0, cy - box_size // 2)
    x2 = min(w_frame, x1 + box_size)
    y2 = min(h_frame, y1 + box_size)
    return (x1, y1, x2, y2), gray


for label in LABELS:
    label_path = os.path.join(base_path, label)
    os.makedirs(label_path, exist_ok=True)

    existing = len(os.listdir(label_path))
    seq_count = existing

    print(f"\n=== Label: {label} | Need: {SEQUENCES_PER_CLASS} sequences ===")
    print("Press 'r' to record a sequence, 'n' to skip label, 'q' to quit")

    while seq_count < SEQUENCES_PER_CLASS:
        ret, frame = cap.read()
        frame = cv2.flip(frame, 1)
        h_frame, w_frame = frame.shape[:2]

        box, prev_gray = get_hand_box(frame, prev_gray)

        info = f"{label} | Saved: {seq_count}/{SEQUENCES_PER_CLASS}"
        cv2.putText(frame, info, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(frame, "Press R to record", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        if box:
            x1, y1, x2, y2 = box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        cv2.imshow("Collect", frame)
        key = cv2.waitKey(1)

        if key == ord('q'):
            cap.release()
            cv2.destroyAllWindows()
            exit()
        if key == ord('n'):
            break

        if key == ord('r'):
            seq_folder = os.path.join(label_path, f"seq_{seq_count}")
            os.makedirs(seq_folder, exist_ok=True)
            frames_saved = 0
            print(f"  Recording seq_{seq_count}...")

            while frames_saved < SEQ_LENGTH:
                ret, frame = cap.read()
                frame = cv2.flip(frame, 1)
                box, prev_gray = get_hand_box(frame, prev_gray)

                cv2.putText(frame, f"RECORDING {frames_saved}/{SEQ_LENGTH}",
                            (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (0, 0, 255), 2)

                if box:
                    x1, y1, x2, y2 = box
                    roi = frame[y1:y2, x1:x2]
                    if roi.size != 0:
                        roi = cv2.resize(roi, (IMG_SIZE, IMG_SIZE))
                        cv2.imwrite(f"{seq_folder}/{frames_saved}.jpg", roi)
                        frames_saved += 1
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)

                cv2.imshow("Collect", frame)
                cv2.waitKey(1)

            seq_count += 1
            print(f"  ✅ Saved seq_{seq_count - 1}")

cap.release()
cv2.destroyAllWindows()
print("\nCollection complete!")
