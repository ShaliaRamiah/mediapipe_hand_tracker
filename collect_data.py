import csv
import os

import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

CAMERA_INDEX = 0
LABEL = "errm excuse me"
OUTPUT_FILE = "gestures.csv"


def normalize_landmarks(hand_landmarks):
    points = []
    for lm in hand_landmarks.landmark:
        points.append((lm.x, lm.y))

    wrist_x, wrist_y = points[0]

    shifted = []
    for x, y in points:
        shifted.append((x - wrist_x, y - wrist_y))

    max_dist = 0.0
    for x, y in shifted:
        dist = (x ** 2 + y ** 2) ** 0.5
        if dist > max_dist:
            max_dist = dist

    if max_dist == 0:
        max_dist = 1.0

    features = []
    for x, y in shifted:
        features.append(x / max_dist)
        features.append(y / max_dist)

    return features


def ensure_header_exists(file_path):
    if os.path.exists(file_path) and os.path.getsize(file_path) > 0:
        return

    header = []
    for i in range(21):
        header.append(f"x_{i}")
        header.append(f"y_{i}")
    header.append("label")

    with open(file_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)


def main():
    ensure_header_exists(OUTPUT_FILE)

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_AVFOUNDATION)

    if not cap.isOpened():
        print(f"Could not open camera at index {CAMERA_INDEX}")
        return

    print(f"Collecting samples for label: {LABEL}")
    print("Press S to save a sample")
    print("Press ESC to quit")

    sample_count = 0

    with mp_hands.Hands(
        model_complexity=0,
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as hands:

        while cap.isOpened():
            success, image = cap.read()
            if not success:
                continue

            image = cv2.flip(image, 1)
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_image)

            cv2.putText(
                image,
                f"Collecting: {LABEL}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )
            cv2.putText(
                image,
                "Press S to save | ESC to quit",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )
            cv2.putText(
                image,
                f"Saved: {sample_count}",
                (20, 115),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]

                mp_drawing.draw_landmarks(
                    image,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                cv2.imshow("Collect Gesture Data", image)
                key = cv2.waitKey(1) & 0xFF

                if key == ord("s"):
                    features = normalize_landmarks(hand_landmarks)
                    row = features + [LABEL]

                    with open(OUTPUT_FILE, "a", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerow(row)

                    sample_count += 1
                    print(f"Saved sample {sample_count} for {LABEL}")

                elif key == 27:
                    break
            else:
                cv2.imshow("Collect Gesture Data", image)
                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()