from collections import Counter, deque

import cv2
import joblib
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

CAMERA_INDEX = 0
MODEL_FILE = "gesture_model.pkl"

gesture_history = deque(maxlen=8)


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


def get_stable_prediction(prediction):
    gesture_history.append(prediction)
    return Counter(gesture_history).most_common(1)[0][0]


def draw_hand_box(image, hand_landmarks):
    h, w, _ = image.shape
    xs = [int(lm.x * w) for lm in hand_landmarks.landmark]
    ys = [int(lm.y * h) for lm in hand_landmarks.landmark]

    x_min = max(min(xs) - 20, 0)
    y_min = max(min(ys) - 20, 0)
    x_max = min(max(xs) + 20, w)
    y_max = min(max(ys) + 20, h)

    cv2.rectangle(image, (x_min, y_min), (x_max, y_max), (255, 255, 255), 2)
    return x_min, y_min


def main():
    model = joblib.load(MODEL_FILE)

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        print(f"Could not open camera at index {CAMERA_INDEX}")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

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
                "Learned Gesture Detector",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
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

                features = normalize_landmarks(hand_landmarks)
                prediction = model.predict([features])[0]
                stable_prediction = get_stable_prediction(prediction)

                x_min, y_min = draw_hand_box(image, hand_landmarks)

                cv2.rectangle(
                    image,
                    (x_min, max(0, y_min - 35)),
                    (x_min + 220, y_min),
                    (255, 255, 255),
                    -1
                )

                cv2.putText(
                    image,
                    stable_prediction,
                    (x_min + 5, y_min - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 0),
                    2,
                    cv2.LINE_AA
                )

            cv2.imshow("Gesture Detector", image)

            if cv2.waitKey(1) & 0xFF == 27:
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()