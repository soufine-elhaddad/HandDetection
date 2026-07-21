import os
import pickle
import csv
import cv2
import mediapipe as mp
import numpy as np

def load_model(file_path='model.p', fallback_path='model2.p'):
    """Load trained machine learning model from pickle file."""
    target_path = file_path if os.path.exists(file_path) else fallback_path
    if not os.path.exists(target_path):
        raise FileNotFoundError(f"Model file '{file_path}' or '{fallback_path}' not found. Run preproc.py to train a model first.")

    with open(target_path, 'rb') as f:
        model_dict = pickle.load(f)
    return model_dict['model']

def initialize_hands_detector():
    """Initialize MediaPipe hands detector."""
    return mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.3
    )

def draw_hand_landmarks(frame, hand_landmarks):
    """Draw landmarks on the video frame."""
    drawing_spec = mp.solutions.drawing_styles.DrawingSpec(color=(255, 0, 0), thickness=2, circle_radius=2)
    mp.solutions.drawing_utils.draw_landmarks(
        frame,
        hand_landmarks,
        mp.solutions.hands.HAND_CONNECTIONS,
        landmark_drawing_spec=drawing_spec,
        connection_drawing_spec=drawing_spec
    )

def get_normalized_data(hand_landmarks):
    """Extract normalized landmark positions relative to hand bounding box origin."""
    data_list = []
    temp_x = [lm.x for lm in hand_landmarks.landmark]
    temp_y = [lm.y for lm in hand_landmarks.landmark]

    min_x = min(temp_x)
    min_y = min(temp_y)

    for lm in hand_landmarks.landmark:
        data_list.append(lm.x - min_x)
        data_list.append(lm.y - min_y)

    return data_list

def main():
    try:
        model = load_model()
    except FileNotFoundError as e:
        print(e)
        return

    hands = initialize_hands_detector()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not access webcam.")
        return

    print("Starting real-time hand gesture recognition. Press ESC to quit.")

    time_counter = 0
    predicted_char = None
    accumulated_text = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w, _ = frame.shape
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                draw_hand_landmarks(frame, hand_landmarks)

            hand_landmarks = results.multi_hand_landmarks[0]
            data_list = get_normalized_data(hand_landmarks)

            x1 = max(0, int(min(lm.x for lm in hand_landmarks.landmark) * w) - 10)
            y1 = max(0, int(min(lm.y for lm in hand_landmarks.landmark) * h) - 10)
            x2 = min(w, int(max(lm.x for lm in hand_landmarks.landmark) * w) + 10)
            y2 = min(h, int(max(lm.y for lm in hand_landmarks.landmark) * h) + 10)

            prediction = model.predict([np.asarray(data_list)])
            current_predicted_char = str(prediction[0])

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 4)
            cv2.putText(frame, current_predicted_char, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 0), 3, cv2.LINE_AA)

            # Hold gesture stability mechanism (30 frames)
            if current_predicted_char == predicted_char:
                time_counter += 1
                if time_counter == 30:
                    accumulated_text.append(current_predicted_char)
                    time_counter = 0
            else:
                time_counter = 0
                predicted_char = current_predicted_char

            # Display accumulated sign output text
            output_str = "".join(accumulated_text)
            cv2.putText(frame, output_str, (x1, y2 + 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)

        cv2.imshow('Hand Gesture Recognition', frame)
        k = cv2.waitKey(1) & 0xFF
        if k == 27:  # ESC key to exit
            break

    # Save output to CSV file upon completion
    if accumulated_text:
        csv_file_name = "OutputFile.csv"
        with open(csv_file_name, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(accumulated_text)
        print(f"Recognized text saved to '{csv_file_name}'.")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
