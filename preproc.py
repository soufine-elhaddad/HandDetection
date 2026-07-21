import os
import pickle
import cv2
import mediapipe as mp
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

mp_hands = mp.solutions.hands

DATA_DIR = './data'
MODEL_FILE = 'model.p'

def process_image(img_path: str, hands_detector) -> list:
    """
    Extract normalized 2D hand landmark coordinates from an image.
    
    Args:
        img_path (str): Path to image file.
        hands_detector: MediaPipe Hands instance.

    Returns:
        list: Normalized landmark coordinates relative to bounding box origin.
    """
    data_list = []
    temp_x = []
    temp_y = []

    img = cv2.imread(img_path)
    if img is None:
        return data_list

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands_detector.process(img_rgb)
    
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            for landmark in hand_landmarks.landmark:
                temp_x.append(landmark.x)
                temp_y.append(landmark.y)

            min_x = min(temp_x)
            min_y = min(temp_y)

            for landmark in hand_landmarks.landmark:
                data_list.append(landmark.x - min_x)
                data_list.append(landmark.y - min_y)

    return data_list

def main():
    if not os.path.exists(DATA_DIR):
        print(f"Data directory '{DATA_DIR}' not found. Run dataset collection first.")
        return

    hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.3)

    data = []
    labels = []

    print("Extracting hand landmarks from dataset...")
    classes = [d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))]
    
    for dir_ in classes:
        class_path = os.path.join(DATA_DIR, dir_)
        for img_name in os.listdir(class_path):
            img_full_path = os.path.join(class_path, img_name)
            data_list = process_image(img_full_path, hands)

            if data_list:
                data.append(data_list)
                labels.append(dir_)

    hands.close()

    if not data:
        print("No hand landmark data extracted. Please ensure dataset images contain visible hands.")
        return

    print(f"Extracted features for {len(data)} samples across {len(set(labels))} classes.")

    x_train, x_test, y_train, y_test = train_test_split(
        data, labels, test_size=0.2, shuffle=True, stratify=labels
    )

    print("Training RandomForest Classifier...")
    model = RandomForestClassifier()
    model.fit(x_train, y_train)

    y_predict = model.predict(x_test)
    score = accuracy_score(y_test, y_predict)
    print(f"Model Accuracy: {score * 100:.2f}%")

    with open(MODEL_FILE, 'wb') as f:
        pickle.dump({'model': model}, f)

    # Save duplicate for backward compatibility with model2.p
    with open('model2.p', 'wb') as f:
        pickle.dump({'model': model}, f)

    print(f"Model successfully saved to '{MODEL_FILE}'.")

if __name__ == "__main__":
    main()
