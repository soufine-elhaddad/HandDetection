import os
import cv2

def create_directory(directory: str) -> None:
    """Create directory if it does not exist."""
    if not os.path.exists(directory):
        os.makedirs(directory)

def collect_data(class_label: str, data_dir: str = './data', dataset_size: int = 100) -> None:
    """
    Collect webcam images for a specific sign language gesture class.
    
    Args:
        class_label (str): Name or index of the class.
        data_dir (str): Directory where images are saved.
        dataset_size (int): Number of images to capture for this class.
    """
    class_dir = os.path.join(data_dir, str(class_label))
    create_directory(class_dir)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not access the webcam.")
        return

    print(f'Collecting data for class: {class_label}')

    # Wait for user readiness
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        cv2.putText(frame, f'Class "{class_label}" - Press "Q" to Start!', (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.imshow('Hand Gesture Data Collection', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Capture images
    counter = 0
    while counter < dataset_size:
        ret, frame = cap.read()
        if not ret:
            break

        cv2.putText(frame, f'Capturing: {counter}/{dataset_size}', (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.imshow('Hand Gesture Data Collection', frame)
        
        image_path = os.path.join(class_dir, f'{counter}.jpg')
        cv2.imwrite(image_path, frame)
        counter += 1

        k = cv2.waitKey(25) & 0xFF
        if k == 27:  # ESC key to cancel
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    DATA_DIR = './data'
    create_directory(DATA_DIR)

    # List of classes to collect
    CLASSES = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']
    DATASET_SIZE = 100

    for class_label in CLASSES:
        collect_data(class_label, DATA_DIR, DATASET_SIZE)
