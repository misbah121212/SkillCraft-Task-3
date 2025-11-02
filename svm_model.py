import os
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(BASE_DIR, 'dataset', 'training_set')
MODEL_PATH = os.path.join(BASE_DIR, 'svm_model.pkl')

# ------------------------------
# Load images
# ------------------------------
def load_images(folder_name, limit=500, size=(64,64)):
    folder_path = os.path.join(TRAIN_DIR, folder_name)
    if not os.path.exists(folder_path):
        raise FileNotFoundError(f"Folder not found: {folder_path}")
    images = []
    labels = []
    files = os.listdir(folder_path)[:limit]
    for f in files:
        img_path = os.path.join(folder_path, f)
        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.resize(img, size)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            images.append(gray.flatten())
            labels.append(0 if folder_name.lower()=='cats' else 1)
    return images, labels

# Load data
cat_images, cat_labels = load_images('cats')
dog_images, dog_labels = load_images('dogs')

X = np.array(cat_images + dog_images)
y = np.array(cat_labels + dog_labels)

# Shuffle dataset
np.random.seed(42)
shuffle_idx = np.random.permutation(len(y))
X = X[shuffle_idx]
y = y[shuffle_idx]

# Split
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# ------------------------------
# Train SVM
# ------------------------------
if not os.path.exists(MODEL_PATH):
    print("Training SVM model...")
    svm = SVC(kernel='linear', C=1.0)
    svm.fit(X_train, y_train)
    joblib.dump(svm, MODEL_PATH)
    print("Model trained and saved!")
else:
    print("Loading existing SVM model...")
    svm = joblib.load(MODEL_PATH)

# ------------------------------
# Predict
# ------------------------------
def predict_image(img_path):
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError("Image not found")
    img = cv2.resize(img, (64,64))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    features = gray.flatten().reshape(1,-1)
    pred = svm.predict(features)[0]
    return "Cat 🐱" if pred==0 else "Dog 🐶"

# ------------------------------
# Metrics
# ------------------------------
def get_metrics():
    y_pred = svm.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    cm = confusion_matrix(y_val, y_pred)
    return acc, cm
