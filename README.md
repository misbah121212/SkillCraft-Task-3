🐾 TASK 3 – Cat and Dog Image Classification using Support Vector Machine (SVM)
📘 Project Overview

This project focuses on building an image classification model that can automatically distinguish between cats and dogs using Support Vector Machine (SVM), a powerful supervised machine learning algorithm.
The goal is to train a model that accurately classifies an image as either a cat 🐱 or a dog 🐶 based on its extracted visual features.

The project also includes a Streamlit web application that allows users to upload an image and get instant predictions. This makes the solution interactive, user-friendly, and suitable for real-world deployment.

This project is developed as part of the SkillCraft Technology Machine Learning Internship – Task 3.

🎯 Objective

The main objective of this project is to design and implement an image classifier using SVM that can:

Learn from labeled image data of cats and dogs

Identify the optimal boundary (hyperplane) separating the two classes

Predict the category of new, unseen images with good accuracy

Provide an easy-to-use interface via a Streamlit application

This project demonstrates the combination of traditional machine learning and computer vision preprocessing to achieve accurate image classification.

📂 Dataset Details

Dataset Name: Cats and Dogs Dataset
Source: Kaggle – Dogs vs Cats Dataset

📁 Folder Structure After Download
dataset/
├── training_set/
│   ├── cats/
│   └── dogs/
└── test_set/
    ├── cats/
    └── dogs/


Each folder contains hundreds of labeled images for cats and dogs.
These images are used for training and testing the SVM model.

🧰 Technologies and Tools Used
Tool / Library	Purpose
🐍 Python 3.10+	Programming Language
💻 VS Code	Development Environment
📦 pandas, numpy	Data Handling
🧮 scikit-learn	Machine Learning (SVM model)
🖼️ opencv-python (cv2)	Image Processing and Feature Extraction
📊 matplotlib, seaborn	Data Visualization
🌐 streamlit	Web Application Interface
🧱 Project Structure
CatDogClassifier/
│
├── app.py                → Streamlit web app for image prediction
├── svm_model.py          → Model training and feature extraction code
├── dataset/
│   ├── training_set/
│   │   ├── cats/
│   │   └── dogs/
│   └── test_set/
│       ├── cats/
│       └── dogs/
└── trained_model.pkl     → Saved SVM model (optional)

⚙️ Installation and Setup Steps
Step 1 – Create Project Folder
CatDogClassifier

Step 2 – Install Required Libraries

Open your terminal and run:

pip install numpy pandas scikit-learn opencv-python matplotlib seaborn streamlit

Step 3 – Download Dataset

Download the Cats and Dogs dataset from Kaggle and unzip it inside the project folder with this structure:

CatDogClassifier/dataset/training_set/cats
CatDogClassifier/dataset/training_set/dogs
CatDogClassifier/dataset/test_set/cats
CatDogClassifier/dataset/test_set/dogs

Step 4 – Add Python Files

Create two Python files:

svm_model.py → for training and saving the SVM model

app.py → for building the Streamlit interface

💡 Working Process
🧾 1. Data Loading

Images from cats/ and dogs/ folders are loaded using OpenCV (cv2). Each image is resized (e.g., 64×64) for consistency.

🎨 2. Feature Extraction

Each image is converted into a flattened grayscale or RGB feature vector. This converts the 2D image data into 1D arrays suitable for machine learning algorithms.

🔢 3. Label Encoding

Cat → 0

Dog → 1
Labels are assigned automatically based on the folder name.

🧮 4. Training the Model

The dataset is split into training and testing sets.
A Support Vector Machine (SVM) classifier is trained using scikit-learn’s SVC() function.
The model learns to distinguish cats from dogs by finding the optimal decision boundary.

📊 5. Model Evaluation

The trained model is evaluated using metrics such as accuracy and confusion matrix.
A visualization of accuracy and sample predictions is displayed using matplotlib.

🌐 6. Streamlit Web Application

The app lets users:

Upload an image (cat or dog)

Process it using the same feature extraction method

Predict the class instantly
It displays both the uploaded image and the classification result in real time.

📈 Key Code Workflow
🧠 svm_model.py

Loads dataset images

Preprocesses and extracts features

Trains SVM classifier

Displays model performance graphs

🖥️ app.py

Imports the trained model

Allows image upload via Streamlit

Displays uploaded image

Predicts and shows result (Cat 🐱 or Dog 🐶)

📊 Results and Accuracy

The model achieves high classification accuracy on test data.

Visualization graphs show strong class separation between cats and dogs.

The Streamlit interface provides a smooth user experience for testing images interactively.

Example Output:
Image	Predicted Label
cat1.jpg	Cat 🐱
dog2.jpg	Dog 🐶
🌐 Streamlit App Features

📤 Upload any image from your device

🧮 Model processes and predicts instantly

📊 Displays prediction confidence (optional)

🖼️ Shows uploaded image and classification result

⚙️ Simple and intuitive interface

To run:

streamlit run app.py

🧾 Conclusion

This project successfully demonstrates binary image classification using SVM (Support Vector Machine).
Through effective image preprocessing, feature extraction, and model training, the classifier accurately differentiates between cats and dogs.

The integration of Streamlit provides an interactive platform for real-time predictions, showcasing how traditional ML methods can still achieve impressive results in image recognition tasks without deep learning models.

This project is a perfect example of combining computer vision and machine learning in a practical, deployable way.

👩‍💻 Developer Information

Name: Misba Sikandar
Internship: SkillCraft Technology – Machine Learning Internship
Task: Task 3 – Cat and Dog Image Classification using SVM
Tools Used: Python, Scikit-learn, OpenCV, Streamlit, Matplotlib
