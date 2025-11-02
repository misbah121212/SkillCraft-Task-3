import streamlit as st
import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import random

from svm_model import predict_image, get_metrics, X_val, y_val

# ------------------------------
# STREAMLIT CONFIG
# ------------------------------
st.set_page_config(
    page_title="🐾 Cat vs Dog Classifier",
    page_icon="🐱🐶",
    layout="centered"
)

st.title("🐾 Cat vs Dog Image Classifier using SVM")
st.write("Upload an image and the model will predict whether it's a **Cat 🐱** or a **Dog 🐶**!")

# ------------------------------
# IMAGE UPLOAD & PREDICTION
# ------------------------------
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    temp_path = "temp_image.jpg"
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.read())

    # Show uploaded image
    st.image(temp_path, caption="Uploaded Image", use_container_width=True)

    # Predict
    if st.button("🔍 Predict"):
        with st.spinner("Predicting..."):
            try:
                label = predict_image(temp_path)
                st.success(f"Prediction: **{label}**")
            except Exception as e:
                st.error(f"Error: {e}")

# ------------------------------
# MODEL DASHBOARD
# ------------------------------
st.markdown("---")
st.subheader("📊 Model Evaluation Dashboard")

accuracy, conf_matrix = get_metrics()
st.write(f"**Validation Accuracy:** {accuracy*100:.2f}%")

# Confusion Matrix
fig, ax = plt.subplots()
sns.heatmap(
    conf_matrix,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Cat 🐱", "Dog 🐶"],
    yticklabels=["Cat 🐱", "Dog 🐶"]
)
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.title("Confusion Matrix")
st.pyplot(fig)

# ------------------------------
# SAMPLE VALIDATION IMAGES
# ------------------------------
st.subheader("🖼️ Sample Validation Images with Labels")

sample_indices = random.sample(range(len(X_val)), 3)  # show 3 random samples
for idx in sample_indices:
    img_array = X_val[idx].reshape(64, 64)
    true_label = "Cat 🐱" if y_val[idx]==0 else "Dog 🐶"
    st.image(img_array, caption=f"Actual: {true_label}", width=150)

st.markdown("---")
st.caption("Developed by Misba Sikandar | SkillCraft Internship 2025")
