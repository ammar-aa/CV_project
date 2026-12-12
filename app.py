from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from tensorflow import keras

CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


@st.cache_resource  # load the model only once; path is relative to this file, not the cwd
def load_model():
    return keras.models.load_model(Path(__file__).parent / "fashion_cnn.keras")


def preprocess(img, invert):
    img = ImageOps.grayscale(img).resize((28, 28))
    if invert:
        # Fashion-MNIST items are light on a dark background
        img = ImageOps.invert(img)
    x = np.array(img, dtype="float32") / 255.0
    return x[None, ..., None]  # shape (1, 28, 28, 1)


st.title("Fashion-MNIST CNN")
model = load_model()

file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])
invert = st.checkbox("Invert colors (use for photos with a light background)", value=True)

if file:
    img = Image.open(file)
    x = preprocess(img, invert)

    col1, col2 = st.columns(2)
    col1.image(img, caption="Original", use_container_width=True)
    col2.image(x[0, ..., 0], caption="What the model sees (28x28)", clamp=True,
               use_container_width=True)

    probs = model.predict(x, verbose=0)[0]
    top = int(np.argmax(probs))
    st.subheader(f"Prediction: {CLASS_NAMES[top]} ({probs[top]:.1%})")
    st.bar_chart(dict(zip(CLASS_NAMES, probs.tolist())))