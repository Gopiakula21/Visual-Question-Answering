import streamlit as st
from transformers import ViltProcessor, ViltForQuestionAnswering
import torch
from PIL import Image

# Page configuration
st.set_page_config(page_title="Visual Question Answering", layout="centered")

st.title("Visual Question Answering App")
st.write("Upload an image and ask any question about it.")

# Load model only once (important for speed)
@st.cache_resource
def load_model():
    processor = ViltProcessor.from_pretrained("dandelin/vilt-b32-finetuned-vqa")
    model = ViltForQuestionAnswering.from_pretrained("dandelin/vilt-b32-finetuned-vqa")
    return processor, model

processor, model = load_model()

# Image uploader
uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

# Question input
question = st.text_input("Ask your question about the image:")

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    if question:
        with st.spinner("Analyzing..."):
            inputs = processor(image, question, return_tensors="pt")
            outputs = model(**inputs)

            answer_idx = outputs.logits.argmax(-1).item()
            short_answer = model.config.id2label[answer_idx]

            # Expanding short answer into descriptive text
            detailed_answer = f""" **{short_answer}**. """

        st.subheader("Answer:")
        st.write(detailed_answer)
