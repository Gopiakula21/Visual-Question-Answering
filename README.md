# Visual-Question-Answering
A Streamlit-based Visual Question Answering (VQA) system built using the ViLT transformer model. Users can upload images and ask natural language questions to receive context-aware answers. The project demonstrates multimodal AI by combining computer vision and NLP in an interactive, CPU-friendly application.

"FIRST step to do is: Type this command in the command prompt first to install this libarries before running the app.py : "pip install streamlit transformers torch torchvision pillow"

# Visual Question Answering using Vision–Language Transformers

## 1. Abstract

This project presents a transformer-based Visual Question Answering (VQA) system that performs multimodal reasoning over image and textual inputs. The system leverages a pretrained Vision-and-Language Transformer model to jointly encode visual features and natural language queries, enabling context-aware answer prediction. An interactive interface is developed using Streamlit to facilitate real-time experimentation and evaluation.

---

## 2. Introduction

Visual Question Answering (VQA) is a multimodal AI task that requires a system to understand visual content and answer natural language questions about it. Unlike unimodal tasks, VQA demands joint reasoning across visual perception and linguistic semantics.

This implementation employs a pretrained transformer-based architecture to model cross-modal interactions without relying on region-based object detection pipelines.

---

## 3. Methodology

### 3.1 Model Architecture

The system uses the pretrained model:

# `dandelin/vilt-b32-finetuned-vqa`

This model is based on the **ViLT (Vision-and-Language Transformer)** architecture.

ViLT processes:

* Image patches as visual tokens
* Text tokens from the input question
* Joint multimodal encoding via a transformer encoder

Unlike traditional VQA approaches that use CNN-based feature extractors combined with language models, ViLT directly integrates both modalities within a unified transformer framework, improving computational efficiency.

The model is trained as a classification-based VQA system, predicting answers from a fixed vocabulary learned during fine-tuning.

---

### 3.2 Inference Pipeline

1. Image acquisition via Streamlit interface
2. Text query input from user
3. Preprocessing using # `ViltProcessor`
4. Multimodal encoding through transformer layers
5. Answer prediction using classification head
6. Post-processing and structured output formatting

---

## 4. Implementation Details

The application is implemented in Python using:

* **PyTorch** for tensor operations and model inference
* **Hugging Face Transformers** for pretrained model integration
* **Streamlit** for interactive web-based interface
* **Pillow (PIL)** for image preprocessing

Model loading is optimized using:

```python
## @st.cache_resource
```

This ensures that the transformer model is instantiated only once during runtime, reducing computational overhead during repeated UI interactions.

---

## 5. System Characteristics

* Transformer-based multimodal reasoning
* CPU-compatible execution
* Interactive real-time inference
* Lightweight architecture without object detection backbone
* Modular and extensible design

---

## 6. Limitations

Since the model is trained as a classification-based VQA system, responses are constrained to a predefined answer vocabulary. The system does not generate free-form descriptive text and may lack fine-grained reasoning for complex queries.

---

## 7. Future Work

* Integration of generative vision-language models (e.g., BLIP, LLaVA)
* Attention visualization for interpretability
* Fine-tuning on domain-specific datasets
* Deployment on cloud infrastructure for scalability

---

## 8. Applications

* Assistive vision systems
* Intelligent image retrieval
* Smart surveillance
* Multimodal AI research experimentation



