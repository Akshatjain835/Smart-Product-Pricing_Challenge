

# Smart Product Pricing Challenge

This project solves a product price prediction problem using deep learning and natural language processing.Given noisy e-commerce catalog text, the model predicts the final product price by learning semantic patternsfrom product descriptions and numerical value cues.
A machine learning project to predict optimal product prices by leveraging multimodal data such as product attributes, text descriptions, and images. The solution integrates feature extraction, regression modeling, and end-to-end ML pipelines for accurate e-commerce price prediction.



---
Problem Statement
Accurately predicting product prices from unstructured catalog data is a common real-world challenge ine-commerce platforms. This project aims to predict product prices using textual metadata and numeric signalsderived from raw catalog content.

🔹 Dataset
- 75,000+ training samples
- Fields include:
  - catalog_content (raw product text)
  - image_link
  - price (target variable)
- Data is preprocessed to extract:
  - item_title
  - price_value (numeric signal extracted from text)
 

## 📌 Project Overview

The objective of this project is to build a predictive system that estimates product prices using both **textual** and **visual** information. By combining embeddings from product descriptions and images, the model learns meaningful representations that improve pricing accuracy in competitive online marketplaces.

---

🔹 Feature Engineering
- Extracted clean product titles from noisy catalog text using regex
- Parsed numerical values embedded in descriptions
- Handled missing values and normalized numeric features

🔹 Model Architecture
The model combines:
- BERT (bert-base-uncased) for text representation
- A separate numeric embedding layer for extracted price values
- Concatenated embeddings passed through a regression head

🔹 Training Details
- Framework: PyTorch + HuggingFace Transformers
- Optimizer: AdamW
- Loss: Mean Squared Error
- Mixed precision training (AMP)
- Learning rate warmup and gradient clipping
- GPU acceleration (Tesla T4)


🔹 Results
- Model trained with validation monitoring
- Best checkpoint selected based on validation loss
- Predictions generated for test data

Output
- Saved trained model and tokenizer
- Generated submission CSV with predicted prices
  
---

## 🚀 Getting Started

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/Akshatjain835/Smart-Product-Pricing_Challenge.git
cd Smart-Product-Pricing_Challenge

🛠️ Tech Stack

Python

PyTorch / TensorFlow – Embedding models

Scikit-Learn – Regression & evaluation

OpenCV / PIL – Image processing

Pandas & NumPy – Data handling

Matplotlib / Seaborn – Visualization



