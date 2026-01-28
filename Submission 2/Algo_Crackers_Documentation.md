# ML Challenge 2025: Smart Product Pricing Solution Template

Team Name: Algo Crackers
Team Members: Suraj Pratap, Akshat Jain,Tanishq gupta ,Shubham kumar
Submission Date: 13 October 2025

---

## 1. Executive Summary
Our solution leverages NLP-based price extraction and prediction using BERT (Bidirectional Encoder Representations from Transformers). We preprocess catalog content to extract product titles and values, then fine-tune a transformer-based model to predict optimal product prices. Our key innovation lies in combining semantic text understanding with numeric value embeddings, achieving improved price estimation accuracy.



---

## 2. Methodology Overview

### 2.1 Problem Analysis
The goal was to predict product prices from unstructured catalog data containing textual descriptions and metadata.
During Exploratory Data Analysis (EDA), we found:

Text fields like catalog_content contained key price and title information embedded in natural language.

Many rows were missing structured price_value and item_name data, which required text parsing.

The dataset included noise and incomplete records that needed preprocessing.

Key Observations:

Extracting “Item Name” and “Value” patterns significantly improved model interpretability.

Price distributions were skewed, indicating the need for normalization.

Text data carried strong contextual signals about category and brand affecting pricing.

**Key Observations:**

### 2.2 Solution Strategy
We adopted a hybrid deep learning approach combining text understanding (via transformers) and numeric value embeddings.

**Approach Type:** :Hybrid (Transformer + Numeric Embedding)
**Core Innovation:** : Integration of BERT-based semantic embeddings with extracted numeric price features, fine-tuned using a regression head for robust price prediction.

---

## 3. Model Architecture

### 3.1 Architecture Overview
Flow:

Raw text (catalog_content) → Text Parser → Extract item_title and price_value

item_title → Tokenized using BERT tokenizer

Encoded features from BERT + numeric embedding (price value) → Dense layers

Output: Predicted price


### 3.2 Model Components

Text Processing Pipeline:

Preprocessing steps: Regex-based extraction of Item Name: and Value: from catalog text

Model type: bert-base-uncased

Key parameters:

Max sequence length = 64

Batch size = 16

Learning rate = 2e-5

WEIGHT_DECAY = 0.02
WARMUP_RATIO = 0.1
VALUE_EMB_DIM = 128
HIDDEN_DENSE = 384

Numeric Processing Pipeline:

Preprocessing steps: Parsing and scaling of price_value

Model type: Dense embedding layer (128 dimensions)

Integration: Concatenated with BERT’s pooled output before regression head

Key parameters: Hidden dense layer size = 256, dropout applied for regularization


---



## 4. Conclusion
Our model effectively combines language understanding with numeric reasoning to predict product prices from semi-structured catalog data. Key achievements include robust extraction pipelines, fine-tuned BERT integration, and improved generalization. Future enhancements could involve multimodal integration with image data and fine-tuning on domain-specific.


Submission File (Code File drive link): [https://drive.google.com/file/d/14P0pc_AQYCaLxRE1c-weN0nsDkjXS6GB/view?usp=drive_link]
Submission CSV File link: [https://drive.google.com/file/d/1XuPoAV7ga_yv9L3NGTvlz2BH3yV4ZAZF/view?usp=sharing]