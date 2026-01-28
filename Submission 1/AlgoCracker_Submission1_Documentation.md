# ML Challenge 2025: Smart Product Pricing Solution Template

**Team Name:** [Algo Crackers]  
**Team Members:** [Suraj Pratap,Akshat Jain,Tanishq Gupta,Shubham Kumar]  
**Submission Date:** [12/10/2025]

---

## 1. Executive Summary
We present a robust pricing model that combines contextual language understanding from a pretrained BERT encoder with the predictive power of XGBoost. Product descriptions (catalog_content) were converted to 768-dim semantic embeddings using bert-base-uncased (CLS token). Those embeddings served as features to train an XGBoost regressor that predicts product price. Our approach balances semantic-rich text features with a fast, scalable tree-based model to produce accurate price estimates for unseen items.




---

## 2. Methodology Overview

### 2.1 Problem Analysis
*Describe how you interpreted the pricing challenge and key insights discovered during EDA.*

The objective is to predict product price given product metadata and descriptive text. Exploratory analysis revealed rich information in the catalog_content field and noisy/partial signals in other fields (e.g., item_name, brand, unit). Text descriptions were therefore prioritized and encoded with BERT to capture semantics such as model variants, sizes, and attributes that correlate with price.



**Key Observations:**

Many descriptive phrases (brand, unit, numeric specs) strongly correlate with price.

catalog_content contained the most informative textual signal compared to single-field item_name.

Missing values exist; we handled them by filling with empty strings before embedding.


### 2.2 Solution Strategy
*Outline your high-level approach (e.g., multimodal learning, ensemble methods, etc.)*

**Approach Type:** Single-model pipeline (feature extraction via transformer + tree-based regressor).
**Core Innovation:**Use pretrained BERT to produce dense semantic features as input to an XGBoost regressor — leveraging deep language features without expensive end-to-end fine-tuning.

---

## 3. Model Architecture

### 3.1 Architecture Overview
*Describe your model architecture with a simple diagram or flowchart if possible.*

Raw data (.csv) 
   └─> Text extraction: catalog_content (fillna -> str) 
       └─> Tokenization (BERT tokenizer, truncation, max_length=128) 
           └─> BERT (bert-base-uncased) -> CLS token embeddings (768-d) 
               └─> Feature matrix (N x 768) 
                   └─> XGBoost regressor -> Predicted price

### 3.2 Model Components


Text Processing Pipeline:

Preprocessing:

Fill missing catalog_content with empty string.

Optional light cleaning (strip whitespace); no heavy normalization required because BERT tokenization is robust.

Tokenizer & Model:

transformers tokenizer: bert-base-uncased

Model: bert-base-uncased (Hugging Face BertModel)

Tokenization settings: truncation=True, padding=True, max_length=128

Batch size: (example) 16–32 (adjust for GPU memory)

Embedding extraction:

Use outputs.last_hidden_state[:, 0, :] (CLS) → 768-d vector per sample

Save embeddings to bert_embeddings.csv for reuse

Regression Pipeline (XGBoost):

Input: 768-dimensional BERT embeddings (aligned with original rows)

Model: xgboost.XGBRegressor

Key hyperparameters used:

n_estimators=300

learning_rate=0.05

max_depth=6

subsample=0.8

colsample_bytree=0.8

tree_method='hist' (fast, scalable)

Train/test split: 80/20 (random_state=42)

Evaluation: RMSE, R², SMAPE (SMAPE for competition metric if required)


---


## 4. Model Performance

### 4.1 Validation Results

(Insert your best validation numbers here — these were computed on the held-out 20% split.)


RMSE (validation): [33.601]


Notes on performance and behavior

Model shows strong predictive power for price ranges that appear frequently in train data; performance dips for rare/long-tail SKUs with sparse descriptive text.

Tree models (XGBoost) handle numeric target distributions well; consider log-transform of price for heavy skew and then back-transforming predictions if skew is large.


## 5. Conclusion
*Summarize your approach, key achievements, and lessons learned in 2-3 sentences.*
We implemented an effective hybrid pipeline that leverages pretrained language representations (BERT) to encode product descriptions and a robust XGBoost regressor to predict prices. This approach captures nuanced textual signals (model variants, package sizes, brand cues) while remaining computationally efficient at inference time when embeddings are precomputed. Future improvements include ensembling, cross-validated stacking with numerical/metadata features, and hyperparameter tuning for further gains.

---

## Appendix

### A. Code artefacts
*Include drive link for your complete code directory*

Notebook: algo-cracker.ipynb (full training & inference pipeline) [https://drive.google.com/file/d/1pOta0GgFcAnx_hTpVXRph1fl47e-XRxB/view?usp=sharing]


Submission file: submission.csv (two columns: sample_id, price) [https://drive.google.com/file/d/1MbPaib7efqZ0Sh8K47TQ1PTrSKr0-V11/view?usp=sharingk]






**Note:** This is a suggested template structure. Teams can modify and adapt the sections according to their specific solution approach while maintaining clarity and technical depth. Focus on highlighting the most important aspects of your solution.