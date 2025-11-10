Here is a clean **copy-paste ready `README.md` for VS Code**:

---

````md
# Amazon Product Search Autocomplete – Semantic Ensemble System

A hybrid search system that combines **fuzzy matching, semantic embeddings (SBERT), deep learning relevance scoring, and LTR (Learning-to-Rank) ensemble ranking** to deliver accurate autocomplete product suggestions.

---

## 🚀 Setup

### 1️⃣ Clone the repository
```sh
git clone <repository_url>
cd amazon-product-search
````

### 2️⃣ Create and activate a virtual environment

```sh
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows
```

### 3️⃣ Install dependencies

```sh
pip install -r requirements.txt
```

---

## 📦 Dataset

This project uses the **Amazon UK Products 2023 dataset** from Kaggle:

🔗 **Dataset Link:** [https://www.kaggle.com/datasets/asaniczka/amazon-uk-products-dataset-2023](https://www.kaggle.com/datasets/asaniczka/amazon-uk-products-dataset-2023)
After downloading, place the CSV in:

```
data/kaggle_ecommerce_data.csv
```

---

## ⚙️ Data Preparation

1. Preprocess catalog data:

```sh
python src/data_prep.py
```

2. Build fuzzy search index:

```sh
python src/fuzzy_search/fuzzy_index.py
```

3. Generate SBERT embeddings and ranking features:

```sh
python src/embedding_utils.py
```

---

## 🧠 Model Training

### 1️⃣ Train Deep Relevance (DNN) model

*(384-dim SBERT embeddings + 7 custom features)*

```sh
python src/model_dl/train_deep_relevance.py
```

### 2️⃣ Train LightGBM LTR model

```sh
python src/ensemble_ranker/train_ltr.py
```

---

## 🌐 Run API Server

Start FastAPI:

```sh
uvicorn api.app:app --reload
```

### 📌 Autocomplete Endpoint

```
GET /autocomplete?prefix=<search_query>&limit=5
```

---

## 🧩 Code Structure

| Module           | Path                                   |
| ---------------- | -------------------------------------- |
| SBERT Embeddings | `src/embedding_utils.py`               |
| DNN Model        | `src/model_dl/train_deep_relevance.py` |
| LTR Ranking      | `src/ensemble_ranker/`                 |
| Fuzzy Search     | `src/fuzzy_search/fuzzy_index.py`      |
| API Server       | `api/app.py`                           |
| Pipeline Entry   | `main.py`                              |

---

## 🏆 Final Ranking Formula

```
ensemble_score = w1 * dnn_score + w2 * ltr_score
```

Default weights:

```
w1 = 0.5,  w2 = 0.5
```

---

## ✅ Notes

* SBERT improves semantic relevance
* Keep feature dimensions consistent across train & inference
* Retrain models when adding new signals/features
* Cache embeddings for faster search

---

## 🔥 Future Enhancements

* Vector search using **FAISS / HNSW**
* Transformer re-ranker (cross-encoder)
* GPU & Docker deployment
* Redis caching for frequent queries

---

```

---
