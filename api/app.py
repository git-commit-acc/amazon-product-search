# from fastapi import FastAPI, Query
# from fastapi.responses import HTMLResponse
# import pandas as pd
# import pickle
# import numpy as np
# from fuzzywuzzy import fuzz, process
# from src.ensemble_ranker.predict import combined_predict
# import tensorflow.keras.models
# import lightgbm as lgb

# app = FastAPI()

# PRODUCTS = pd.read_csv('data/processed_products.csv')
# INDEX = pickle.load(open('src/fuzzy_search/fuzzy_index.pkl', 'rb'))
# LTR_MODEL = lgb.Booster(model_file='src/ensemble_ranker/ranker_model.txt')
# DNN_MODEL = tensorflow.keras.models.load_model('src/model_dl/dnn_model.h5')

# FEATURES = ['stars_norm', 'reviews', 'isBestSeller', 'boughtInLastMonth', 'price']

# def format_html_table(results):
#     html = "<table border=1 cellpadding=5 cellspacing=0>"
#     html += "<tr><th>Title</th><th>Fuzzy Score</th><th>LTR Score</th><th>DNN Score</th><th>Ensemble Score</th></tr>"
#     for r in results:
#         html += f"<tr><td>{r['title']}</td><td>{r['fuzzy_score']:.3f}</td><td>{r['ltr_score']:.3f}</td><td>{r['dnn_score']:.3f}</td><td>{r['ensemble_score']:.3f}</td></tr>"
#     html += "</table>"
#     return html

# @app.get("/")
# def health_check():
#     return {"status": "healthy", "message": "Autocomplete API running"}

# @app.get("/autocomplete", response_class=HTMLResponse)
# def autocomplete(prefix: str = Query(..., min_length=2), limit: int = 5):
#     prefix_lower = prefix.lower()
#     fuzzy_candidates = process.extract(prefix_lower, INDEX['titles_lower'], limit=limit*10, scorer=fuzz.ratio)

#     rows = []
#     seen = set()
#     for title_lower, fuzzy_score in fuzzy_candidates:
#         if title_lower in seen:
#             continue
#         seen.add(title_lower)
#         idx = INDEX['titles_lower'].index(title_lower)
#         prod = PRODUCTS[PRODUCTS['title'] == INDEX['titles'][idx]].iloc[0]
#         prefix_match = int(title_lower.startswith(prefix_lower))
#         rows.append({
#             "title": prod["title"],
#             "stars_norm": prod["stars_norm"],
#             "reviews": prod["reviews"],
#             "isBestSeller": prod["isBestSeller"],
#             "boughtInLastMonth": prod["boughtInLastMonth"],
#             "price": prod["price"],
#             "fuzzy_score": fuzzy_score / 100,
#             "prefix_match": prefix_match
#         })
#         if len(rows) >= limit * 10:
#             break

#     if not rows:
#         return HTMLResponse(f"<h3>No results for '{prefix}'</h3>", status_code=404)

#     candidates_df = pd.DataFrame(rows)
#     results = combined_predict(prefix, candidates_df, LTR_MODEL, DNN_MODEL)
#     table_html = format_html_table(results)

#     return HTMLResponse(content=f"<h2>Top {limit} autocomplete results for '{prefix}'</h2>{table_html}")


from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse
import os
import pandas as pd
import pickle
import numpy as np
from fuzzywuzzy import fuzz, process
import tensorflow as tf
# from src.embedding_utils import glove_sentence_embedding
from src.ensemble_ranker.predict import combined_predict
from src.model_dl.train_deep_relevance import create_dnn_model
import lightgbm as lgb

app = FastAPI()

PRODUCTS = pd.read_csv('data/processed_products.csv')
INDEX = pickle.load(open('src/fuzzy_search/fuzzy_index.pkl', 'rb'))
LTR_MODEL = lgb.Booster(model_file='src/ensemble_ranker/ranker_model.txt')

DNN_MODEL_PATH = 'src/model_dl/dnn_model.h5'
dnn_model = None  # global variable

def train_and_save_dnn_model():
    print("Training DNN model as it does not exist...")
    # Dummy minimal dataset for example - replace with your training logic
    X_query = np.random.randn(100, 384)
    X_title = np.random.randn(100, 384)
    X_features = np.random.randn(100, 7)
    y = np.random.randint(0, 2, size=(100, 1))

    model = create_dnn_model(embed_dim=384, num_features=7)
    model.fit([X_query, X_title, X_features], y, epochs=1, batch_size=16)
    os.makedirs('src/model_dl', exist_ok=True)
    model.save(DNN_MODEL_PATH)
    print("DNN model training completed and saved.")

@app.on_event("startup")
def startup_event():
    global dnn_model
    if not os.path.exists(DNN_MODEL_PATH):
        train_and_save_dnn_model()
    dnn_model = tf.keras.models.load_model(DNN_MODEL_PATH)
    print("DNN model loaded for inference.")

FEATURES = ['stars_norm', 'reviews', 'isBestSeller', 'boughtInLastMonth', 'price']

def format_html_table(results):
    html = "<table border=1 cellpadding=5 cellspacing=0>"
    html += "<tr><th>Title</th><th>Fuzzy Score</th><th>LTR Score</th><th>DNN Score</th><th>Ensemble Score</th></tr>"
    for r in results:
        html += f"<tr><td>{r['title']}</td><td>{r['fuzzy_score']:.3f}</td><td>{r['ltr_score']:.3f}</td><td>{r['dnn_score']:.3f}</td><td>{r['ensemble_score']:.3f}</td></tr>"
    html += "</table>"
    return html

@app.get("/autocomplete", response_class=HTMLResponse)
def autocomplete(prefix: str = Query(..., min_length=2), limit: int = 5):
    prefix_lower = prefix.lower()
    fuzzy_candidates = process.extract(prefix_lower, INDEX['titles_lower'], limit=limit*10, scorer=fuzz.ratio)

    feature_rows = []
    seen_titles = set()
    for title_lower, fuzzy_score in fuzzy_candidates:
        if title_lower in seen_titles:
            continue
        seen_titles.add(title_lower)
        idx = INDEX['titles_lower'].index(title_lower)
        prod = PRODUCTS[PRODUCTS['title'] == INDEX['titles'][idx]].iloc[0]
        prefix_match = int(title_lower.startswith(prefix_lower))
        feature_rows.append({
            'title': prod['title'],
            'stars_norm': prod['stars_norm'],
            'reviews': prod['reviews'],
            'isBestSeller': prod['isBestSeller'],
            'boughtInLastMonth': prod['boughtInLastMonth'],
            'price': prod['price'],
            'fuzzy_score': fuzzy_score / 100,
            'prefix_match': prefix_match,
        })
        if len(feature_rows) >= limit*10:
            break

    if not feature_rows:
        return HTMLResponse(f"<h3>No results for '{prefix}'</h3>", status_code=404)

    candidates_df = pd.DataFrame(feature_rows)
    # Use the global loaded model
    results = combined_predict(prefix, candidates_df, LTR_MODEL, dnn_model)
    table_html = format_html_table(results)
    return HTMLResponse(content=f"<h2>Top {limit} autocomplete results for '{prefix}'</h2>{table_html}")
