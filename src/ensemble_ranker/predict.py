import numpy as np
from src.embedding_utils import sbert_sentence_embedding  # Use SBERT embeddings
from sklearn.metrics.pairwise import cosine_similarity

# Keep the original LTR feature columns used during training
FEATURE_COLS = ['fuzzy_score', 'prefix_match', 'stars_norm', 'log_reviews', 'isBestSeller']

def ensure_features(df, expected_cols=FEATURE_COLS):
    for col in expected_cols:
        if col not in df.columns:
            df[col] = 0  # Provide default 0 if missing
    return df[expected_cols]

def combined_predict(query, candidates_df, ltr_model, dnn_model):
    # Compute SBERT embedding for the user query
    query_emb = sbert_sentence_embedding(query)

    # Precompute SBERT embeddings of product titles once per candidate batch
    candidates_df['title_emb'] = candidates_df['title'].apply(lambda x: sbert_sentence_embedding(x))

    results = []
    for _, row in candidates_df.iterrows():
        title_emb = row['title_emb']

        # Calculate cosine similarity between query and candidate title embeddings
        cos_sim = cosine_similarity(query_emb.reshape(1, -1), title_emb.reshape(1, -1))[0][0]

        # Prepare features for DNN input: add cos_sim as a new semantic feature
        features_array = np.array([
            row['stars_norm'],
            np.log1p(row['reviews']) if 'reviews' in row else 0,
            row['isBestSeller'],
            np.log1p(row['boughtInLastMonth']) if 'boughtInLastMonth' in row else 0,
            np.log1p(row['price']) if 'price' in row else 0,
            row.get('fuzzy_score', 0),
            cos_sim  # new semantic similarity feature included for DNN
        ]).reshape(1, -1)

        dnn_score = dnn_model.predict([query_emb.reshape(1, 384), title_emb.reshape(1, 384), features_array.reshape(1, -1)])[0][0]

        # Ensure LTR features' presence & order
        df_for_ltr = ensure_features(candidates_df)
        ltr_features = df_for_ltr.values
        ltr_score = ltr_model.predict(ltr_features)[0]

        # Ensemble score as weighted average
        ensemble_score = 0.5 * dnn_score + 0.5 * ltr_score

        results.append({
            'title': row['title'],
            'fuzzy_score': row.get('fuzzy_score', 0),
            'ltr_score': ltr_score,
            'dnn_score': dnn_score,
            'cosine_sim': cos_sim,
            'ensemble_score': ensemble_score
        })

    results.sort(key=lambda x: x['ensemble_score'], reverse=True)
    return results[:5]


# FEATURE_COLS = ['fuzzy_score', 'prefix_match', 'stars_norm', 'log_reviews', 'isBestSeller']

# def ensure_features(df, expected_cols=FEATURE_COLS):
#     for col in expected_cols:
#         if col not in df.columns:
#             df[col] = 0  # or suitable default
#     return df[expected_cols]

# def combined_predict(query, candidates_df, ltr_model, dnn_model):
#     query_emb = glove_sentence_embedding(query)

#     results = []
#     for _, row in candidates_df.iterrows():
#         title_emb = glove_sentence_embedding(row['title'])

#         features_array = np.array([
#             row['stars_norm'],
#             np.log1p(row['reviews']) if 'reviews' in row else 0,
#             row['isBestSeller'],
#             np.log1p(row['boughtInLastMonth']) if 'boughtInLastMonth' in row else 0,
#             np.log1p(row['price']) if 'price' in row else 0,
#             row.get('fuzzy_score', 0),
#         ]).reshape(1, -1)

#         dnn_score = dnn_model.predict([query_emb.reshape(1, -1), title_emb.reshape(1, -1), features_array])[0][0]

#         # Before predicting, ensure proper columns present and ordered correctly
#         df_for_ltr = ensure_features(candidates_df)
#         ltr_features = df_for_ltr.values

#         ltr_score = ltr_model.predict(ltr_features)[0]

#         ensemble_score = 0.5 * dnn_score + 0.5 * ltr_score

#         results.append({
#             'title': row['title'],
#             'fuzzy_score': row.get('fuzzy_score', 0),
#             'ltr_score': ltr_score,
#             'dnn_score': dnn_score,
#             'ensemble_score': ensemble_score
#         })

#     results.sort(key=lambda x: x['ensemble_score'], reverse=True)
#     return results[:5]
