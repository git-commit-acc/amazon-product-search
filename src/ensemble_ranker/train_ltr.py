# import numpy as np
# import pandas as pd
# import lightgbm as lgb
# from fuzzywuzzy import fuzz

# def train_ranker():
#     df = pd.read_csv('data/processed_products.csv')
#     rows = []
#     for qid in range(1000):
#         query = np.random.choice(df['title']).lower()
#         max_len = min(len(query), 10)
#         if max_len <= 3:
#             prefix_length = max_len
#         else:
#             prefix_length = np.random.randint(3, max_len)
#         prefix = query[:prefix_length]
#         candidates = df.sample(min(15, len(df)))
#         for _, prod in candidates.iterrows():
#             title = str(prod['title']).lower()
#             fuzz_score = fuzz.ratio(prefix, title) / 100
#             prefix_match = int(title.startswith(prefix))
#             label = (
#                 prefix_match * 0.3
#                 + fuzz_score * 0.2
#                 + prod['stars_norm'] * 0.2
#                 + np.log1p(prod['reviews']) / np.log1p(df['reviews'].max()) * 0.15
#                 + prod['isBestSeller'] * 0.1
#                 + np.log1p(prod['boughtInLastMonth']) / np.log1p(df['boughtInLastMonth'].max()) * 0.05
#                 - np.log1p(prod['price']) / np.log1p(df['price'].max()) * 0.05
#             )
#             label = max(0, min(1, label + np.random.normal(0, 0.05)))
#             rows.append({
#                 'group': qid,
#                 'label': label,
#                 'fuzzy_score': fuzz_score,
#                 'prefix_match': prefix_match,
#                 'stars_norm': prod['stars_norm'],
#                 'log_reviews': np.log1p(prod['reviews']),
#                 'isBestSeller': prod['isBestSeller'],
#                 'log_bought': np.log1p(prod['boughtInLastMonth']),
#                 'log_price': np.log1p(prod['price']),
#             })
#     train = pd.DataFrame(rows)
#     features = ['fuzzy_score', 'prefix_match', 'stars_norm', 'log_reviews', 'isBestSeller', 'log_bought', 'log_price']
#     X = train[features]
#     y = train['label']
#     groups = train.groupby('group').size().values
#     ranker = lgb.LGBMRanker(objective='lambdarank', metric='ndcg', n_estimators=80, learning_rate=0.1, verbose=-1)
#     ranker.fit(X, y, group=groups)
#     ranker.booster_.save_model('src/ensemble_ranker/ranker_model.txt')
#     print("Learning-to-Rank model trained and saved.")
import numpy as np
import pandas as pd
import lightgbm as lgb
from fuzzywuzzy import fuzz

def train_ranker():
    df = pd.read_csv('data/processed_products.csv')

    rows = []
    for qid in range(700):
        # Sample a random product title prefix as query
        query = np.random.choice(df['title']).lower()
        max_len = min(len(query), 10)
        if max_len <= 3:
            prefix_length = max_len
        else:
            prefix_length = np.random.randint(3, max_len)
        prefix = query[:prefix_length]

        # Sample candidate products for this query
        candidates = df.sample(min(10, len(df)))

        for _, prod in candidates.iterrows():
            title = str(prod['title']).lower()
            fuzz_score = fuzz.ratio(prefix, title) / 100
            prefix_match = int(title.startswith(prefix))

            # Calculate continuous relevance score (0-1)
            cont_label = (
                prefix_match * 0.4
                + fuzz_score * 0.3
                + prod['stars_norm'] * 0.2
                + np.log1p(prod['reviews']) / np.log1p(df['reviews'].max()) * 0.1
                - np.log1p(prod['price']+1) / np.log1p(df['price'].max()+1) * 0.1
            )
            cont_label = np.clip(cont_label + np.random.normal(scale=0.05), 0, 1)

            # Discretize continuous label into integer grades 0-4
            int_label = int(cont_label * 4)  # 0-4 ranking grades

            rows.append({
                'group': qid,
                'label': int_label,  # Must be int for LTR
                'fuzzy_score': fuzz_score,
                'prefix_match': prefix_match,
                'stars_norm': prod['stars_norm'],
                'log_reviews': np.log1p(prod['reviews']),
                'price_log': np.log1p(prod['price'] + 1),
            })

    df_train = pd.DataFrame(rows)

    feature_cols = ['fuzzy_score', 'prefix_match', 'stars_norm', 'log_reviews', 'price_log']
    X = df_train[feature_cols]
    y = df_train['label'].astype(int)
    groups = df_train.groupby('group').size().values

    ranker = lgb.LGBMRanker(
        objective='lambdarank',
        metric='ndcg',
        n_estimators=100,
        learning_rate=0.05,
        verbose=-1,
    )
    ranker.fit(X, y, group=groups)
    ranker.booster_.save_model('src/ensemble_ranker/ranker_model.txt')
    print("Learning-to-Rank model trained and saved with integer labels for ranking.")
