import os
import sys
import numpy as np
import pandas as pd

def setup_dirs():
    folders = ['data', 'src/model_dl', 'src/fuzzy_search', 'src/ensemble_ranker', 'api']
    for f in folders:
        os.makedirs(f, exist_ok=True)
    print("Directories configured.")

def load_and_process():
    fp = 'data/kaggle_ecommerce_data.csv'
    if not os.path.exists(fp):
        print(f"ERROR: Dataset not found at '{fp}'")
        sys.exit(1)
    df = pd.read_csv(fp)
    df = df.dropna(subset=['title'])

    # Normalize / feature engineering
    df['stars'] = pd.to_numeric(df['stars'], errors='coerce').fillna(0)
    df['stars_norm'] = df['stars'] / 5.0
    df['reviews'] = pd.to_numeric(df['reviews'], errors='coerce').fillna(0).astype(int)
    df['log_reviews'] = np.log1p(df['reviews'])
    df['isBestSeller'] = df['isBestSeller'].astype(bool).astype(int)
    df['boughtInLastMonth'] = pd.to_numeric(df['boughtInLastMonth'], errors='coerce').fillna(0).astype(int)
    df['log_bought'] = np.log1p(df['boughtInLastMonth'])
    df['price'] = pd.to_numeric(df['price'], errors='coerce').fillna(0)
    df['log_price'] = np.log1p(df['price'] + 1)

    df.to_csv('data/processed_products.csv', index=False)
    print(f"{len(df)} products processed and saved.")
    return df
