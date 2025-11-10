import pandas as pd
import pickle

def build_fuzzy_index():
    df = pd.read_csv('data/processed_products.csv')
    titles = df['title'].astype(str).tolist()
    titles_lower = [x.lower() for x in titles]
    index = {'titles': titles, 'titles_lower': titles_lower, 'asin': df['asin'].tolist()}
    with open('src/fuzzy_search/fuzzy_index.pkl', 'wb') as f:
        pickle.dump(index, f)
    print(f"Fuzzy index built for {len(titles)} products.")
