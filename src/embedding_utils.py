# import numpy as np
# from gensim.utils import simple_preprocess
# import gensim.downloader as api
# from sentence_transformers import SentenceTransformer

# print("Loading GloVe embeddings...")
# glove_vectors = api.load("glove-wiki-gigaword-100")

# def glove_sentence_embedding(sentence):
#     words = simple_preprocess(sentence)
#     valid_words = [w for w in words if w in glove_vectors]
#     if not valid_words:
#         return np.zeros(glove_vectors.vector_size)
#     return np.mean([glove_vectors[w] for w in valid_words], axis=0)

# # Load SBERT model once
# model = SentenceTransformer('all-MiniLM-L6-v2')

# def sbert_sentence_embedding(text):
#     # Returns a numpy array embedding for the input text
#     return model.encode(text)

# from src.embedding_utils import sbert_sentence_embedding
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')

def sbert_sentence_embedding(text):
    return model.encode(text)
