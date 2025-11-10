import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from src.embedding_utils import sbert_sentence_embedding

embeddings = sbert_sentence_embedding(["hello world"])
print(embeddings.shape)

# def create_dnn_model(embed_dim=100, num_features=6):
#     query_input = layers.Input(shape=(embed_dim,), name='query_embed')
#     title_input = layers.Input(shape=(embed_dim,), name='title_embed')
#     features_input = layers.Input(shape=(num_features,), name='features')

#     x = layers.Concatenate()([query_input, title_input, features_input])
#     x = layers.Dense(256, activation='relu')(x)
#     x = layers.Dropout(0.2)(x)
#     x = layers.Dense(128, activation='relu')(x)
#     output = layers.Dense(1, activation='sigmoid')(x)

#     model = models.Model(inputs=[query_input, title_input, features_input], outputs=output)
#     model.compile(optimizer=optimizers.Adam(0.001), loss='binary_crossentropy', metrics=['AUC'])
#     return model

def create_dnn_model(embed_dim=384, num_features=7):
    query_input = layers.Input(shape=(embed_dim,), name='query_embed')
    title_input = layers.Input(shape=(embed_dim,), name='title_embed')
    features_input = layers.Input(shape=(num_features,), name='features')

    x = layers.Concatenate()([query_input, title_input, features_input])
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(128, activation='relu')(x)
    output = layers.Dense(1, activation='sigmoid')(x)

    model = models.Model(inputs=[query_input, title_input, features_input], outputs=output)
    model.compile(optimizer=optimizers.Adam(0.001), loss='binary_crossentropy', metrics=['AUC'])
    return model

def train_and_save_model(X_query, X_title, X_feats, y):
    model = create_dnn_model(embed_dim=X_query.shape[1], num_features=X_feats.shape[1])
    model.fit([X_query, X_title, X_feats], y, epochs=5, batch_size=512, validation_split=0.1)
    model.save('src/model_dl/dnn_model.h5')
    print("DNN relevance model trained and saved.")
