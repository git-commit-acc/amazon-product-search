from src.data_prep import setup_dirs, load_and_process
from src.fuzzy_search.fuzzy_index import build_fuzzy_index
from src.ensemble_ranker.train_ltr import train_ranker
from src.model_dl.train_deep_relevance import train_and_save_model  # Implement your data prep here to train model
from src.evaluate import evaluate_and_compare

def main():
    setup_dirs()
    load_and_process()
    build_fuzzy_index()
    train_ranker()
    # Ideally prepare embedding features and labels, then call train_and_save_model(...)
    evaluate_and_compare()
    print("Pipeline complete. Start API: uvicorn api.app:app --reload --host 0.0.0.0 --port 8000")

if __name__ == "__main__":
    main()
