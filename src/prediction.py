import joblib

from pathlib import Path

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.preprocessing import clean_text


# 1. MODEL FOLDER PATH
project_path = Path(__file__).resolve().parent.parent

models_path = project_path / "models"


# 2. LOAD ALL MODELS
def load_models():

    category_tfidf = joblib.load(
        models_path / "tfidf_vectorizer.pkl"
    )

    category_model = joblib.load(
        models_path / "category_model.pkl"
    )

    priority_tfidf = joblib.load(
        models_path / "priority_tfidf_stopwords.pkl"
    )

    priority_model = joblib.load(
        models_path / "priority_model_stopwords.pkl"
    )

    return (
        category_tfidf,
        category_model,
        priority_tfidf,
        priority_model
    )


# 3. REMOVE STOPWORDS
def remove_stopwords(text):

    words = text.split()

    words = [
        word for word in words
        if word not in ENGLISH_STOP_WORDS
    ]

    return " ".join(words)


# 4. PREDICT TICKET
def predict_ticket(subject, description):

    # Load models
    (
        category_tfidf,
        category_model,
        priority_tfidf,
        priority_model
    ) = load_models()


    # Combine subject and description
    ticket = subject + " " + description


    # Clean text
    cleaned_ticket = clean_text(ticket)


    # CATEGORY PREDICTION
    category_vector = category_tfidf.transform(
        [cleaned_ticket]
    )

    category = category_model.predict(
        category_vector
    )[0]


    # PRIORITY PREPROCESSING
    priority_text = remove_stopwords(
        cleaned_ticket
    )

    priority_vector = priority_tfidf.transform(
        [priority_text]
    )

    priority = priority_model.predict(
        priority_vector
    )[0]


    return category, priority