from sklearn.feature_extraction.text import TfidfVectorizer


def create_tfidf():

    """
    Create a TF-IDF vectorizer for support tickets.
    """

    tfidf = TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        min_df=2
    )

    return tfidf