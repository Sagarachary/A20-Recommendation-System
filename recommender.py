# Content-based recommendation engine for Assignment 20.

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def load_recommender(csv_path="movies.csv"):
    movies = pd.read_csv(csv_path)
    movies["overview"] = movies["overview"].fillna("")
    movies["genre"] = movies["genre"].fillna("")
    movies["clean_text"] = (movies["genre"] + " " + movies["overview"]).str.lower()
    movies["clean_text"] = (movies["clean_text"]
                            .str.replace(r"[^a-z\s]", " ", regex=True)
                            .str.replace(r"\s+", " ", regex=True).str.strip())
    stop_words = set(ENGLISH_STOP_WORDS)
    movies["clean_text"] = movies["clean_text"].apply(
        lambda text: " ".join(word for word in text.split() if word not in stop_words)
    )

    vectorizer = TfidfVectorizer(max_features=500, ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform(movies["clean_text"])
    similarity_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)
    return movies, tfidf_matrix, similarity_matrix


def recommend(item_name, movies, similarity_matrix, top_n=5):
    matches = movies.index[movies["title"].str.casefold() == item_name.casefold()].tolist()
    if not matches:
        return pd.DataFrame(columns=["title", "genre", "overview", "similarity"])

    item_index = matches[0]
    scores = list(enumerate(similarity_matrix[item_index]))
    scores = [(index, score) for index, score in scores if index != item_index]
    scores.sort(key=lambda item: item[1], reverse=True)
    top_indexes = [index for index, score in scores[:top_n]]
    top_scores = [score for index, score in scores[:top_n]]
    results = movies.loc[top_indexes, ["title", "genre", "overview"]].copy()
    results["similarity"] = top_scores
    return results.reset_index(drop=True)


if __name__ == "__main__":
    movie_data, movie_vectors, movie_similarity = load_recommender()
    print("Dataset shape:", movie_data.shape)
    print("Columns:", movie_data.columns.tolist())
    print("First five rows:\n", movie_data.head())
    print("TF-IDF shape:", movie_vectors.shape)
    print("Cosine similarity shape:", movie_similarity.shape)
    for example_title in movie_data["title"].head(3):
        print("\nRecommendations for", example_title)
        print(recommend(example_title, movie_data, movie_similarity, top_n=5).to_string(index=False))
