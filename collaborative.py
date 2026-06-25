"""Lightweight collaborative filtering utilities.

Model training is deferred until first use to avoid heavy startup work
when the module is imported (e.g., by Streamlit). This reduces startup
time and prevents crashes/timeouts on deployment platforms.
"""

_model = None
_movies = None
_ratings = None

def _ensure_model():
    global _model, _movies, _ratings
    if _model is not None:
        return
    import pandas as pd
    try:
        from surprise import Dataset, Reader, KNNBasic
    except Exception as e:
        raise ImportError("surprise library is required for collaborative filtering") from e

    _ratings = pd.read_csv("data/ratings.csv")
    _movies = pd.read_csv("data/movies.csv")

    reader = Reader(rating_scale=(0.5, 5))
    data = Dataset.load_from_df(_ratings[['userId', 'movieId', 'rating']], reader)
    trainset = data.build_full_trainset()

    model = KNNBasic()
    model.fit(trainset)

    _model = model


def collaborative_recommend(user_id, n=5):
    """Return top-n movie titles recommended for a given user id."""
    _ensure_model()
    movie_ids = _movies['movieId'].unique()
    predictions = []
    for movie_id in movie_ids:
        pred = _model.predict(user_id, movie_id)
        predictions.append((movie_id, pred.est))
    predictions = sorted(predictions, key=lambda x: x[1], reverse=True)
    top_movies = predictions[:n]
    movie_names = []
    for movie_id, score in top_movies:
        title = _movies[_movies['movieId'] == movie_id]['title'].values[0]
        movie_names.append(title)
    return movie_names


def predict_movie_rating(movie_name):
    """Estimate average rating for a movie by sampling a subset of users."""
    _ensure_model()
    movie_ids = _movies['movieId'][_movies['title'] == movie_name].values
    if len(movie_ids) == 0:
        raise ValueError(f"Movie not found: {movie_name}")
    movie_id = movie_ids[0]
    ratings_list = []
    # Sample first 50 users (or fewer if dataset is smaller)
    max_user = min(50, int(_ratings['userId'].max()))
    for user_id in range(1, max_user + 1):
        prediction = _model.predict(user_id, movie_id)
        ratings_list.append(prediction.est)
    avg_rating = sum(ratings_list) / len(ratings_list) if ratings_list else 0
    return round(avg_rating, 2)