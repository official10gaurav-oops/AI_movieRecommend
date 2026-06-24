import pandas as pd
from surprise import Dataset, Reader, KNNBasic

# Load datasets
ratings = pd.read_csv("data/ratings.csv")
movies = pd.read_csv("data/movies.csv")

# Surprise format
reader = Reader(rating_scale=(0.5, 5))

data = Dataset.load_from_df(
    ratings[['userId', 'movieId', 'rating']],
    reader
)

trainset = data.build_full_trainset()

model = KNNBasic()

model.fit(trainset)

print("Collaborative Filtering Model Trained Successfully!")


def collaborative_recommend(user_id, n=5):

    movie_ids = movies['movieId'].unique()

    predictions = []

    for movie_id in movie_ids:

        pred = model.predict(user_id, movie_id)

        predictions.append((movie_id, pred.est))

    predictions = sorted(
        predictions,
        key=lambda x: x[1],
        reverse=True
    )

    top_movies = predictions[:n]

    movie_names = []

    for movie_id, score in top_movies:

        title = movies[movies['movieId'] == movie_id]['title'].values[0]

        movie_names.append(title)

    return movie_names


def predict_movie_rating(movie_name):

    # Get movie ID
    movie_id = movies[movies['title'] == movie_name]['movieId'].values[0]

    ratings_list = []

    # Use first 50 users
    for user_id in range(1, 51):

        prediction = model.predict(user_id, movie_id)

        ratings_list.append(prediction.est)

    avg_rating = sum(ratings_list) / len(ratings_list)

    return round(avg_rating, 2)


print(collaborative_recommend(1))