import pandas as pd

# Load datasets
movies = pd.read_csv("data/movies.csv")
ratings = pd.read_csv("data/ratings.csv")

print("Movies Dataset:")
print(movies.head())

print("\nRatings Dataset:")
print(ratings.head())
from tmdb_api import fetch_poster