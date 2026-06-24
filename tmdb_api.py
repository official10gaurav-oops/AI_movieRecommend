import requests
import os

# TMDB API Key
API_KEY = os.getenv("TMDB_API_KEY", "6dd677afb1568d9357451cbe7f400d63")

def fetch_poster(movie_name):
    movie_name = movie_name.split("(")[0].strip()
    try:
        # Search movie
        url = f"https://api.themoviedb.org/3/search/movie?api_key={API_KEY}&query={movie_name}"

        response = requests.get(url, timeout=10)

        data = response.json()

        # If no movie found
        if len(data["results"]) == 0:
            return None

        # Get poster path
        poster_path = data["results"][0]["poster_path"]

        # If poster not available
        if poster_path is None:
            return None

        # Full poster URL
        full_path = "https://image.tmdb.org/t/p/w500" + poster_path

        return full_path

    except Exception as e:
        print("Error:", e)
        return None