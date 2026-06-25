import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
movies = pd.read_csv("data/movies.csv")

# Replace NaN values using .loc to avoid chained assignment warnings
movies.loc[:, 'genres'] = movies['genres'].fillna('')

# Convert genres into TF-IDF vectors
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(movies['genres'])

# Calculate similarity matrix
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# Recommendation function
def recommend(movie_name):
    try:
        idx = movies[movies['title'] == movie_name].index[0]

        similarity_scores = list(enumerate(cosine_sim[idx]))

        similarity_scores = sorted(
            similarity_scores,
            key=lambda x: x[1],
            reverse=True
        )

        similarity_scores = similarity_scores[1:6]

        movie_indices = [i[0] for i in similarity_scores]

        similarity_percentages = [round(i[1]*100, 2) for i in similarity_scores]

        return list(zip(movies['title'].iloc[movie_indices], similarity_percentages))

    except:
        return "Movie not found"


# Test
