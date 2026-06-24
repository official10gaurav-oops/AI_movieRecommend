from recommendation import recommend
from collaborative import collaborative_recommend

def hybrid_recommend(movie_name, user_id):

    # Content Based Recommendations
    content_movies = []

    for movie, score in recommend(movie_name):
        content_movies.append(movie)

    # Collaborative Recommendations
    collab_movies = collaborative_recommend(user_id)

    # Combine both
    final_movies = []

    for movie in content_movies:
        if movie not in final_movies:
            final_movies.append(movie)

    for movie in collab_movies:
        if movie not in final_movies:
            final_movies.append(movie)

    return final_movies[:10]


# Test
print(hybrid_recommend("Toy Story (1995)", 1))