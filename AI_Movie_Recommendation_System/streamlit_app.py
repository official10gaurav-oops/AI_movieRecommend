from recommendation import recommend
from collaborative import collaborative_recommend, predict_movie_rating
from hybrid import hybrid_recommend
import streamlit as st
import pandas as pd
from recommendation import recommend
import streamlit as st

st.set_page_config(
    page_title="AI Movie Recommendation System",
    page_icon="🎬",
    layout="wide"
)
st.markdown("""
<style>

.stApp{
    background-color: #141414;
}

/* Title */
h1{
    color:#E50914;
    text-align:center;
    font-size:50px;
}

/* Subheaders */
h2,h3{
    color:white;
}

/* Buttons */
div.stButton > button{
    background-color:#E50914;
    color:white;
    border-radius:10px;
    border:none;
    padding:10px 20px;
    font-size:16px;
}

div.stButton > button:hover{
    background-color:#B20710;
    color:white;
}

/* Selectbox */
div[data-baseweb="select"]{
    background-color:#262730;
    border-radius:10px;
}

/* Success box */
div.stAlert{
    border-radius:10px;
}

/* Recommended movie cards */
.css-1r6slb0{
    background-color:#1F1F1F;
    padding:20px;
    border-radius:15px;
}

</style>
""", unsafe_allow_html=True)


# Load movies dataset
movies = pd.read_csv("data/movies.csv")

# Page settings
st.set_page_config(
    page_title="AI Movie Recommendation System",
    layout="wide"
)

st.markdown(
    "<h1>🎬 AI MOVIE RECOMMENDATION SYSTEM</h1>",
    unsafe_allow_html=True
)
# Dropdown
selected_movie = st.selectbox(
    "Select a Movie",
    movies["title"].values
)
recommendation_type = st.selectbox(
    "Recommendation Type",
    [
        "Content Based",
        "Collaborative Filtering",
        "Hybrid"
    ]
)

# Button
if st.button("Recommend"):

    if recommendation_type == "Content Based":
        recommendations = list(recommend(selected_movie))

    elif recommendation_type == "Collaborative Filtering":
        recommendations = collaborative_recommend(1)

    elif recommendation_type == "Hybrid":
        recommendations = hybrid_recommend(selected_movie, 1)
    predicted_rating = predict_movie_rating(selected_movie)

    st.success(
    f"⭐ Predicted Rating for {selected_movie}: {predicted_rating}/5")

    st.subheader("Recommended Movies")

    cols = st.columns(5)

    for i in range(min(5, len(recommendations))):
        with cols[i]:

          if recommendation_type == "Content Based":
             movie_name = recommendations[i][0]
             score = recommendations[i][1]

             st.write(movie_name)

             genre = movies[movies['title'] == movie_name]['genres'].values[0]
             st.caption("Genre: " + genre)

             st.caption(f"Similarity: {score}%")

          else:
             if isinstance(recommendations[i], tuple):
                movie_name = recommendations[i][0]
             else:
                movie_name = recommendations[i]

             st.write(movie_name)
             st.markdown(
             f"""
             <div style="
             background-color:#1F1F1F;
             padding:15px;
             border-radius:15px;
             text-align:center;
             ">
             <h4 style="color:white;">{movie_name}</h4>
             </div>
             """,
             unsafe_allow_html=True
             )
             print(movie_name)
             genre = movies[movies['title'] == movie_name]['genres'].values[0]
             st.caption("Genre: " + genre)
    