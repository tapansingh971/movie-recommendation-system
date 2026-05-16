import streamlit as st
import pandas as pd
import pickle
import requests

from sklearn.metrics.pairwise import cosine_similarity


# =====================================
# PAGE CONFIG
# =====================================

st.set_page_config(
    page_title="Movie Recommendation System",
    layout="wide"
)


# =====================================
# LOAD DATA
# =====================================

movies = pickle.load(open('movies.pkl', 'rb'))
vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))
matrix = pickle.load(open('matrix.pkl', 'rb'))


# =====================================
# FETCH MOVIE POSTER
# =====================================

def fetch_poster(movie_name):

    api_key = 'a28d947a'

    url = f'http://www.omdbapi.com/?t={movie_name}&apikey={api_key}'

    response = requests.get(url)

    data = response.json()

    poster = data.get('Poster')

    return poster


# =====================================
# RECOMMEND FUNCTION
# =====================================

def recommend(user_input):

    user_input = user_input.lower().strip()

    # convert input into vector
    query_vector = vectorizer.transform([user_input])

    # cosine similarity
    sim_scores = cosine_similarity(query_vector, matrix)

    # sort similarity scores
    scores = list(enumerate(sim_scores[0]))

    scores = sorted(
        scores,
        key=lambda x: x[1],
        reverse=True
    )[:20]

    recommended_movies = []
    recommended_posters = []

    for i in scores:

        movie_index = i[0]

        title = movies.iloc[movie_index]['Title']

        recommended_movies.append(title)

        poster = fetch_poster(title)

        recommended_posters.append(poster)

    return recommended_movies, recommended_posters


# =====================================
# STREAMLIT UI
# =====================================

st.title("🎬 Movie Recommendation System")

st.write(
    "Search movies and get movie recommendations using NLP and cosine similarity."
)


# =====================================
# SEARCH INPUT
# =====================================

selected_movie = st.text_input(
    "Search Movie / Genre / Actor / Director"
)


# =====================================
# RECOMMEND BUTTON
# =====================================

if st.button("Recommend"):

    if selected_movie == "":

        st.warning("Please enter something")

    else:

        names, posters = recommend(selected_movie)

        st.subheader("Recommended Movies")

        # Display 20 movies in rows of 5
        for i in range(0, len(names), 5):

            cols = st.columns(5)

            for idx, col in enumerate(cols):

                if i + idx < len(names):

                    with col:

                        st.text(names[i + idx])

                        if posters[i + idx] is not None:

                            st.image(posters[i + idx])

                        else:

                            st.write("Poster not available")