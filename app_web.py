import streamlit as st
import pickle
import pandas as pd

# Load the data
movies = pickle.load(open('movie_list.pkl', 'rb'))
similarity = pickle.load(open('similarity.pkl', 'rb'))

# Recommend function
def recommend(movie):
    movie = movie.lower()
    movie_index = movies[movies['title'].str.lower() == movie].index
    if len(movie_index) == 0:
        return ["Movie not found"]
    
    movie_index = movie_index[0]
    distances = similarity[movie_index]
    movies_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    recommendations = []
    for i in movies_list:
        recommendations.append(movies.iloc[i[0]].title)
    return recommendations


# Streamlit UI
st.title("🎬 Movie Recommendation System")
st.write("Get recommendations based on your favorite movie!")

# Dropdown list
movie_names = movies['title'].values
selected_movie = st.selectbox("Choose a movie:", movie_names)

if st.button("Recommend"):
    recs = recommend(selected_movie)
    st.write("### Recommended Movies:")
    for r in recs:
        st.write("- ", r)