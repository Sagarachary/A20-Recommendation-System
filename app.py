# Assignment 20: Content-Based Recommendation App

import streamlit as st
from recommender import load_recommender, recommend

st.set_page_config(page_title="Movie Recommendations", page_icon="🎬")
st.title("Movie Recommendation System")
st.write("Choose a movie to find similar titles using movie genres and descriptions.")

movies, tfidf_matrix, similarity_matrix = load_recommender()
st.caption("Dataset: " + str(movies.shape) + " | TF-IDF matrix: " + str(tfidf_matrix.shape))
st.caption("Recommendations use cosine similarity between TF-IDF text vectors.")

selected_title = st.selectbox("Select a movie", movies["title"].tolist())
top_n = st.slider("Number of recommendations", min_value=1, max_value=10, value=5)
if st.button("Recommend similar movies"):
    results = recommend(selected_title, movies, similarity_matrix, top_n=top_n)
    st.subheader("Recommended movies")
    if results.empty:
        st.info("No matching movie was found.")
    else:
        for _, row in results.iterrows():
            st.markdown("### " + row["title"])
            st.write("**Genre:** " + row["genre"])
            st.write(row["overview"])
            st.caption("Cosine similarity: " + str(round(row["similarity"], 3)))
