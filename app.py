import streamlit as st
from recommender import Recommender, load_data

@st.cache_resource(show_spinner="Building the model...")
def build():
    return Recommender(*load_data())

model = build()
st.title("🎬 Movie Recommender")
picks = st.multiselect("Pick a few films you like", model.movies.title)
n = st.slider("Number of suggestions", 5, 20, 10)
if picks:
    st.dataframe(model.recommend(picks, n), hide_index=True)
else:
    st.info("Choose at least one film to get suggestions.")
