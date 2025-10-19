import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import requests
from fuzzywuzzy import process

# ----------------------------
# TMDB API
# ----------------------------
TMDB_API_KEY = "eb6777bc2b8576adfaf075c2eeef6532"  # <-- Replace with your TMDB API Key

def fetch_movie_details(title):
    """Fetch poster, overview, and rating from TMDB"""
    base_url = "https://api.themoviedb.org/3/search/movie"
    params = {"api_key": TMDB_API_KEY, "query": title}
    response = requests.get(base_url, params=params)
    data = response.json()
    if data['results']:
        movie = data['results'][0]
        poster_path = movie.get('poster_path')
        full_poster_url = f"https://image.tmdb.org/t/p/w500{poster_path}" if poster_path else None
        overview = movie.get('overview', 'No description available.')
        rating = movie.get('vote_average', 'N/A')
        return {
            "title": movie['title'],
            "poster": full_poster_url,
            "overview": overview,
            "rating": rating
        }
    return None

# ----------------------------
# Load Netflix Data
# ----------------------------
@st.cache_data
def load_data():
    df = pd.read_csv(r"C:\Users\anvay\OneDrive\Documents\netflix_dashboard\netflix_titles.csv")
    df['director'] = df['director'].fillna('')
    df['cast'] = df['cast'].fillna('')
    df['country'] = df['country'].fillna('')
    df['listed_in'] = df['listed_in'].fillna('')
    df['description'] = df['description'].fillna('')
    df['combined'] = df['director'] + " " + df['cast'] + " " + df['country'] + " " + df['listed_in'] + " " + df['description']
    return df

df = load_data()

# ----------------------------
# TF-IDF + Cosine Similarity
# ----------------------------
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['combined'])
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
indices = pd.Series(df.index, index=df['title'].str.lower()).drop_duplicates()  # lowercase titles

# ----------------------------
# Recommendation Functions
# ----------------------------
def recommend(title, n=10):
    """Return top-n similar movies from dataset"""
    title_lower = title.lower().strip()
    if title_lower not in indices:
        # Suggest closest matches using fuzzy matching
        closest = process.extract(title, df['title'], limit=3)
        return f"❌ Movie '{title}' not found. Did you mean: {[c[0] for c in closest]}?"
    
    idx = indices[title_lower]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:n+1]
    movie_indices = [i[0] for i in sim_scores]
    return df['title'].iloc[movie_indices]

# ----------------------------
# Streamlit App
# ----------------------------
st.set_page_config(page_title="🎬 Movie Recommender", layout="wide")
st.title("🎬 Movie Recommendation System")

movie_name = st.text_input("Enter a movie title:")

if st.button("Get Recommendations"):
    recommendations = recommend(movie_name, n=6)
    
    if isinstance(recommendations, str):
        st.warning(recommendations)
    else:
        cols = st.columns(3)
        for i, rec_title in enumerate(recommendations):
            details = fetch_movie_details(rec_title)
            col = cols[i % 3]
            if details:
                if details["poster"]:
                    col.image(details["poster"], use_container_width=True)
                col.subheader(details["title"])
                col.caption(f"⭐ {details['rating']}")
                col.write(details["overview"][:150] + "...")
            else:
                col.write(rec_title)

st.caption("Data source: Netflix Titles Dataset | Posters from TMDB | Made with ❤️ by Anvay Sharma")
