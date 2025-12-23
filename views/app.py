import pickle

import streamlit as st
import pandas as pd
import scipy.sparse
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


# Config page streamlit
st.set_page_config(
    page_title="Steam Library Recommender",
    layout="centered"
)

# Load data hanya sekali dan disimpan di cache
@st.cache_resource
def load_data():
    # Load dataframe game
    df = pd.read_pickle('model/game_data.pkl')
    # Load matriks sparse TF-IDF
    tfidf_matrix = scipy.sparse.load_npz('model/tfidf_matrix.npz')
    # Load vectorizer
    with open('model/tfidf_vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    return df, tfidf_matrix, vectorizer

df, tfidf_matrix, tfidf_vectorizer = load_data()

# Session state untuk menyimpan library user
if 'library' not in st.session_state:
    st.session_state.library = []

# Fungsi untuk mendapatkan tag teratas sebagai penjelasan (xAI)
def get_keywords_explanation(game_idx, tfidf_matrix, vectorizer):
    # Ambil fitur/kata dari vectorizer
    feature_names = vectorizer.get_feature_names_out()
    # Ambil baris vektor untuk game tersebut
    row = tfidf_matrix[game_idx].toarray().flatten()
    # Ambil 3 indeks dengan nilai tertinggi
    top_indices =  row.argsort()[-3:][::-1]
    top_tags = [feature_names[i] for i in top_indices]
    return top_tags

# Fungsi rekomendasi berdasarkan library user
def get_recommendations_from_library(library_names):
    if not library_names:
        return None

    # Ambil indeks game di library
    library_indices = df[df['name'].isin(library_names)].index.tolist()

    # Ambil vektor TF-IDF (Sparse)
    library_vectors = tfidf_matrix[library_indices]

    # Hitung profil user dengan rata-rata vektor TF-IDF
    # Kita tambahkan np.asarray() untuk mengubah np.matrix menjadi np.ndarray
    user_profile_vector = np.asarray(library_vectors.mean(axis=0))

    # Hitung cosine similarity antara profil user dan semua game
    sim_scores = cosine_similarity(user_profile_vector, tfidf_matrix).flatten()

    # Sorting dan filtering rekomendasi
    # Ambil indeks dengan skor tertinggi
    related_indices = sim_scores.argsort()[::-1]

    # Filter agar game yang sudah ada di library tidak muncul lagi
    recommendations = []
    for i in related_indices:
        game_row = df.iloc[i]
        if game_row['name'] not in library_names:
            recommendations.append({
                'name': game_row['name'],
                'appid': game_row['appid'], # Dibutuhkan untuk gambar
                'header_image': game_row['header_image'],
                'original_index': i,         # Dibutuhkan untuk XAI
                'score': sim_scores[i],
                'genres': game_row['genres']
            })
        if len(recommendations) >= 9: # Tampilkan 9 game (3 baris x 3 kolom)
            break
    return recommendations


# User Interface
st.title("Steam Recommender Demo")
st.markdown("Tambahkan game ke library-mu, dan biarkan AI menganalisis seleramu secara keseluruhan.")

# Sidebar
st.sidebar.header("Steam Recommender Demo")
st.sidebar.divider()

st.sidebar.subheader("Library")

# Tampilkan library game user
if st.session_state.library:
    for idx, game in enumerate(st.session_state.library):
        st.sidebar.write(f"{idx + 1}. {game}")

# Kosongkan game di library
if st.sidebar.button("Kosongkan library", type="secondary"):
    st.session_state.library = []
    st.rerun()

# Input game section
st.subheader("Tambah Game ke Library-mu")

# List game
search_col, add_col = st.columns([3, 1])

message_box_game_listed = st.empty()

with search_col:
    selected_game = st.selectbox("Cari game:", df['name'].values)

with add_col:
    st.space("small")
    if st.button("Tambah ke Library", type="primary", width="stretch"):
        if selected_game not in st.session_state.library:
            st.session_state.library.append(selected_game)
            st.rerun()
        else:
            message_box_game_listed.warning("Game sudah ada di library-mu.")

st.divider()

# Rekomendasi game section
st.header("Rekomendasi game untukmu")
st.write("Berdasarkan game yang ada di library-mu, berikut adalah rekomendasi game yang mungkin kamu suka: ")

if st.session_state.library:
    with st.spinner("Menganalisis library-mu..."): #type: ignore
        recs = get_recommendations_from_library(st.session_state.library)

        if recs:
            for i in range(0, len(recs), 3):
                cols = st.columns(3)

                for j in range(3):
                    # Pastikan indeks tidak melebihi jumlah rekomendasi
                    if i + j < len(recs):
                        game = recs[i + j]
                        with cols[j]:
                            # Menggunakan container dengan border agar rapi
                            with st.container(border=True, height="stretch"):
                                # 1. Gambar Header
                                # Gunakan URL dinamis jika header_image tidak tersedia
                                img_url = game['header_image'] if game['header_image'] != '' else f"https://cdn.akamai.steamstatic.com/steam/apps/{game['appid']}/header.jpg"
                                st.image(img_url, width="stretch")

                                # 2. Nama Game
                                st.markdown(f"**{game['name']}**")

                                # 3. Explainable AI
                                tags = get_keywords_explanation(game['original_index'], tfidf_matrix, tfidf_vectorizer)
                                st.caption("Berdasarkan tag:")

                                # Tampilkan tag dalam bentuk badge/teks kecil
                                tag_html = " ".join([f"<small style='background:#444; padding:2px 5px; border-radius:5px; margin-right:3px;'>{t.capitalize()}</small>" for t in tags])
                                st.markdown(tag_html, unsafe_allow_html=True)

                                # 4. Tombol atau Info Tambahan
                                st.markdown(f"*Match Score: {game['score']:.2f}*")
else:
    st.info("Belum ada game yang ditamnbahkan. Tambahkan beberapa game ke library-mu untuk mendapatkan rekomendasi!")