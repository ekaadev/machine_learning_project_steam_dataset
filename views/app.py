import sys
import os

# Add root directory to sys.path to allow imports from src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import streamlit as st
import pandas as pd
from src.recommender_system import load_data, get_keywords_explanation, get_recommendations_from_library

# Config page streamlit
st.set_page_config(
    page_title="Steam Library Recommender",
    layout="centered"
)

# Load data (cached inside the function in src)
df, tfidf_matrix, tfidf_vectorizer = load_data()

# Session state untuk menyimpan library user
if 'library' not in st.session_state:
    st.session_state.library = []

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
        recs = get_recommendations_from_library(st.session_state.library, df, tfidf_matrix)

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
                                st.markdown(f"**Score: {game['score']:.2f}**")
                                st.caption(f"*Sim: {game['sim_score']:.2f} | Pop: {game['pop_score']:.2f}*")
else:
    st.info("Belum ada game yang ditamnbahkan. Tambahkan beberapa game ke library-mu untuk mendapatkan rekomendasi!")