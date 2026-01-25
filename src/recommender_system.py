import pandas as pd
import numpy as np
import scipy.sparse
import pickle
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st

# Load data hanya sekali dan disimpan di cache
@st.cache_resource
def load_data():
    # Load dataframe game
    df = pd.read_pickle('model/game_data.pkl')
    # Load dataset utama untuk rating/popularity
    steam_df = pd.read_csv('dataset/steam.csv', usecols=['appid', 'positive_ratings', 'negative_ratings'])
    
    # Merge rating info ke df utama secara left join
    df = df.merge(steam_df, on='appid', how='left')
    
    # -- PRE-COMPUTE POPULARITY SCORE --
    # Global Wisdom: Rating Bagus (Quality) + Banyak Pemain (Popularity)
    # Rumus simple: (Pos / Total) * Log(Total + 1)
    
    # Isi NaN dengan 0 (jika ada game yang tidak ketemu di steam.csv)
    df['positive_ratings'] = df['positive_ratings'].fillna(0)
    df['negative_ratings'] = df['negative_ratings'].fillna(0)
    
    df['total_ratings'] = df['positive_ratings'] + df['negative_ratings']
    
    # Hindari division by zero
    df['rating_ratio'] = df['positive_ratings'] / (df['total_ratings'] + 1)
    
    # Popularity Score mentah
    df['popularity_raw'] = df['rating_ratio'] * np.log1p(df['total_ratings'])
    
    # Normalize ke 0-1
    min_pop = df['popularity_raw'].min()
    max_pop = df['popularity_raw'].max()
    df['popularity_score'] = (df['popularity_raw'] - min_pop) / (max_pop - min_pop)
    
    # Load matriks sparse TF-IDF
    tfidf_matrix = scipy.sparse.load_npz('model/tfidf_matrix.npz')
    # Load vectorizer
    with open('model/tfidf_vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    return df, tfidf_matrix, vectorizer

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
def get_recommendations_from_library(library_names, df, tfidf_matrix):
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

    # -- HYBRID CALCULATION --
    # Content-Based (70%) + Global Wisdom (30%)
    # Kita ambil Top-N kandidat dari Content-Based dulu agar relevan
    # baru di-rerank pakai popularity.
    
    # 1. Ambil Top-100 kandidat berdasarkan Content-Based dulu
    # (Supaya tidak merekomendasikan game populer tapi genre-nya jauh beda)
    candidate_indices = sim_scores.argsort()[-100:][::-1]
    
    # 2. Hitung Hybrid Score untuk kandidat
    # Score = 0.7 * Sim + 0.3 * Pop
    recommendations = []
    
    for i in candidate_indices:
        game_row = df.iloc[i]
        
        # Skip jika sudah ada di library
        if game_row['name'] in library_names:
            continue
            
        # Ambil score
        sim_score = sim_scores[i]
        pop_score = game_row['popularity_score'] if 'popularity_score' in df.columns else 0
        
        hybrid_score = (sim_score * 0.7) + (pop_score * 0.3)
        
        recommendations.append({
            'name': game_row['name'],
            'appid': game_row['appid'], # Dibutuhkan untuk gambar
            'header_image': game_row['header_image'],
            'original_index': i,         # Dibutuhkan untuk XAI
            'score': hybrid_score,     # Final Hybrid Score
            'sim_score': sim_score,    # Untuk info debug/tooltip
            'pop_score': pop_score,    # Untuk info debug/tooltip
            'genres': game_row['genres']
        })
        
    # 3. Sort ulang berdasarkan Hybrid Score
    recommendations = sorted(recommendations, key=lambda x: x['score'], reverse=True)
    
    # 4. Ambil Top-9 Final
    return recommendations[:9]
