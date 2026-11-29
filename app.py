import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Book-Crossing Recommendation System", page_icon="📚", layout="wide")

@st.cache_resource
def load_assets():
    artifacts = joblib.load('recsys_artifacts.pkl')
    books_df = pd.read_parquet('books_catalog.parquet')
    users_df = pd.read_parquet('users_sample.parquet')
    ratings_df = pd.read_parquet('ratings_sample.parquet')
    return artifacts, books_df, users_df, ratings_df

artifacts, books_df, users_df, ratings_df = load_assets()

def recommend_top_n_books(user_id, top_n=10):
    read_isbns = set(ratings_df[ratings_df['User-ID'] == user_id]['ISBN'])
    candidate_books = books_df[~books_df['ISBN'].isin(read_isbns)].copy()

    if candidate_books.empty:
        return pd.DataFrame()

    user_info = users_df[users_df['User-ID'] == user_id]
    if user_info.empty:
        user_feat_dict = artifacts['user_median'].copy()
    else:
        user_feat_dict = user_info.iloc[0].to_dict()

    for col in ['user_age', 'user_rating_count', 'user_mean_rating', 'user_std_rating', 'user_implicit_ratio', 'user_high_rating_ratio']:
        candidate_books[col] = user_feat_dict.get(col, 0)

    X_candidate = candidate_books[artifacts['feature_cols']].fillna(0)
    X_candidate_scaled = pd.DataFrame(
        artifacts['scaler'].transform(X_candidate),
        columns=artifacts['feature_cols']
    )
    X_candidate_final = X_candidate_scaled[artifacts['selected_features']]

    p_unsatisfied = artifacts['model'].predict_proba(X_candidate_final)[:, 1]
    candidate_books['Satisfaction Score'] = 1.0 - p_unsatisfied

    top_rec = candidate_books.sort_values(by='Satisfaction Score', ascending=False).head(top_n)
    output_cols = ['ISBN', 'Book-Title', 'Book-Author', 'Year-Of-Publication', 'book_mean_rating', 'Satisfaction Score']
    return top_rec[output_cols].reset_index(drop=True)

# --- ANTARMUKA STREAMLIT ---
st.title("📚 Top-N Book Recommendation System")
st.markdown("**Nama:** Prasasti Ratu Kinasih | **NRP:** 5003241041 | **Mata Kuliah:** Data Mining and Visualization")
st.divider()

tab1, tab2 = st.tabs(["🔍 Simulasi Rekomendasi Buku", "📊 Evaluasi Model & Feature Selection"])

with tab1:
    st.subheader("Rekomendasi Buku Berdasarkan Prediksi Kepuasan Pembaca")
    col1, col2, col3 = st.columns([2, 2, 1])

    with col1:
        mode = st.radio("Pilih Mode Pengguna:", ["Pilih dari Sampel User-ID", "Input User-ID Manual (Cold-Start)"], horizontal=True)
    with col2:
        if mode == "Pilih dari Sampel User-ID":
            selected_user = st.selectbox("Pilih User-ID:", users_df['User-ID'].tolist())
        else:
            selected_user = st.number_input("Masukkan User-ID:", min_value=1, value=999999, step=1)
    with col3:
        top_n = st.slider("Jumlah Rekomendasi (Top-N):", min_value=5, max_value=20, value=10)

    if st.button("Tampilkan Rekomendasi", type="primary"):
        with st.spinner("Menghitung probabilitas kepuasan..."):
            hasil = recommend_top_n_books(selected_user, top_n=top_n)
            if hasil.empty:
                st.warning("Tidak ada kandidat buku tersedia untuk pengguna ini.")
            else:
                st.success(f"Menampilkan **Top-{top_n}** rekomendasi buku terbaik untuk **User-ID: {selected_user}**")
                st.dataframe(
                    hasil.style.format({
                        'book_mean_rating': '{:.2f}',
                        'Satisfaction Score': '{:.4f}'
                    }),
                    use_container_width=True
                )

with tab2:
    st.subheader("Perbandingan Performa Model Klasifikasi")
    st.dataframe(artifacts['df_results'], use_container_width=True, hide_index=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Feature Importance (Random Forest)")
        st.bar_chart(artifacts['df_importance'].set_index('Feature')['Importance'])
    with col_b:
        st.subheader("A/B Benchmark Feature Selection (LASSO)")
        st.dataframe(artifacts['df_benchmark'], use_container_width=True, hide_index=True)
