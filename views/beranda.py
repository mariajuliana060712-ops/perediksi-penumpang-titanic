import streamlit as st

from utils import FEATURES, hero, kpis, load_data, members_grid

df = load_data()
surv = df["Survived"].mean() * 100

hero(
    "TUGAS MACHINE LEARNING · KLASIFIKASI",
    "Prediksi Keselamatan Penumpang Titanic",
    "Siapa saja penumpang yang lebih besar peluang selamatnya? Proyek ini menjawabnya "
    "dengan model klasifikasi pada 891 penumpang, berdasarkan kelas tiket, jenis kelamin, "
    "usia, dan anggota keluarga.",
    ["EDA", "PCA", "Klasifikasi", "Streamlit"],
)

kpis([
    ("Jumlah penumpang", f"{len(df):,}"),
    ("Fitur model", len(FEATURES)),
    ("Data kosong", f"{int(df.isna().sum().sum()):,}"),
    ("Selamat / Tidak", f"{surv:.0f}% / {100 - surv:.0f}%"),
])

st.subheader("Anggota Kelompok")
members_grid()

st.subheader("Gambaran singkat")
st.markdown(
    """
Aplikasi ini merangkum pengerjaan prediksi keselamatan penumpang, dari mengenal data
sampai memakai model untuk menebak penumpang baru. Setiap halaman di sidebar mewakili
satu tahap:

1. **Tentang Dataset**: arti tiap kolom dan kualitas data.
2. **Eksplorasi Data (EDA)**: pola keselamatan menurut jenis kelamin, kelas, usia, dan tarif.
3. **Preprocessing**: pengisian data kosong, rekayasa fitur, dan encoding.
4. **Reduksi Dimensi (PCA)**: melihat struktur data dalam 2 dimensi.
5. **Modelling & Evaluasi**: membandingkan beberapa algoritma dan mengukur performanya.
6. **Prediksi**: coba satu penumpang lewat formulir, atau banyak penumpang lewat CSV.
7. **Kesimpulan & Saran**.
"""
)
