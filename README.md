# Prediksi Keselamatan Penumpang Titanic (Streamlit)

Aplikasi multi-halaman: EDA, preprocessing, PCA, perbandingan model, prediksi satu penumpang, dan prediksi massal lewat CSV.

## Jalankan di komputer

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Sebelum deploy
Buka `utils.py` dan ganti daftar `MEMBERS` dengan nama dan NIM kelompok Anda.

## Deploy ke Streamlit Community Cloud
1. Push folder ini ke repository GitHub **publik**.
2. Buka https://share.streamlit.io, login dengan GitHub, klik **New app**.
3. Pilih repository, branch `main`, dan Main file path `app.py`. Klik **Deploy**.

## Struktur
```
app.py            navigasi sidebar
utils.py          data, model, gaya tampilan
views/            satu file per halaman
data/titanic.csv  dataset
.streamlit/       tema gelap
```
