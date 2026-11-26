import streamlit as st

from utils import load_data, train_all

df = load_data()
b = train_all()
best = b["results"].loc[0]

fem = df.loc[df.Sex == "female", "Survived"].mean() * 100
mal = df.loc[df.Sex == "male", "Survived"].mean() * 100
c1 = df.loc[df.Pclass == 1, "Survived"].mean() * 100
c3 = df.loc[df.Pclass == 3, "Survived"].mean() * 100

st.title("Kesimpulan & Saran")

st.subheader("Kesimpulan")
st.markdown(f"""
- Dari {len(df)} penumpang, **{df.Survived.mean() * 100:.0f}%** selamat.
- **Jenis kelamin** adalah pembeda terkuat: {fem:.0f}% perempuan selamat, sedangkan laki-laki {mal:.0f}%.
- **Kelas tiket** berpengaruh besar: {c1:.0f}% penumpang kelas 1 selamat, kelas 3 hanya {c3:.0f}%.
- Anak-anak lebih besar peluang selamatnya dibanding kelompok usia lain.
- Model terbaik adalah **{best['Model']}** dengan akurasi data uji **{best['Accuracy'] * 100:.1f}%**,
  F1 **{best['F1']:.2f}**, dan ROC AUC **{best['ROC AUC']:.2f}**.
""")

st.subheader("Saran")
st.markdown("""
- Tambahkan fitur dari kolom `Name` (misalnya gelar Mr, Mrs, Miss, Master) dan `Cabin` (dek) untuk meningkatkan akurasi.
- Lakukan *hyperparameter tuning* (GridSearchCV atau RandomizedSearchCV) pada model terbaik.
- Data hanya 891 baris dan 177 usia kosong, jadi hasil sebaiknya dibaca sebagai pola umum, bukan kepastian individu.
- Coba teknik imputasi usia yang lebih cermat, misalnya berdasarkan gelar dan kelas tiket.
""")
