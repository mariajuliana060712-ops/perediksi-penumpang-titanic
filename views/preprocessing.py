import pandas as pd
import streamlit as st

from utils import (CAT_COLS, FEATURES, NUM_COLS, engineer, load_data,
                   make_preprocessor, train_all)

df = load_data()

st.title("Preprocessing")
st.caption("Menyiapkan data mentah agar bisa dipelajari model.")

st.subheader("1. Data kosong dan cara menanganinya")
penanganan = {
    "Age": "Diisi median (numerik)",
    "Embarked": "Diisi modus / nilai terbanyak (kategorik)",
    "Cabin": "Kolom dibuang, 77% kosong",
}
rows = []
for col, how in penanganan.items():
    n = int(df[col].isna().sum())
    rows.append({"Kolom": col, "Kosong": n, "Persen": f"{n / len(df) * 100:.1f}%", "Penanganan": how})
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

st.subheader("2. Seleksi dan rekayasa fitur")
c1, c2 = st.columns(2)
with c1:
    st.markdown("**Kolom dibuang**: `PassengerId`, `Name`, `Ticket`, `Cabin` "
                "(identitas atau terlalu banyak kosong).")
    st.markdown("**Fitur baru**")
    st.markdown("- `FamilySize` = SibSp + Parch + 1\n"
                "- `IsAlone` = 1 jika FamilySize = 1")
with c2:
    st.markdown(f"**Fitur numerik ({len(NUM_COLS)})**: " + ", ".join(f"`{c}`" for c in NUM_COLS))
    st.markdown(f"**Fitur kategorik ({len(CAT_COLS)})**: " + ", ".join(f"`{c}`" for c in CAT_COLS))
    st.markdown("Numerik di-*scale* (StandardScaler), kategorik di-*one-hot encode*.")

st.subheader("3. Sebelum dan sesudah")
t1, t2, t3 = st.tabs(["Data mentah", "Fitur hasil rekayasa", "Matriks siap model"])
with t1:
    st.dataframe(df.head(10), hide_index=True, width="stretch")
with t2:
    st.dataframe(engineer(df).head(10), hide_index=True, width="stretch")
with t3:
    pre = make_preprocessor()
    mat = pre.fit_transform(engineer(df))
    names = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
    st.dataframe(pd.DataFrame(mat, columns=names).head(10).round(3),
                 hide_index=True, width="stretch")
    st.caption(f"Bentuk matriks: {mat.shape[0]} baris x {mat.shape[1]} kolom "
               f"(dari {len(FEATURES)} fitur asli setelah one-hot encoding).")

st.subheader("4. Pembagian data")
b = train_all()
c1, c2, c3 = st.columns(3)
c1.metric("Data latih", len(b["Xtr"]))
c2.metric("Data uji", len(b["Xte"]))
c3.metric("Proporsi selamat (latih / uji)",
          f"{b['ytr'].mean() * 100:.0f}% / {b['yte'].mean() * 100:.0f}%")
st.caption("Pembagian 80:20 dengan stratifikasi agar proporsi kelas target terjaga.")
