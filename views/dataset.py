import pandas as pd
import streamlit as st

from utils import load_data, new_fig, show, TEAL

df = load_data()

st.title("Tentang Dataset")
st.caption("Data penumpang kapal RMS Titanic (891 baris, 12 kolom).")

st.subheader("Kamus data")
kamus = pd.DataFrame({
    "Kolom": ["PassengerId", "Survived", "Pclass", "Name", "Sex", "Age", "SibSp",
              "Parch", "Ticket", "Fare", "Cabin", "Embarked"],
    "Arti": ["ID penumpang", "Target: 0 = tidak selamat, 1 = selamat",
             "Kelas tiket (1 = atas, 3 = bawah)", "Nama penumpang", "Jenis kelamin",
             "Usia (tahun)", "Jumlah saudara/pasangan di kapal",
             "Jumlah orang tua/anak di kapal", "Nomor tiket", "Tarif tiket",
             "Nomor kabin", "Pelabuhan naik (C, Q, S)"],
    "Dipakai model": ["Tidak", "Target", "Ya", "Tidak", "Ya", "Ya", "Ya", "Ya",
                      "Tidak", "Ya", "Tidak (77% kosong)", "Ya"],
})
st.dataframe(kamus, hide_index=True, width="stretch")

st.subheader("Pratinjau data")
kelas = st.multiselect("Filter kelas tiket", [1, 2, 3], default=[1, 2, 3])
st.dataframe(df[df["Pclass"].isin(kelas)], hide_index=True, width="stretch", height=300)

c1, c2 = st.columns(2)
with c1:
    st.subheader("Statistik numerik")
    st.dataframe(df[["Age", "Fare", "SibSp", "Parch"]].describe().round(2), width="stretch")
with c2:
    st.subheader("Data kosong")
    miss = df.isna().sum()
    miss = miss[miss > 0].sort_values()
    fig, ax = new_fig(5, 2.6)
    bars = ax.barh(miss.index, miss.values, color=TEAL)
    for b, v in zip(bars, miss.values):
        ax.text(v + 8, b.get_y() + b.get_height() / 2,
                f"{v} ({v / len(df) * 100:.0f}%)", va="center", fontsize=9)
    ax.set_xlim(0, miss.max() * 1.3)
    ax.set_xlabel("Jumlah baris kosong")
    show(fig)
