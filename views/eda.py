import pandas as pd
import streamlit as st

from utils import (AMBER, CORAL, LABEL_CLASS, LABEL_PORT, LABEL_SEX, TEAL, TEXT,
                   load_data, new_fig, show)

raw = load_data()
d = raw.assign(
    Sex=raw["Sex"].map(LABEL_SEX),
    Pclass=raw["Pclass"].map(LABEL_CLASS),
    Embarked=raw["Embarked"].map(LABEL_PORT),
)


def rate_bar(col, title, order=None):
    g = d.groupby(col)["Survived"].agg(["mean", "count"])
    if order:
        g = g.loc[[o for o in order if o in g.index]]
    fig, ax = new_fig(5.5, 3.4)
    bars = ax.bar(g.index.astype(str), g["mean"] * 100, color=TEAL)
    for b, (m, n) in zip(bars, zip(g["mean"], g["count"])):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5,
                f"{m * 100:.0f}%\n(n={n})", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Tingkat selamat (%)")
    ax.set_title(title)
    show(fig)


st.title("Eksplorasi Data (EDA)")
st.caption("Pola apa yang membedakan penumpang yang selamat dan tidak?")

t1, t2, t3, t4 = st.tabs(["Target & Gender", "Kelas & Pelabuhan", "Usia & Tarif", "Korelasi"])

with t1:
    c1, c2 = st.columns(2)
    with c1:
        counts = raw["Survived"].value_counts().sort_index()
        fig, ax = new_fig(5.5, 3.4)
        bars = ax.bar(["Tidak selamat", "Selamat"], counts.values, color=[CORAL, TEAL])
        for b, v in zip(bars, counts.values):
            ax.text(b.get_x() + b.get_width() / 2, v + 8,
                    f"{v} ({v / len(raw) * 100:.0f}%)", ha="center", fontsize=9)
        ax.set_ylim(0, counts.max() * 1.15)
        ax.set_title("Distribusi target")
        show(fig)
    with c2:
        rate_bar("Sex", "Tingkat selamat menurut jenis kelamin")
    st.info("Perempuan jauh lebih besar peluang selamatnya dibanding laki-laki. "
            "Ini fitur paling berpengaruh pada data.")

with t2:
    c1, c2 = st.columns(2)
    with c1:
        rate_bar("Pclass", "Tingkat selamat menurut kelas tiket",
                 order=list(LABEL_CLASS.values()))
    with c2:
        rate_bar("Embarked", "Tingkat selamat menurut pelabuhan",
                 order=list(LABEL_PORT.values()))
    st.info("Semakin tinggi kelas tiket, semakin besar peluang selamat. "
            "Perbedaan antar pelabuhan sebagian besar mencerminkan komposisi kelas penumpangnya.")

with t3:
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = new_fig(5.5, 3.4)
        ax.hist([d.loc[d.Survived == 0, "Age"].dropna(), d.loc[d.Survived == 1, "Age"].dropna()],
                bins=20, stacked=True, color=[CORAL, TEAL],
                label=["Tidak selamat", "Selamat"])
        ax.set_xlabel("Usia")
        ax.set_ylabel("Jumlah penumpang")
        ax.set_title("Distribusi usia")
        ax.legend()
        show(fig)
    with c2:
        age_grp = pd.cut(d["Age"], [0, 12, 18, 35, 60, 100],
                         labels=["Anak (≤12)", "Remaja (13-18)", "Dewasa muda (19-35)",
                                 "Dewasa (36-60)", "Lansia (>60)"])
        g = d.groupby(age_grp, observed=True)["Survived"].mean() * 100
        fig, ax = new_fig(5.5, 3.4)
        bars = ax.bar(g.index.astype(str), g.values, color=AMBER)
        for b, v in zip(bars, g.values):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", fontsize=9)
        ax.set_ylim(0, 100)
        ax.set_ylabel("Tingkat selamat (%)")
        ax.set_title("Tingkat selamat menurut kelompok usia")
        plt_labels = ax.get_xticklabels()
        for lab in plt_labels:
            lab.set_rotation(20)
            lab.set_ha("right")
        show(fig)

    fig, ax = new_fig(11, 3.2)
    ax.hist([d.loc[d.Survived == 0, "Fare"], d.loc[d.Survived == 1, "Fare"]],
            bins=30, range=(0, 150), stacked=True, color=[CORAL, TEAL],
            label=["Tidak selamat", "Selamat"])
    ax.set_xlabel("Tarif (dipotong sampai 150 agar terbaca)")
    ax.set_ylabel("Jumlah penumpang")
    ax.set_title("Distribusi tarif tiket")
    ax.legend()
    show(fig)

with t4:
    num = raw[["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]].copy()
    num["Perempuan"] = (raw["Sex"] == "female").astype(int)
    corr = num.corr()
    fig, ax = new_fig(6.5, 5)
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=40, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if abs(v) > 0.45 else "#111")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Korelasi antar variabel numerik")
    fig.colorbar(im, ax=ax, fraction=0.04)
    show(fig)
    st.info("Korelasi terkuat dengan keselamatan: jenis kelamin perempuan (positif) "
            "dan kelas tiket (negatif, artinya kelas 1 lebih selamat).")
