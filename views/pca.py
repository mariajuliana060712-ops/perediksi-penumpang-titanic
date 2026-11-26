import numpy as np
import streamlit as st
from sklearn.decomposition import PCA

from utils import AMBER, CORAL, TEAL, engineer, load_data, make_preprocessor, new_fig, show

df = load_data()

st.title("Reduksi Dimensi (PCA)")
st.caption("Meringkas semua fitur menjadi sedikit komponen agar struktur data bisa dilihat.")


@st.cache_data
def run_pca():
    pre = make_preprocessor()
    X = pre.fit_transform(engineer(df))
    pca = PCA().fit(X)
    return pca, pca.transform(X)


pca, Z = run_pca()
ratio = pca.explained_variance_ratio_
cum = np.cumsum(ratio)

target = st.slider("Target variansi yang ingin dipertahankan (%)", 70, 99, 90)
n_needed = int(np.searchsorted(cum, target / 100) + 1)
st.success(f"Dibutuhkan **{n_needed}** komponen dari {len(ratio)} untuk menjelaskan "
           f"minimal {target}% variansi.")

c1, c2 = st.columns(2)
with c1:
    fig, ax = new_fig(5.5, 3.6)
    k = min(10, len(ratio))
    ax.bar(range(1, k + 1), ratio[:k] * 100, color=TEAL, label="Per komponen")
    ax.plot(range(1, k + 1), cum[:k] * 100, color=AMBER, marker="o", label="Kumulatif")
    ax.axhline(target, color=CORAL, ls="--", lw=1)
    ax.set_xlabel("Komponen utama")
    ax.set_ylabel("Variansi dijelaskan (%)")
    ax.set_title("Scree plot")
    ax.set_xticks(range(1, k + 1))
    ax.legend()
    show(fig)
with c2:
    fig, ax = new_fig(5.5, 3.6)
    for val, color, lab in [(0, CORAL, "Tidak selamat"), (1, TEAL, "Selamat")]:
        m = df["Survived"].values == val
        ax.scatter(Z[m, 0], Z[m, 1], s=14, alpha=0.55, color=color, label=lab)
    ax.set_xlabel(f"PC1 ({ratio[0] * 100:.0f}%)")
    ax.set_ylabel(f"PC2 ({ratio[1] * 100:.0f}%)")
    ax.set_title("Sebaran penumpang pada PC1 dan PC2")
    ax.legend()
    show(fig)

st.info("Penumpang selamat dan tidak selamat tampak mengelompok pada sisi yang berbeda, "
        "tetapi masih saling tumpang tindih. Artinya fitur punya daya pembeda, namun "
        "dibutuhkan model klasifikasi untuk memisahkannya lebih baik. "
        "PCA di sini dipakai untuk visualisasi; model pada halaman berikutnya "
        "memakai seluruh fitur.")
