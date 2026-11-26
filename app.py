import streamlit as st

from utils import MEMBERS, inject_css

st.set_page_config(page_title="Prediksi Penumpang Titanic", page_icon="🚢", layout="wide")
inject_css()

pages = {
    "Pengantar": [
        st.Page("views/beranda.py", title="Beranda", icon=":material/home:", default=True),
        st.Page("views/dataset.py", title="Tentang Dataset", icon=":material/database:"),
        st.Page("views/eda.py", title="Eksplorasi Data (EDA)", icon=":material/bar_chart:"),
    ],
    "Pengolahan & Model": [
        st.Page("views/preprocessing.py", title="Preprocessing", icon=":material/tune:"),
        st.Page("views/pca.py", title="Reduksi Dimensi (PCA)", icon=":material/scatter_plot:"),
        st.Page("views/modelling.py", title="Modelling & Evaluasi", icon=":material/model_training:"),
    ],
    "Penerapan": [
        st.Page("views/prediksi.py", title="Prediksi Satu Penumpang", icon=":material/person:"),
        st.Page("views/massal.py", title="Prediksi Massal (CSV)", icon=":material/upload_file:"),
        st.Page("views/kesimpulan.py", title="Kesimpulan & Saran", icon=":material/task_alt:"),
    ],
}

pg = st.navigation(pages)

with st.sidebar:
    st.divider()
    st.caption("Prediksi keselamatan penumpang · data Titanic")
    st.markdown("**Anggota Kelompok**")
    for name, nim in MEMBERS:
        st.caption(f"{name} · {nim}")

pg.run()
