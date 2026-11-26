import pandas as pd
import streamlit as st

from utils import REQUIRED_INPUT, load_data, predict, train_all

b = train_all()
names = list(b["models"])

st.title("Prediksi Massal (CSV)")
st.caption("Unggah file CSV berisi banyak penumpang, lalu unduh hasil prediksinya.")

st.markdown("**Kolom wajib:** " + ", ".join(f"`{c}`" for c in REQUIRED_INPUT) +
            ". Kolom lain (misalnya `Name` atau `Survived`) boleh ada dan akan dibiarkan.")

template = pd.DataFrame([
    {"Pclass": 1, "Sex": "female", "Age": 30, "SibSp": 0, "Parch": 0, "Fare": 80, "Embarked": "C"},
    {"Pclass": 3, "Sex": "male", "Age": 22, "SibSp": 1, "Parch": 0, "Fare": 7.25, "Embarked": "S"},
    {"Pclass": 2, "Sex": "female", "Age": 8, "SibSp": 1, "Parch": 2, "Fare": 26, "Embarked": "S"},
])
c1, c2 = st.columns(2)
c1.download_button("Unduh template CSV", template.to_csv(index=False).encode(),
                   "template_penumpang.csv", "text/csv")
use_sample = c2.toggle("Pakai 30 penumpang contoh dari dataset")

model_name = st.selectbox("Model", names, index=names.index(b["best"]))
file = st.file_uploader("Unggah CSV", type="csv")

data = None
if file is not None:
    data = pd.read_csv(file)
elif use_sample:
    data = load_data().sample(30, random_state=7).reset_index(drop=True)

if data is not None:
    missing = [c for c in REQUIRED_INPUT if c not in data.columns]
    if missing:
        st.error("Kolom wajib belum ada: " + ", ".join(missing))
        st.stop()

    clean = data.copy()
    clean["Sex"] = clean["Sex"].astype(str).str.lower().str.strip()
    clean["Embarked"] = clean["Embarked"].astype("string").str.upper().str.strip()
    for col in ["Pclass", "Age", "SibSp", "Parch", "Fare"]:
        clean[col] = pd.to_numeric(clean[col], errors="coerce")
    clean[["SibSp", "Parch"]] = clean[["SibSp", "Parch"]].fillna(0)
    bad = clean["Pclass"].isna() | ~clean["Sex"].isin(["male", "female"])
    if bad.any():
        st.warning(f"{int(bad.sum())} baris dilewati karena Pclass atau Sex tidak valid.")
    clean = clean[~bad]
    if clean.empty:
        st.error("Tidak ada baris valid untuk diprediksi.")
        st.stop()

    label, proba = predict(b["models"][model_name], clean)
    out = data.loc[clean.index].copy()
    out["Prediksi"] = pd.Series(label, index=clean.index).map({1: "Selamat", 0: "Tidak selamat"})
    out["Peluang_Selamat"] = (proba * 100).round(1)

    m1, m2, m3 = st.columns(3)
    m1.metric("Penumpang diprediksi", len(out))
    m2.metric("Diprediksi selamat", int((label == 1).sum()))
    m3.metric("Diprediksi tidak selamat", int((label == 0).sum()))
    if "Survived" in out.columns:
        acc = (label == out["Survived"].values).mean()
        st.info(f"Kolom `Survived` ditemukan: akurasi prediksi pada file ini {acc * 100:.1f}%.")

    st.dataframe(out, hide_index=True, width="stretch")
    st.download_button("Unduh hasil prediksi", out.to_csv(index=False).encode(),
                       "hasil_prediksi.csv", "text/csv", type="primary")
