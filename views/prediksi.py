import pandas as pd
import streamlit as st

from utils import LABEL_CLASS, LABEL_PORT, LABEL_SEX, predict, train_all

b = train_all()
names = list(b["models"])

st.title("Prediksi Satu Penumpang")
st.caption("Isi data penumpang, lalu lihat peluang selamatnya.")

with st.form("form_penumpang"):
    c1, c2 = st.columns(2)
    pclass = c1.selectbox("Kelas tiket", [1, 2, 3], index=2, format_func=LABEL_CLASS.get)
    sex = c2.selectbox("Jenis kelamin", ["female", "male"], format_func=LABEL_SEX.get)
    age = c1.number_input("Usia (tahun)", 0.0, 100.0, 28.0, step=1.0)
    fare = c2.number_input("Tarif tiket", 0.0, 600.0, 14.5, step=0.5)
    sibsp = c1.number_input("Saudara / pasangan di kapal", 0, 8, 0)
    parch = c2.number_input("Orang tua / anak di kapal", 0, 6, 0)
    emb = c1.selectbox("Pelabuhan naik", ["S", "C", "Q"], format_func=LABEL_PORT.get)
    model_name = c2.selectbox("Model", names, index=names.index(b["best"]))
    submitted = st.form_submit_button("Prediksi", type="primary")

if submitted:
    row = pd.DataFrame([{"Pclass": pclass, "Sex": sex, "Age": age, "SibSp": sibsp,
                         "Parch": parch, "Fare": fare, "Embarked": emb}])
    label, proba = predict(b["models"][model_name], row)
    p = float(proba[0])
    if label[0] == 1:
        st.markdown(f'<div class="result ok"><h2>Diprediksi SELAMAT</h2>'
                    f'<p>Peluang selamat {p * 100:.1f}% ({model_name}).</p></div>',
                    unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="result no"><h2>Diprediksi TIDAK SELAMAT</h2>'
                    f'<p>Peluang selamat hanya {p * 100:.1f}% ({model_name}).</p></div>',
                    unsafe_allow_html=True)
    st.progress(p, text=f"Peluang selamat: {p * 100:.1f}%")
    st.caption("Prediksi ini berasal dari pola statistik pada data historis, bukan kepastian.")
