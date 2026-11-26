import pandas as pd
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import classification_report, confusion_matrix, roc_curve

from utils import AMBER, CORAL, GRID, TEAL, new_fig, show, train_all

b = train_all()
res = b["results"]

st.title("Modelling & Evaluasi")
st.caption("Empat algoritma dibandingkan; model terbaik dipilih dari cross-validation 5-fold pada data latih.")

st.subheader("Perbandingan model")
metric_cols = ["CV Accuracy", "Accuracy", "Precision", "Recall", "F1", "ROC AUC"]
st.dataframe(res.style.format({c: "{:.3f}" for c in metric_cols}),
             hide_index=True, width="stretch")
st.success(f"Model terbaik: **{b['best']}** "
           f"(CV accuracy {res.loc[0, 'CV Accuracy']:.3f}, "
           f"accuracy data uji {res.loc[0, 'Accuracy']:.3f}).")

fig, ax = new_fig(10, 3.4)
x = range(len(res))
w = 0.2
for i, (m, color) in enumerate(zip(["Accuracy", "F1", "ROC AUC"], [TEAL, AMBER, CORAL])):
    ax.bar([p + i * w for p in x], res[m], w, label=m, color=color)
ax.set_xticks([p + w for p in x], res["Model"])
ax.set_ylim(0.5, 1.0)
ax.set_title("Metrik pada data uji")
ax.legend(ncol=3)
show(fig)

st.subheader("Detail per model")
name = st.selectbox("Pilih model", list(b["models"]), index=list(b["models"]).index(b["best"]))
pipe = b["models"][name]
pred = pipe.predict(b["Xte"])
proba = pipe.predict_proba(b["Xte"])[:, 1]

c1, c2 = st.columns(2)
with c1:
    cm = confusion_matrix(b["yte"], pred)
    cmap = LinearSegmentedColormap.from_list("t", ["#162326", TEAL])
    fig, ax = new_fig(4.6, 3.6)
    ax.imshow(cm, cmap=cmap)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white",
                    fontsize=16, fontweight="bold")
    ax.set_xticks([0, 1], ["Tidak selamat", "Selamat"])
    ax.set_yticks([0, 1], ["Tidak selamat", "Selamat"])
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    ax.set_title("Confusion matrix")
    for s in ax.spines.values():
        s.set_visible(False)
    show(fig)
with c2:
    fpr, tpr, _ = roc_curve(b["yte"], proba)
    fig, ax = new_fig(4.6, 3.6)
    ax.plot(fpr, tpr, color=TEAL, lw=2.2,
            label=f"AUC = {res.set_index('Model').loc[name, 'ROC AUC']:.3f}")
    ax.plot([0, 1], [0, 1], color=GRID, ls="--")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Kurva ROC")
    ax.legend(loc="lower right")
    show(fig)

st.markdown("**Classification report**")
rep = pd.DataFrame(classification_report(
    b["yte"], pred, target_names=["Tidak selamat", "Selamat"], output_dict=True)).T
st.dataframe(rep.round(3), width="stretch")

st.subheader("Fitur paling berpengaruh (Random Forest)")
rf = b["models"]["Random Forest"]
names = [n.split("__", 1)[1] for n in rf.named_steps["pre"].get_feature_names_out()]
imp = pd.Series(rf.named_steps["model"].feature_importances_, index=names)
imp = imp.sort_values().tail(12)
fig, ax = new_fig(8, 4)
ax.barh(imp.index, imp.values, color=TEAL)
ax.set_xlabel("Importance")
show(fig)
