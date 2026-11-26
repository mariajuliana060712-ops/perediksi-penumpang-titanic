"""Fungsi bersama: data, rekayasa fitur, model, dan gaya tampilan."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ----------------------------------------------------------------------------
# KONFIGURASI  (ubah bagian ini sesuai kelompok Anda)
# ----------------------------------------------------------------------------
MEMBERS = [
    ("maria Juliana", "NIM 241011402597"),
    ("sandi bagus krisna", "NIM 241011402213"),
    ("Zahran anuru gerad", "NIM 241011400692"),
]

DATA_PATH = Path(__file__).parent / "data" / "titanic.csv"

TEAL, AMBER, CORAL = "#1fb5a5", "#f2b44a", "#ef6f6c"
TEXT, MUTED, GRID = "#e8eef0", "#9aa7ab", "#2a3438"

NUM_COLS = ["Age", "Fare", "SibSp", "Parch", "FamilySize"]
CAT_COLS = ["Pclass", "Sex", "Embarked", "IsAlone"]
FEATURES = NUM_COLS + CAT_COLS
REQUIRED_INPUT = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]

LABEL_SEX = {"male": "Laki-laki", "female": "Perempuan"}
LABEL_CLASS = {1: "Kelas 1", 2: "Kelas 2", 3: "Kelas 3"}
LABEL_PORT = {"C": "Cherbourg", "Q": "Queenstown", "S": "Southampton"}

plt.rcParams.update({
    "text.color": TEXT, "axes.labelcolor": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "axes.facecolor": "none",
    "figure.facecolor": "none", "savefig.facecolor": "none",
    "grid.color": GRID, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "legend.frameon": False,
    "legend.labelcolor": TEXT,
})


# ----------------------------------------------------------------------------
# DATA & PREPROCESSING
# ----------------------------------------------------------------------------
@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Ubah data mentah menjadi fitur model (termasuk FamilySize & IsAlone)."""
    x = df.copy()
    x["FamilySize"] = x["SibSp"] + x["Parch"] + 1
    x["IsAlone"] = (x["FamilySize"] == 1).astype(int).astype(str)
    x["Pclass"] = x["Pclass"].astype(int).astype(str)
    return x[FEATURES]


def make_preprocessor() -> ColumnTransformer:
    num = Pipeline([("imp", SimpleImputer(strategy="median")),
                    ("sc", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num, NUM_COLS), ("cat", cat, CAT_COLS)])


def make_pipeline(model) -> Pipeline:
    return Pipeline([("pre", make_preprocessor()), ("model", model)])


# ----------------------------------------------------------------------------
# MODEL
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Melatih model...")
def train_all() -> dict:
    df = load_data()
    X, y = engineer(df), df["Survived"]
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=7, min_samples_leaf=3, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=15),
    }
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    rows, fitted = [], {}
    for name, est in candidates.items():
        pipe = make_pipeline(est)
        cv = cross_val_score(pipe, Xtr, ytr, cv=skf, scoring="accuracy")
        pipe.fit(Xtr, ytr)
        pred = pipe.predict(Xte)
        proba = pipe.predict_proba(Xte)[:, 1]
        rows.append({
            "Model": name,
            "CV Accuracy": cv.mean(),
            "Accuracy": accuracy_score(yte, pred),
            "Precision": precision_score(yte, pred),
            "Recall": recall_score(yte, pred),
            "F1": f1_score(yte, pred),
            "ROC AUC": roc_auc_score(yte, proba),
        })
        fitted[name] = pipe

    results = pd.DataFrame(rows).sort_values("CV Accuracy", ascending=False)
    results = results.reset_index(drop=True)
    return {"models": fitted, "results": results, "best": results.loc[0, "Model"],
            "Xtr": Xtr, "Xte": Xte, "ytr": ytr, "yte": yte}


def predict(pipe, raw: pd.DataFrame):
    """Kembalikan (label 0/1, probabilitas selamat) untuk data mentah."""
    X = engineer(raw)
    return pipe.predict(X), pipe.predict_proba(X)[:, 1]


# ----------------------------------------------------------------------------
# TAMPILAN
# ----------------------------------------------------------------------------
def inject_css():
    st.markdown("""<style>
.hero{background:linear-gradient(135deg,#0f3d44 0%,#1b8f8f 100%);border-radius:16px;padding:34px 36px;margin:8px 0 22px 0}
.hero .eyebrow{color:#f2b44a;font-size:.72rem;font-weight:800;letter-spacing:.14em}
.hero h1{color:#fff;font-size:2.1rem;margin:6px 0 10px 0;padding:0}
.hero p{color:#dff3f1;font-size:1rem;max-width:760px;margin:0 0 16px 0}
.pill{display:inline-block;border:1px solid #6fd0c6;color:#e8fffb;border-radius:999px;padding:3px 14px;margin:0 8px 0 0;font-size:.8rem}
.kpi-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:16px;margin-bottom:18px}
.kpi{background:#142226;border-top:3px solid #1fb5a5;border-radius:12px;padding:16px 20px}
.kpi-l{color:#c9d6d9;font-size:.7rem;font-weight:800;letter-spacing:.1em;text-transform:uppercase}
.kpi-v{color:#fff;font-size:2rem;font-weight:800;margin-top:4px}
.member{background:#121a1d;border:1px solid #263338;border-radius:12px;padding:16px 18px}
.member b{color:#fff;font-size:1.02rem}
.member span{display:block;color:#9aa7ab;font-size:.8rem;margin-top:6px}
.result{border-radius:14px;padding:22px 26px;margin:14px 0}
.result.ok{background:#12332f;border:1px solid #1fb5a5}
.result.no{background:#3a1f21;border:1px solid #ef6f6c}
.result h2{margin:0 0 4px 0;padding:0;color:#fff}
.result p{margin:0;color:#d5e2e4}
</style>""", unsafe_allow_html=True)


def hero(eyebrow, title, desc, pills=()):
    chips = "".join(f'<span class="pill">{p}</span>' for p in pills)
    st.markdown(
        f'<div class="hero"><div class="eyebrow">{eyebrow}</div><h1>{title}</h1>'
        f'<p>{desc}</p><div>{chips}</div></div>', unsafe_allow_html=True)


def kpis(items):
    cells = "".join(
        f'<div class="kpi"><div class="kpi-l">{lab}</div><div class="kpi-v">{val}</div></div>'
        for lab, val in items)
    st.markdown(f'<div class="kpi-grid">{cells}</div>', unsafe_allow_html=True)


def members_grid():
    cols = st.columns(len(MEMBERS))
    for col, (name, nim) in zip(cols, MEMBERS):
        col.markdown(f'<div class="member"><b>{name}</b><span>{nim}</span></div>',
                     unsafe_allow_html=True)


def new_fig(w=6.5, h=3.6, **kw):
    return plt.subplots(figsize=(w, h), **kw)


def show(fig):
    fig.tight_layout()
    st.pyplot(fig, transparent=True)
    plt.close(fig)
