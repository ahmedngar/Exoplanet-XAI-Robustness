import joblib
import numpy as np
import pandas as pd
import streamlit as st
import shap
import matplotlib.pyplot as plt
from lime.lime_tabular import LimeTabularExplainer

st.set_page_config(page_title="Exoplanet XAI", layout="wide")
st.title("🪐 Exoplanet Habitability: SHAP vs LIME")
st.caption("Explaining an XGBoost classifier and testing how stable the explanations are under noise.")


# ---------- تحميل الموديل والبيانات ----------
@st.cache_resource
def load_bundle():
    b = joblib.load("exoplanet_xai_bundle.joblib")
    pipe = b["pipeline"]
    prep = pipe.steps[0][1]      # المعالجة
    model = pipe.steps[-1][1]    # XGBoost
    X_train, X_test, y_test = b["X_train"], b["X_test"], b["y_test"]
    Xtr = prep.transform(X_train)
    names = list(prep.get_feature_names_out())
    shap_exp = shap.TreeExplainer(model)
    lime_exp = LimeTabularExplainer(
        Xtr, feature_names=names, mode="classification",
        class_names=["Non-Habitable", "Habitable"], random_state=42)
    return pipe, prep, model, X_train, X_test, y_test, names, shap_exp, lime_exp


pipe, prep, model, X_train, X_test, y_test, names, shap_exp, lime_exp = load_bundle()
num_cols = X_test.select_dtypes(include="number").columns.tolist()


def shap_values_for(row_proc):
    sv = shap_exp.shap_values(row_proc)
    if isinstance(sv, list):
        sv = sv[1]
    return np.asarray(sv)[0]


def lime_values_for(row_proc, seed=42):
    from sklearn.utils import check_random_state
    lime_exp.random_state = check_random_state(seed)
    exp = lime_exp.explain_instance(row_proc[0], model.predict_proba,
                                    num_features=len(names), num_samples=1000)
    out = np.zeros(len(names))
    for j, w in exp.as_map()[1]:
        out[j] = w
    return out


def top_k(v, k=5):
    return set(np.argsort(-np.abs(v))[:k])


def bar_plot(values, title, k=10):
    idx = np.argsort(-np.abs(values))[:k][::-1]
    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.barh([names[i] for i in idx], values[idx],
            color=["#d1495b" if values[i] > 0 else "#2e86ab" for i in idx])
    ax.set_title(title)
    ax.axvline(0, color="gray", lw=0.8)
    plt.tight_layout()
    return fig


# ---------- الشريط الجانبي ----------
st.sidebar.header("Settings")
pos = st.sidebar.checkbox("Show only habitable planets (true label)", value=False)
pool = X_test[y_test.loc[X_test.index] == 1] if pos else X_test
idx = st.sidebar.selectbox("Planet (row index)", pool.index.tolist())
noise_pct = st.sidebar.slider("Noise level (relative %, numeric features)", 0, 30, 5)
seed = st.sidebar.number_input("Noise seed", 0, 9999, 0)
run_lime = st.sidebar.checkbox("Run LIME (a few seconds)", value=True)

row = X_test.loc[[idx]]

# ---------- التنبؤ ----------
prob = pipe.predict_proba(row)[0, 1]
c1, c2, c3 = st.columns(3)
c1.metric("P(Habitable)", f"{prob:.3f}")
c2.metric("Predicted", "Habitable" if prob >= 0.5 else "Non-Habitable")
c3.metric("True label", "Habitable" if y_test.loc[idx] == 1 else "Non-Habitable")

with st.expander("Planet features"):
    st.dataframe(row.T)

# ---------- إضافة ضوضاء ----------
rng = np.random.default_rng(int(seed))
row_noisy = row.copy()
for c in num_cols:
    v = row_noisy[c].values.astype(float)
    row_noisy[c] = v * (1 + rng.normal(0, noise_pct / 100, size=len(v)))
prob_n = pipe.predict_proba(row_noisy)[0, 1]
st.write(f"Prediction after noise: **{prob_n:.3f}** (change {prob_n - prob:+.3f})")

A, B = prep.transform(row), prep.transform(row_noisy)

# ---------- SHAP ----------
sA, sB = shap_values_for(A), shap_values_for(B)
st.subheader("SHAP")
col1, col2 = st.columns(2)
col1.pyplot(bar_plot(sA, "SHAP: original"))
col2.pyplot(bar_plot(sB, f"SHAP: noise {noise_pct}%"))
jac_s = len(top_k(sA) & top_k(sB)) / len(top_k(sA) | top_k(sB))
cos_s = float(np.dot(sA, sB) / (np.linalg.norm(sA) * np.linalg.norm(sB) + 1e-12))
m1, m2 = st.columns(2)
m1.metric("SHAP Jaccard@5", f"{jac_s:.2f}")
m2.metric("SHAP Cosine", f"{cos_s:.2f}")

# ---------- LIME ----------
if run_lime:
    with st.spinner("Running LIME..."):
        lA, lB = lime_values_for(A), lime_values_for(B)
    st.subheader("LIME")
    col3, col4 = st.columns(2)
    col3.pyplot(bar_plot(lA, "LIME: original"))
    col4.pyplot(bar_plot(lB, f"LIME: noise {noise_pct}%"))
    jac_l = len(top_k(lA) & top_k(lB)) / len(top_k(lA) | top_k(lB))
    cos_l = float(np.dot(lA, lB) / (np.linalg.norm(lA) * np.linalg.norm(lB) + 1e-12))
    m3, m4 = st.columns(2)
    m3.metric("LIME Jaccard@5", f"{jac_l:.2f}")
    m4.metric("LIME Cosine", f"{cos_l:.2f}")

    # LIME ضد نفسه بنفس الصف بعد بذرة مختلفة (مصدر عدم الاستقرار الأساسي)
    lC = lime_values_for(A, seed=7)
    jac_self = len(top_k(lA) & top_k(lC)) / len(top_k(lA) | top_k(lC))
    st.info(f"LIME vs. LIME with a different random seed (no noise): Jaccard@5 = {jac_self:.2f}")