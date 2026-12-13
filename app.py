import os
import sys
import numpy as np
import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from load_data import load_all
from pipeline import FEATURES, make_logreg
from kernel_svm import load_llm_weights, make_weighted_svm
from rag import Index, patient_query, generate_explanation

st.set_page_config(page_title="ShiftGuard Research Dashboard", layout="wide")
st.title("ShiftGuard: Distribution-Shift-Aware Heart Disease Prediction")
st.caption(
    "LLM-Guided Custom Kernel Learning, Uncertainty-Based Selective Prediction, "
    "and RAG-Grounded Explanations | Research & Educational Prototype Only"
)


@st.cache_data
def get_uci_data():
    return load_all(os.path.join(ROOT, "data", "raw"))


@st.cache_data
def get_csv(rel_path):
    full = os.path.join(ROOT, rel_path)
    return pd.read_csv(full) if os.path.exists(full) else None


@st.cache_resource
def train_live_model(model_choice, held_out_site):
    df = get_uci_data()
    train_df = df if held_out_site == "All 4 UCI Sites" else df[df["site"] != held_out_site]
    if model_choice == "WeightedSVM_LLM":
        _, w_llm, _ = load_llm_weights(os.path.join(ROOT, "data", "raw", "llm_ratings.json"), FEATURES)
        clf = make_weighted_svm("fixed", fixed=w_llm, probability=True)
    else:
        clf = make_logreg()
    clf.fit(train_df[FEATURES], train_df["target"])
    return clf, len(train_df)


@st.cache_resource
def get_rag_index(backend, chunk_size, overlap):
    return Index(
        backend=backend,
        size=chunk_size,
        overlap=overlap,
        folder=os.path.join(ROOT, "data", "docs"),
        use_faiss=True,
    )


tabs = st.tabs([
    "1. Dataset & Shift",
    "2. Models & Kernel Weights",
    "3. Robustness & Abstention",
    "4. Live Prediction & RAG",
    "5. RAG Sensitivity",
])

with tabs[0]:
    st.subheader("UCI Multi-Hospital Cohort Overview")
    df = get_uci_data()
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Patient Records", len(df))
    c2.metric("UCI Hospital Sites", df["site"].nunique())
    c3.metric("Overall Disease Rate", f"{df['target'].mean():.1%}")

    site_stats = (
        df.groupby("site")
        .agg(
            patients=("target", "size"),
            disease_rate=("target", "mean"),
            mean_age=("age", "mean"),
            mean_chol=("chol", "mean"),
            missing_pct=("ca", lambda s: s.isna().mean() * 100),
        )
        .round(2)
    )
    st.dataframe(site_stats, use_container_width=True)

    st.markdown("**Feature Missingness Across All 4 Sites (%)**")
    miss = (df[FEATURES].isna().mean() * 100).round(1).sort_values(ascending=False)
    st.bar_chart(miss)

with tabs[1]:
    st.subheader("Baseline Models: Pooled vs. Cross-Site Shift")
    s3 = get_csv("results/step3_summary.csv")
    if s3 is not None:
        st.dataframe(s3, use_container_width=True)
    else:
        st.info("Run `python src/evaluate.py` to generate `results/step3_summary.csv`.")

    st.subheader("Custom Kernel Learning (Leave-One-Site-Out AUC)")
    col_a, col_b = st.columns(2)
    s7_sum = get_csv("results/step7_summary.csv")
    s7_site = get_csv("results/step7_per_site.csv")
    with col_a:
        if s7_sum is not None:
            st.markdown("**Macro-Average AUC (95% Bootstrap CI)**")
            st.dataframe(s7_sum, use_container_width=True)
    with col_b:
        if s7_site is not None:
            st.markdown("**Per-Site AUC**")
            st.dataframe(s7_site, use_container_width=True)

    st.subheader("Feature Relevance Weights (LLM vs. MI vs. Random Forest)")
    s7_wt = get_csv("results/step7_weights.csv")
    if s7_wt is not None:
        s7_wt = s7_wt.rename(columns={"Unnamed: 0": "feature"}).set_index("feature")
        st.bar_chart(s7_wt)

with tabs[2]:
    st.subheader("Simulated Distribution Shift & Missingness")
    s9 = get_csv("results/step9_shift_raw.csv")
    if s9 is not None:
        use = s9[s9["site"] != "switzerland"]
        auc_tbl = use.groupby(["scenario", "model"])["auc"].mean().unstack().round(3)
        st.dataframe(auc_tbl, use_container_width=True)
        st.bar_chart(auc_tbl)
    else:
        st.info("Run `python src/step9_shift.py` to generate `results/step9_shift_raw.csv`.")

    st.subheader("Uncertainty-Based Selective Prediction (Abstention)")
    s8 = get_csv("results/step8_abstention.csv")
    if s8 is not None:
        if "model" in s8.columns:
            sel_model = st.selectbox("Model", sorted(s8["model"].unique()))
            sub = s8[s8["model"] == sel_model]
        else:
            sub = s8
        sel_site = st.selectbox("Held-out Hospital", sorted(sub["site"].unique()))
        piv = sub[sub["site"] == sel_site].pivot(index="coverage", columns="signal", values="accuracy")
        st.line_chart(piv)
        st.dataframe(sub[sub["site"] == sel_site], use_container_width=True)

with tabs[3]:
    st.subheader("Interactive Patient Risk Assessment, Abstention & RAG Explanation")
    st.warning("Research and educational prototype only. Do not use for clinical diagnosis.")

    cfg1, cfg2, cfg3, cfg4 = st.columns(4)
    model_choice = cfg1.selectbox("Classifier", ["WeightedSVM_LLM", "LogReg"])
    held_out = cfg2.selectbox("Hold out site (shift test)", ["All 4 UCI Sites", "va", "cleveland", "hungarian", "switzerland"])
    conf_thresh = cfg3.slider("Acceptance confidence threshold", 0.50, 0.95, 0.70, 0.05)
    rag_backend = cfg4.selectbox("RAG Backend", ["tfidf", "sbert"])

    with st.form("patient_form"):
        c1, c2, c3, c4 = st.columns(4)
        age = c1.number_input("Age (years)", 20, 100, 58)
        sex = c1.selectbox("Sex", [(1.0, "Male (1)"), (0.0, "Female (0)")], format_func=lambda x: x[1])[0]
        cp = c1.selectbox(
            "Chest Pain Type (cp)",
            [(1.0, "1: Typical Angina"), (2.0, "2: Atypical Angina"), (3.0, "3: Non-anginal"), (4.0, "4: Asymptomatic")],
            format_func=lambda x: x[1],
        )[0]
        trestbps = c2.number_input("Resting BP (trestbps)", 80, 240, 145)
        chol = c2.number_input("Cholesterol (chol mg/dL)", 100, 600, 250)
        fbs = c2.selectbox("Fasting Blood Sugar > 120 (fbs)", [(0.0, "No (0)"), (1.0, "Yes (1)")], format_func=lambda x: x[1])[0]
        restecg = c3.selectbox("Resting ECG (restecg)", [0.0, 1.0, 2.0])
        thalach = c3.number_input("Max Heart Rate (thalach)", 60, 220, 132)
        exang = c3.selectbox("Exercise-Induced Angina (exang)", [(0.0, "No (0)"), (1.0, "Yes (1)")], index=1, format_func=lambda x: x[1])[0]
        oldpeak = c4.number_input("ST Depression (oldpeak)", 0.0, 6.5, 2.0, 0.1)
        slope = c4.selectbox("ST Slope (slope)", [1.0, 2.0, 3.0], index=1)
        ca_opt = c4.selectbox("Major Vessels (ca)", ["Missing", 0, 1, 2, 3], index=1)
        thal_opt = c4.selectbox("Thalassemia (thal)", ["Missing", 3, 6, 7], index=3)
        ca = np.nan if ca_opt == "Missing" else float(ca_opt)
        thal = np.nan if thal_opt == "Missing" else float(thal_opt)
        submitted = st.form_submit_button("Predict & Retrieve Medical Evidence")

    if submitted:
        row_dict = {
            "age": float(age), "sex": sex, "cp": cp, "trestbps": float(trestbps),
            "chol": float(chol), "fbs": fbs, "restecg": restecg, "thalach": float(thalach),
            "exang": exang, "oldpeak": float(oldpeak), "slope": slope, "ca": ca, "thal": thal,
        }
        clf, n_train = train_live_model(model_choice, held_out)
        X_one = pd.DataFrame([row_dict])[FEATURES]
        p = float(clf.predict_proba(X_one)[0, 1])
        conf = max(p, 1.0 - p)
        abstained = conf < conf_thresh
        label = "elevated heart disease risk" if p >= 0.5 else "lower heart disease risk"

        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Risk Prob.", f"{p:.1%}")
        m2.metric("Confidence", f"{conf:.1%}")
        m3.metric("Decision", "ABSTAIN" if abstained else ("HIGH RISK" if p >= 0.5 else "LOW RISK"))
        st.caption(f"Trained `{model_choice}` on {n_train} patient records.")

        try:
            idx = get_rag_index(rag_backend, 200, 40)
            q = patient_query(row_dict)
            hits = idx.search(q, k=3)
            st.markdown(f"**Retrieval Query:** `{q}` *(engine: `{idx.vector_engine}`)*")
            st.text(generate_explanation(label, conf, abstained, row_dict, hits, use_llm=False))
            with st.expander("View Retrieved Source Passages"):
                for h in hits:
                    st.markdown(f"**[{h['id']}]** (similarity score `{h['score']}`)")
                    st.write(h["text"])
        except Exception as exc:
            st.error(f"RAG retrieval error ({rag_backend}): {exc}")

with tabs[4]:
    st.subheader("RAG Retrieval Sensitivity Analysis")
    s11 = get_csv("results/step11_rag_sensitivity_real.csv")
    if s11 is not None:
        st.dataframe(s11, use_container_width=True)
    else:
        st.info("Run `python src/step11_rag_sensitivity.py` to generate `results/step11_rag_sensitivity_real.csv`.")
