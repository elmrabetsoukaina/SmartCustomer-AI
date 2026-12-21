import os
import sqlite3
import pandas as pd
import streamlit as st
import plotly.express as px
from src.pipeline import ensure_data, load_data, train_model, load_model, predict_risk, segment_customers
from src.assistant import answer_question

st.set_page_config(page_title="SmartCustomer AI", page_icon="📊", layout="wide")
st.title("📊 SmartCustomer AI")
st.caption("Customer Intelligence • Churn Prediction • Business Analytics")

ensure_data()
df = load_data()

with st.sidebar:
    st.header("Navigation")
    page = st.radio("Espace", ["Vue d'ensemble", "Risque de churn", "Segmentation client", "Assistant IA", "À propos"])
    st.divider()
    st.metric("Clients analysés", f"{len(df):,}")

if page == "Vue d'ensemble":
    st.subheader("Vue d'ensemble business")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Clients", f"{len(df):,}")
    c2.metric("Chiffre d'affaires", f"€{df['monthly_spend'].sum():,.0f}")
    c3.metric("Taux de churn", f"{df['churn'].mean()*100:.1f}%")
    c4.metric("Ancienneté moyenne", f"{df['tenure_months'].mean():.1f} mois")
    a,b = st.columns(2)
    with a:
        fig = px.histogram(df, x="tenure_months", color="churn", nbins=24,
                           barmode="overlay", title="Ancienneté selon le churn",
                           labels={"tenure_months":"Ancienneté (mois)", "churn":"Churn"})
        st.plotly_chart(fig, use_container_width=True)
    with b:
        churn_by_plan = df.groupby("contract_type", as_index=False)["churn"].mean()
        churn_by_plan["churn"] *= 100
        fig = px.bar(churn_by_plan, x="contract_type", y="churn",
                     title="Taux de churn par type de contrat",
                     labels={"contract_type":"Contrat", "churn":"Churn (%)"})
        st.plotly_chart(fig, use_container_width=True)
    st.subheader("Aperçu des données")
    st.dataframe(df.head(15), use_container_width=True)

elif page == "Risque de churn":
    st.subheader("Prédiction du risque de désabonnement")
    if st.button("Entraîner / actualiser le modèle"):
        metrics = train_model(df)
        st.success(f"Modèle entraîné — ROC-AUC : {metrics['roc_auc']:.3f} | F1-score : {metrics['f1']:.3f}")
    model = load_model()
    if model is None:
        st.info("Aucun modèle trouvé : cliquez sur « Entraîner / actualiser le modèle ».")
    else:
        scored = predict_risk(df, model)
        scored["risk_label"] = pd.cut(scored["churn_probability"], [-0.01, .35, .65, 1],
                                      labels=["Faible", "Modéré", "Élevé"])
        c1,c2,c3 = st.columns(3)
        c1.metric("Risque élevé", int((scored["risk_label"]=="Élevé").sum()))
        c2.metric("Risque modéré", int((scored["risk_label"]=="Modéré").sum()))
        c3.metric("Probabilité moyenne", f"{scored['churn_probability'].mean()*100:.1f}%")
        fig = px.histogram(scored, x="churn_probability", color="risk_label",
                           title="Distribution des probabilités de churn",
                           labels={"churn_probability":"Probabilité de churn"})
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(scored.sort_values("churn_probability", ascending=False)
                     [["customer_id","contract_type","tenure_months","monthly_spend",
                       "support_tickets","churn_probability","risk_label"]].head(30),
                     use_container_width=True)
        st.download_button("Télécharger les scores CSV",
                           scored.to_csv(index=False).encode("utf-8"),
                           "customer_churn_scores.csv", "text/csv")

elif page == "Segmentation client":
    st.subheader("Segmentation RFM & clustering")
    seg = segment_customers(df)
    counts = seg["segment"].value_counts().reset_index()
    counts.columns = ["segment","clients"]
    a,b = st.columns(2)
    with a:
        st.plotly_chart(px.pie(counts, names="segment", values="clients",
                               title="Répartition des segments"), use_container_width=True)
    with b:
        summary = seg.groupby("segment", as_index=False).agg(
            clients=("customer_id","count"),
            depense_moyenne=("monthly_spend","mean"),
            anciennete_moyenne=("tenure_months","mean"),
            churn=("churn","mean"))
        summary["churn"] = (summary["churn"]*100).round(1)
        st.dataframe(summary.round(1), use_container_width=True)
    st.download_button("Télécharger la segmentation",
                       seg.to_csv(index=False).encode("utf-8"),
                       "customer_segments.csv", "text/csv")

elif page == "Assistant IA":
    st.subheader("Assistant d'analyse commerciale")
    st.write("Posez une question sur les indicateurs, les segments ou le risque client.")
    q = st.text_input("Votre question", placeholder="Quel contrat présente le taux de churn le plus élevé ?")
    if st.button("Analyser", type="primary", disabled=not q.strip()):
        with st.spinner("Analyse en cours..."):
            st.markdown(answer_question(q, df))
    st.caption("Mode local inclus. Pour activer les réponses LLM, configurez OPENAI_API_KEY dans votre environnement.")

elif page == "À propos":
    st.subheader("À propos du projet")
    st.markdown("""
    **SmartCustomer AI** est un projet portfolio démontrant une chaîne analytique de bout en bout :
    ingestion de données synthétiques, stockage SQLite, analyse exploratoire, segmentation,
    prédiction de churn, visualisation et assistant conversationnel optionnel.

    Les données fournies sont entièrement synthétiques. Les performances affichées sont calculées
    sur ce jeu de démonstration et ne représentent pas des résultats d'entreprise.
    """)
    st.code("Python • Pandas • SQL/SQLite • Scikit-learn • Plotly • Streamlit • LLM API (optionnelle)")
