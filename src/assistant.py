import os
import pandas as pd

def local_answer(question, df):
    q = question.lower()
    churn = df.groupby("contract_type")["churn"].mean().sort_values(ascending=False)
    if any(w in q for w in ["contrat","abonnement"]):
        name, rate = churn.index[0], churn.iloc[0]*100
        return f"Le contrat **{name}** présente le taux de churn le plus élevé (**{rate:.1f} %**) dans le jeu de démonstration."
    if any(w in q for w in ["satisfaction","satisf"]):
        rate = df.loc[df.churn==1,"satisfaction_score"].mean()
        other = df.loc[df.churn==0,"satisfaction_score"].mean()
        return f"La satisfaction moyenne est de **{rate:.1f}/10** chez les clients churnés contre **{other:.1f}/10** chez les clients conservés. Cela suggère une association, pas une causalité."
    if any(w in q for w in ["risque","churn","désabonnement"]):
        return (f"Le taux de churn global est de **{df.churn.mean()*100:.1f} %**. "
                f"L'ancienneté moyenne est de **{df.tenure_months.mean():.1f} mois**. "
                "Examinez ensuite le type de contrat, les tickets support et la satisfaction.")
    if any(w in q for w in ["revenu","chiffre","dépense","depense"]):
        return f"La dépense mensuelle cumulée du jeu de données est de **€{df.monthly_spend.sum():,.0f}**."
    return (f"Le jeu contient **{len(df):,} clients** et un taux de churn de "
            f"**{df.churn.mean()*100:.1f} %**. Essayez une question sur le churn, les contrats, "
            "la satisfaction ou les dépenses.")

def answer_question(question, df):
    # Optional OpenAI integration. Local analytics remains available without an API key.
    key = os.getenv("OPENAI_API_KEY")
    if key:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=key)
            summary = {
                "clients": int(len(df)),
                "churn_rate_pct": round(float(df.churn.mean()*100),2),
                "average_spend": round(float(df.monthly_spend.mean()),2),
                "contract_churn_pct": (df.groupby("contract_type").churn.mean()*100).round(2).to_dict()
            }
            response = client.responses.create(
                model=os.getenv("OPENAI_MODEL","gpt-4.1-mini"),
                instructions=("Tu es un assistant d'analyse business. Réponds en français, "
                              "uniquement à partir des statistiques fournies. Signale les limites "
                              "et ne présente pas une corrélation comme une causalité."),
                input=f"Statistiques: {summary}\nQuestion: {question}"
            )
            return response.output_text
        except Exception as exc:
            return f"Le service LLM n'a pas répondu ({exc}). Réponse locale :\\n\\n{local_answer(question,df)}"
    return local_answer(question, df)
