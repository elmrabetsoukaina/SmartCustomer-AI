from pathlib import Path
import sqlite3
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler as SS

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "customers.csv"
DB = ROOT / "data" / "smartcustomer.db"
MODEL = ROOT / "models" / "churn_model.joblib"

def generate_data(n=12000, seed=42):
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 73, n)
    spend = np.clip(rng.normal(68, 25, n), 15, 220).round(2)
    tickets = rng.poisson(1.7, n)
    contract = rng.choice(["Mensuel", "Annuel", "Deux ans"], n, p=[.55,.30,.15])
    payment = rng.choice(["Carte", "Prélèvement", "Virement"], n)
    satisfaction = np.clip(rng.normal(7.1, 1.6, n), 1, 10).round(1)
    late = rng.binomial(1, .18, n)
    logit = (-1.55 + .035*(24-tenure) + .42*(contract=="Mensuel")
             + .25*tickets - .24*(satisfaction-5) + .55*late
             + .006*(spend-65))
    prob = 1/(1+np.exp(-logit))
    churn = rng.binomial(1, prob)
    df = pd.DataFrame({
        "customer_id":[f"C{i:06d}" for i in range(1,n+1)],
        "tenure_months":tenure, "monthly_spend":spend,
        "support_tickets":tickets, "contract_type":contract,
        "payment_method":payment, "satisfaction_score":satisfaction,
        "late_payment":late, "churn":churn
    })
    return df

def ensure_data():
    DATA.parent.mkdir(exist_ok=True)
    if not DATA.exists():
        generate_data().to_csv(DATA, index=False)
    df = pd.read_csv(DATA)
    with sqlite3.connect(DB) as con:
        df.to_sql("customers", con, if_exists="replace", index=False)

def load_data():
    with sqlite3.connect(DB) as con:
        return pd.read_sql("SELECT * FROM customers", con)

def feature_pipeline():
    numeric = ["tenure_months","monthly_spend","support_tickets","satisfaction_score","late_payment"]
    categorical = ["contract_type","payment_method"]
    prep = ColumnTransformer([
        ("num", Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler())]), numeric),
        ("cat", Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),
                          ("onehot",OneHotEncoder(handle_unknown="ignore"))]), categorical)
    ])
    return Pipeline([("prep",prep),("model",RandomForestClassifier(
        n_estimators=250, max_depth=10, min_samples_leaf=4,
        class_weight="balanced", random_state=42, n_jobs=-1))])

def train_model(df):
    X = df.drop(columns=["customer_id","churn"])
    y = df["churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X,y,test_size=.25,random_state=42,stratify=y)
    model = feature_pipeline()
    model.fit(X_train,y_train)
    p = model.predict_proba(X_test)[:,1]
    pred = (p >= .5).astype(int)
    metrics = {"roc_auc":float(roc_auc_score(y_test,p)),
               "f1":float(f1_score(y_test,p,zero_division=0))}
    MODEL.parent.mkdir(exist_ok=True)
    joblib.dump(model,MODEL)
    return metrics

def load_model():
    return joblib.load(MODEL) if MODEL.exists() else None

def predict_risk(df, model):
    X = df.drop(columns=["customer_id","churn"])
    out = df.copy()
    out["churn_probability"] = model.predict_proba(X)[:,1]
    return out

def segment_customers(df):
    out = df.copy()
    cols = ["tenure_months","monthly_spend","support_tickets","satisfaction_score"]
    scaled = SS().fit_transform(out[cols])
    km = KMeans(n_clusters=4, random_state=42, n_init=10)
    out["cluster"] = km.fit_predict(scaled)
    stats = out.groupby("cluster")["monthly_spend"].mean().sort_values()
    labels = {stats.index[0]:"Clients à faible valeur",
              stats.index[1]:"Clients réguliers",
              stats.index[2]:"Clients à fort potentiel",
              stats.index[3]:"Clients premium"}
    out["segment"] = out["cluster"].map(labels)
    return out
