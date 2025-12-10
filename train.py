import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
import joblib
import os

os.makedirs("models", exist_ok=True)

df = pd.read_csv("data/journals.csv")

# Numeric features
numeric_cols = ["sleep_hours","happiness","stress",
                "goals_completed","social_interactions_hours","learning_minutes"]

X = df[numeric_cols]

# Standardize
sc = StandardScaler()
Xs = sc.fit_transform(X)

# KMeans to define patterns
kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(Xs)
df["cluster"] = clusters

# Map clusters to labels
cluster_labels = {}
for c in df["cluster"].unique():
    avg_prod = df[df["cluster"]==c]["productivity_score"].mean()
    if avg_prod >= 7:
        cluster_labels[c] = "High Performance"
    elif avg_prod <= 4:
        cluster_labels[c] = "Problematic"
    else:
        cluster_labels[c] = "Normal"
df["pattern"] = df["cluster"].map(cluster_labels)

# Train RandomForest to predict cluster
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, df["cluster"])

# Save model, scaler, labels
joblib.dump({"model": model, "scaler": sc, "labels": cluster_labels}, "models/model.joblib")

print("Model trained! Patterns saved.")
