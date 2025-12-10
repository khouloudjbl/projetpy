from flask import Flask, render_template, request, jsonify
import pandas as pd
import os
from sklearn.cluster import KMeans

app = Flask(__name__)

DATA_PATH = "data/journals.csv"

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/submit", methods=["POST"])
def submit():
    data = request.form.to_dict()

    # Convert numeric fields
    for key in data:
        if key not in ["user_id", "date"]:
            data[key] = float(data[key])

    df_new = pd.DataFrame([data])

    # Append or create CSV
    if os.path.exists(DATA_PATH):
        df_new.to_csv(DATA_PATH, mode="a", index=False, header=False)
    else:
        df_new.to_csv(DATA_PATH, index=False)

    return jsonify({"status": "saved"})

@app.route("/dashboard")
def dashboard():
    if not os.path.exists(DATA_PATH):
        return "No data yet. Add daily logs first."

    df = pd.read_csv(DATA_PATH)

    if df.shape[0] < 3:
        return "Not enough data to generate insights. Add at least 3 logs."

    # ---------------- Cluster computation ----------------
    numeric_cols = ["sleep_hours","happiness","stress","goals_completed",
                    "social_interactions_hours","learning_minutes","productivity_score"]

    kmeans = KMeans(n_clusters=3, random_state=42)
    clusters = kmeans.fit_predict(df[numeric_cols])
    df["cluster"] = clusters

    # Compute avg productivity per cluster
    cluster_avg_prod = {c: df[df["cluster"]==c]["productivity_score"].mean() for c in df["cluster"].unique()}

    # Sort clusters by avg productivity
    sorted_clusters = sorted(cluster_avg_prod.items(), key=lambda x: x[1])

    # Assign labels: lowest → Problematic, middle → Normal, highest → High Performance
    labels = ["Problematic","Normal","High Performance"]
    cluster_labels = {c: labels[i] for i, (c, _) in enumerate(sorted_clusters)}
    df["pattern"] = df["cluster"].map(cluster_labels)

    # ---------------- Averages ----------------
    avg_sleep = df["sleep_hours"].mean()
    avg_stress = df["stress"].mean()
    avg_happiness = df["happiness"].mean()

    # ---------------- Cluster counts ----------------
    cluster_counts = df["pattern"].value_counts().to_dict()

    # ---------------- Feature summary per cluster ----------------
    cluster_feature_summary = {}
    cluster_insights = {}
    for c in df["cluster"].unique():
        cluster_df = df[df["cluster"]==c]
        summary = {}
        insights = []

        for col in numeric_cols:
            summary[col] = round(cluster_df[col].mean(), 2)

        # Generate readable insights per cluster
        if summary["sleep_hours"] < 6:
            insights.append("Sleep is low (<6h) → might reduce performance")
        elif summary["sleep_hours"] > 7:
            insights.append("Good sleep (≥7h) contributes to better days")

        if summary["happiness"] >= 7:
            insights.append("High happiness (≥7) → positive days")
        elif summary["happiness"] <= 4:
            insights.append("Low happiness (≤4) → negative days")

        if summary["stress"] >= 6:
            insights.append("High stress (≥6) → problematic days")
        elif summary["stress"] <= 3:
            insights.append("Low stress (≤3) → good performance")

        if summary["social_interactions_hours"] >= 2:
            insights.append("Social interaction high (≥2h) → positive impact")
        elif summary["social_interactions_hours"] <= 1:
            insights.append("Low social interaction (≤1h) → may reduce well-being")

        cluster_feature_summary[cluster_labels[c]] = summary
        cluster_insights[cluster_labels[c]] = insights

    return render_template(
        "dashboard.html",
        avg_sleep=round(avg_sleep,2),
        avg_stress=round(avg_stress,2),
        avg_happiness=round(avg_happiness,2),
        cluster_counts=cluster_counts,
        cluster_feature_summary=cluster_feature_summary,
        cluster_insights=cluster_insights
    )

if __name__ == "__main__":
    app.run(debug=True)
