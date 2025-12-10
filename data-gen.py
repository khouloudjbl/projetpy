import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

os.makedirs("data", exist_ok=True)

rows = []
start = datetime.now() - timedelta(days=20)

for i in range(20):
    d = start + timedelta(days=i)
    rows.append({
        "user_id": "u1",
        "date": d.date(),
        "sleep_hours": np.random.uniform(4, 9),
        "happiness": np.random.randint(2, 9),
        "stress": np.random.randint(1, 9),
        "goals_completed": np.random.randint(0, 3),
        "social_interactions_hours": np.random.uniform(0, 3),
        "learning_minutes": np.random.randint(0, 60),
        "productivity_score": np.random.randint(1, 10)
    })

df = pd.DataFrame(rows)
df.to_csv("data/journals.csv", index=False)
print("Generated data!")
