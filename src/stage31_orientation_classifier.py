"""STAGE 31 B4 (exploratory): leave-one-out logistic regression on image-level orientation features (E7),
80 held-out GlaS images; AUROC with 2000-resample bootstrap CI. Predicted and reference features."""
import json, os
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

ROOT = os.path.join(os.path.dirname(__file__), "..")
df = pd.read_csv(os.path.join(ROOT, "results_v2", "stage30", "E7_pathology", "image_features.csv"))
OUT = os.path.join(ROOT, "results_v2", "stage31", "B4_classifier"); os.makedirs(OUT, exist_ok=True)
y = df.label.values
res = {}
for src in ("pred", "ref"):
    X = df[[f"{src}_mean_S", f"{src}_coherence"]].values
    p = np.empty(len(y))
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        m = make_pipeline(StandardScaler(), LogisticRegression()).fit(X[tr], y[tr]); p[i] = m.predict_proba(X[i:i + 1])[0, 1]
    rng = np.random.default_rng(0); boots = []
    for _ in range(2000):
        idx = rng.integers(0, len(y), len(y))
        if len(set(y[idx])) == 2: boots.append(roc_auc_score(y[idx], p[idx]))
    res[src] = {"loo_auroc": float(roc_auc_score(y, p)), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}
json.dump(res, open(os.path.join(OUT, "classifier_results.json"), "w"), indent=2); print(res)
