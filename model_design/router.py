import csv
import re
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

class RouteSAGRouter:
    def __init__(self, csv_path: str = "evaluation/FreshQA_v042126.csv", threshold: float = 0.5):
        self.threshold = threshold
        self.model = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
            LogisticRegression(class_weight="balanced"),
        )
        self.fit(csv_path)

    def fit(self, csv_path: str):
        path = Path(csv_path) if Path(csv_path).exists() else Path("evaluation") / csv_path
        X, y = [], []
        with open(path, encoding="utf-8-sig", newline="") as f:
            f.readline()
            f.readline()
            for r in csv.DictReader(f):
                if r["split"].strip().upper() == "TEST" or not r["question"].strip():
                    continue
                ft, yr = r["fact_type"].strip(), r["effective_year"].strip()
                m = re.search(r"\d{4}", yr)
                year = (int(m.group()) - (1 if yr.lower().startswith("before ") else 0)) if m else 0
                label = "search" if (ft == "fast-changing" or (ft == "slow-changing" and year >= 2025)) else "static"
                X.append(r["question"].strip())
                y.append(label)
        self.model.fit(X, y)

    def __call__(self, question: str) -> str:
        prob = self.model.predict_proba([question])[0][list(self.model.classes_).index("search")]
        return "search" if prob >= self.threshold else "static"