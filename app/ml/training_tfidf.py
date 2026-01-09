import os
import json
import joblib
import pandas as pd
from dataclasses import dataclass
from typing import Dict, Any, List, Tuple

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from .preprocessing import preprocess_baseline, preprocess_morph_lite, preprocess_morph_real
from .zemberek_real_wrapper import get_zemberek_real

MODELS_DIR = "models_storage"
os.makedirs(MODELS_DIR, exist_ok=True)

FLOW_FN = {
    "baseline": preprocess_baseline,
    "morph_lite": preprocess_morph_lite,
    "morph_real": preprocess_morph_real,
}

def calculate_metrics(y_true, y_pred) -> Dict[str, Any]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }

def train_eval_tfidf(
    df: pd.DataFrame,
    experiment_id: int,
    test_size: float,
    random_seed: int,
    ngram_range: Tuple[int,int],
    flows: List[str]
) -> Tuple[List[Dict[str, Any]], str]:
    # split
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"],
        test_size=test_size,
        random_state=random_seed,
        stratify=df["label"]
    )

    # zemberek status only relevant for morph_real
    z = get_zemberek_real()
    zemberek_status = "active" if not z.use_fallback else "fallback"

    results = []
    for flow in flows:
        fn = FLOW_FN[flow]
        X_train_p = X_train.apply(fn)
        X_test_p = X_test.apply(fn)

        vec = TfidfVectorizer(ngram_range=ngram_range)
        X_train_vec = vec.fit_transform(X_train_p)
        X_test_vec = vec.transform(X_test_p)

        model = LogisticRegression(random_state=random_seed, max_iter=2000)
        model.fit(X_train_vec, y_train)

        y_pred = model.predict(X_test_vec)
        metrics = calculate_metrics(y_test, y_pred)

        # persist for inference
        joblib.dump(vec, os.path.join(MODELS_DIR, f"{experiment_id}_{flow}_vectorizer.pkl"))
        joblib.dump(model, os.path.join(MODELS_DIR, f"{experiment_id}_{flow}_model.pkl"))

        results.append({
            "name": f"{flow}+tfidf_lr",
            "flow": flow,
            "model_type": "tfidf_lr",
            "metrics": metrics
        })
    return results, zemberek_status
