import os
import joblib
from typing import Tuple
from .preprocessing import preprocess_baseline, preprocess_morph_lite, preprocess_morph_real

MODELS_DIR = "models_storage"

FLOW_PREP = {
    "baseline": preprocess_baseline,
    "morph_lite": preprocess_morph_lite,
    "morph_real": preprocess_morph_real,
}

def predict_tfidf_lr(experiment_id: int, flow: str, text: str) -> Tuple[int, float]:
    vec_path = os.path.join(MODELS_DIR, f"{experiment_id}_{flow}_vectorizer.pkl")
    model_path = os.path.join(MODELS_DIR, f"{experiment_id}_{flow}_model.pkl")

    vec = joblib.load(vec_path)
    model = joblib.load(model_path)

    prep = FLOW_PREP[flow](text)
    X = vec.transform([prep])
    proba = model.predict_proba(X)[0][1]
    label = int(proba >= 0.5)
    return label, float(proba)

def predict_bert(experiment_id: int, flow: str, text: str) -> Tuple[int, float]:
    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
    except Exception as e:
        raise RuntimeError("BERT dependencies missing. Install torch + transformers.") from e

    from .preprocessing import clean_text
    prep = FLOW_PREP[flow](text)
    model_dir = os.path.join(MODELS_DIR, f"{experiment_id}_{flow}_bert")

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()

    enc = tokenizer([prep], truncation=True, padding=True, max_length=128, return_tensors="pt")
    with torch.no_grad():
        logits = model(**enc).logits
        prob = torch.softmax(logits, dim=-1)[0,1].item()
    label = int(prob >= 0.5)
    return label, float(prob)
