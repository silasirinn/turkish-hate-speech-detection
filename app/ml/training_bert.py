import os
import time
import pandas as pd
from typing import Dict, Any, List, Tuple

MODELS_DIR = "models_storage"
os.makedirs(MODELS_DIR, exist_ok=True)

def _safe_import():
    try:
        import torch  # noqa
        from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
        return True
    except Exception:
        return False

def train_eval_bert(
    df: pd.DataFrame,
    experiment_id: int,
    test_size: float,
    random_seed: int,
    flows: List[str],
    model_name: str = "dbmdz/bert-base-turkish-cased",
    epochs: int = 1,
    batch_size: int = 8,
    max_len: int = 128,
) -> Tuple[List[Dict[str, Any]], str, float]:
    if not _safe_import():
        raise RuntimeError("BERTurk dependencies missing. Install torch + transformers or use TF-IDF model.")

    import numpy as np
    import torch
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments

    from .preprocessing import preprocess_baseline, preprocess_morph_lite, preprocess_morph_real

    FLOW_FN = {
        "baseline": preprocess_baseline,
        "morph_lite": preprocess_morph_lite,
        "morph_real": preprocess_morph_real,
    }

    start = time.time()

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tokenize_texts(texts):
        return tokenizer(list(texts), truncation=True, padding=True, max_length=max_len)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        acc = accuracy_score(labels, preds)
        pr, rc, f1, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
        cm = confusion_matrix(labels, preds).tolist()
        return {"accuracy": acc, "precision": pr, "recall": rc, "f1": f1, "confusion_matrix": cm}

    results = []

    # We'll fine-tune separately per flow for clean comparison
    for flow in flows:
        fn = FLOW_FN[flow]
        texts = df["text"].apply(fn)
        labels = df["label"].astype(int)

        X_train, X_test, y_train, y_test = train_test_split(
            texts, labels,
            test_size=test_size,
            random_state=random_seed,
            stratify=labels
        )

        train_enc = tokenize_texts(X_train)
        test_enc = tokenize_texts(X_test)

        class SimpleDataset(torch.utils.data.Dataset):
            def __init__(self, enc, labels):
                self.enc = enc
                self.labels = list(labels)
            def __len__(self):
                return len(self.labels)
            def __getitem__(self, idx):
                item = {k: torch.tensor(v[idx]) for k, v in self.enc.items()}
                item["labels"] = torch.tensor(self.labels[idx])
                return item

        train_ds = SimpleDataset(train_enc, y_train)
        test_ds = SimpleDataset(test_enc, y_test)

        model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

        out_dir = os.path.join(MODELS_DIR, f"{experiment_id}_{flow}_bert")
        args = TrainingArguments(
            output_dir=out_dir,
            learning_rate=2e-5,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            num_train_epochs=epochs,
            evaluation_strategy="epoch",
            save_strategy="no",
            logging_strategy="epoch",
            seed=random_seed,
            report_to=[],
        )

        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=train_ds,
            eval_dataset=test_ds,
            tokenizer=tokenizer,
            compute_metrics=compute_metrics
        )
        trainer.train()
        eval_metrics = trainer.evaluate()

        # Save model/tokenizer for inference
        trainer.save_model(out_dir)
        tokenizer.save_pretrained(out_dir)

        metrics = {
            "accuracy": float(eval_metrics.get("eval_accuracy", 0.0)),
            "precision": float(eval_metrics.get("eval_precision", 0.0)),
            "recall": float(eval_metrics.get("eval_recall", 0.0)),
            "f1": float(eval_metrics.get("eval_f1", 0.0)),
            "confusion_matrix": eval_metrics.get("eval_confusion_matrix", [[0,0],[0,0]]),
        }

        results.append({
            "name": f"{flow}+berturk",
            "flow": flow,
            "model_type": "berturk",
            "metrics": metrics,
            "model_name": model_name
        })

    elapsed = time.time() - start
    return results, "active", float(elapsed)
