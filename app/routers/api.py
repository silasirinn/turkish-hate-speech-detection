import os
import json
import re
from datetime import datetime
from fastapi import APIRouter, UploadFile, File, HTTPException
import pandas as pd

from app.models.db import SessionLocal, Experiment
from app.models.schemas import UploadResponse, ExperimentConfig, ExperimentResponse, PredictRequest, PredictResponse
from app.ml.training_tfidf import train_eval_tfidf
from app.ml.training_bert import train_eval_bert
from app.ml.inference import predict_tfidf_lr, predict_bert

router = APIRouter()
DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

def _safe_name(name: str) -> str:
    name = os.path.basename(name)
    name = re.sub(r"[^a-zA-Z0-9._-]", "_", name)
    return name

@router.post("/upload", response_model=UploadResponse)
async def upload_dataset(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Lütfen .csv dosyası yükleyin.")
    safe = _safe_name(file.filename)
    dst = os.path.join(DATA_DIR, safe)

    content = await file.read()
    with open(dst, "wb") as f:
        f.write(content)

    # Validate columns
    try:
        df = pd.read_csv(dst)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"CSV okunamadı: {e}")

    if "text" not in df.columns or "label" not in df.columns:
        raise HTTPException(status_code=400, detail="CSV kolonları 'text' ve 'label' olmalı.")
    df = df.dropna(subset=["text", "label"])
    df["label"] = df["label"].astype(int)

    counts = df["label"].value_counts().to_dict()
    counts = {str(k): int(v) for k, v in counts.items()}

    return UploadResponse(filename=safe, rows=int(len(df)), label_counts=counts)

@router.post("/experiments", response_model=ExperimentResponse)
def create_and_run_experiment(config: ExperimentConfig):
    db = SessionLocal()
    try:
        exp = Experiment(
            dataset_filename=config.dataset_filename,
            status="running",
            model_type=config.model_type,
            config_json=config.model_dump_json()
        )
        db.add(exp)
        db.commit()
        db.refresh(exp)

        # Load data
        path = os.path.join(DATA_DIR, config.dataset_filename)
        df = pd.read_csv(path)
        if "text" not in df.columns or "label" not in df.columns:
            raise RuntimeError("CSV kolonları 'text' ve 'label' olmalı.")
        df = df.dropna(subset=["text", "label"])
        df["label"] = df["label"].astype(int)

        exp.dataset_size = int(len(df))

        ngram_range = tuple(map(int, config.tfidf_ngram_range.split(",")))
        flows = list(config.flows)

        results = []
        zemb_status = "unknown"
        elapsed = 0.0

        if config.model_type == "tfidf_lr":
            results, zemb_status = train_eval_tfidf(
                df=df,
                experiment_id=exp.id,
                test_size=config.test_size,
                random_seed=config.random_seed,
                ngram_range=ngram_range,
                flows=flows
            )
        else:
            # BERTurk
            results, zemb_status, elapsed = train_eval_bert(
                df=df,
                experiment_id=exp.id,
                test_size=config.test_size,
                random_seed=config.random_seed,
                flows=flows,
                epochs=config.bert_epochs,
                batch_size=config.bert_batch_size,
                max_len=config.bert_max_len
            )

        exp.results_json = json.dumps(results, ensure_ascii=False)
        exp.zemberek_status = zemb_status
        exp.status = "completed"
        db.commit()
        db.refresh(exp)

        return ExperimentResponse(
            id=exp.id,
            status=exp.status,
            dataset_filename=exp.dataset_filename,
            dataset_size=exp.dataset_size,
            model_type=exp.model_type,
            zemberek_status=exp.zemberek_status,
            config=json.loads(exp.config_json),
            results=json.loads(exp.results_json),
            error=exp.error or ""
        )
    except Exception as e:
        exp.status = "failed"
        exp.error = str(e)
        db.commit()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        db.close()

@router.get("/experiments/{experiment_id}", response_model=ExperimentResponse)
def get_experiment(experiment_id: int):
    db = SessionLocal()
    try:
        exp = db.query(Experiment).filter(Experiment.id == experiment_id).first()
        if not exp:
            raise HTTPException(status_code=404, detail="Deney bulunamadı.")
        return ExperimentResponse(
            id=exp.id,
            status=exp.status,
            dataset_filename=exp.dataset_filename,
            dataset_size=exp.dataset_size,
            model_type=exp.model_type,
            zemberek_status=exp.zemberek_status,
            config=json.loads(exp.config_json or "{}"),
            results=json.loads(exp.results_json or "[]"),
            error=exp.error or ""
        )
    finally:
        db.close()

@router.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    db = SessionLocal()
    try:
        exp = db.query(Experiment).filter(Experiment.id == req.experiment_id).first()
        if not exp:
            raise HTTPException(status_code=404, detail="Deney bulunamadı.")
        model_type = exp.model_type

        if model_type == "tfidf_lr":
            label, prob = predict_tfidf_lr(exp.id, req.flow, req.text)
        else:
            label, prob = predict_bert(exp.id, req.flow, req.text)

        return PredictResponse(label=label, prob=prob, flow=req.flow, model_type=model_type)
    except FileNotFoundError:
        raise HTTPException(status_code=400, detail="Model dosyası bulunamadı. Önce deneyi çalıştırın.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        db.close()
