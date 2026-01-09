from pydantic import BaseModel, Field
from typing import List, Optional, Literal, Dict, Any

class UploadResponse(BaseModel):
    filename: str
    rows: int
    label_counts: Dict[str, int]

class ExperimentConfig(BaseModel):
    dataset_filename: str
    test_size: float = Field(0.3, ge=0.05, le=0.95)
    random_seed: int = 42
    tfidf_ngram_range: str = "1,2"
    model_type: Literal["tfidf_lr", "berturk"] = "tfidf_lr"
    flows: List[Literal["baseline", "morph_lite", "morph_real"]] = ["baseline", "morph_lite"]
    bert_epochs: int = 1
    bert_batch_size: int = 8
    bert_max_len: int = 128

class ExperimentResponse(BaseModel):
    id: int
    status: str
    dataset_filename: str
    dataset_size: int
    model_type: str
    zemberek_status: str
    config: Dict[str, Any]
    results: List[Dict[str, Any]]
    error: str = ""

class PredictRequest(BaseModel):
    experiment_id: int
    flow: Literal["baseline", "morph_lite", "morph_real"] = "baseline"
    text: str

class PredictResponse(BaseModel):
    label: int
    prob: float
    flow: str
    model_type: str
