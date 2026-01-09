import json
from datetime import datetime
from sqlalchemy import create_engine, Column, Integer, String, DateTime, Text
from sqlalchemy.orm import sessionmaker, declarative_base

DB_URL = "sqlite:///./experiments.db"

engine = create_engine(DB_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base = declarative_base()

class Experiment(Base):
    __tablename__ = "experiments"

    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    dataset_filename = Column(String, nullable=False)
    dataset_size = Column(Integer, default=0)

    status = Column(String, default="created")  # created/running/completed/failed
    zemberek_status = Column(String, default="unknown")  # active/fallback/unknown
    model_type = Column(String, default="tfidf_lr")  # tfidf_lr/berturk

    config_json = Column(Text, default="{}")
    results_json = Column(Text, default="[]")  # list of result dicts
    error = Column(Text, default="")

def init_db():
    Base.metadata.create_all(bind=engine)
