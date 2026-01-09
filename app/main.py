from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from app.routers import api
from app.models.db import init_db

app = FastAPI(title="NLP Hate Speech Demo")

init_db()

app.include_router(api.router, prefix="/api")

# Serve static UI
app.mount("/", StaticFiles(directory="app/static", html=True), name="static")
