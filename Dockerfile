FROM python:3.11-slim

# Java for Zemberek Real
RUN apt-get update && apt-get install -y --no-install-recommends openjdk-17-jre-headless gcc g++ && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN pip install -U pip && pip install -r requirements.txt

COPY . /app

ENV PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["uvicorn","app.main:app","--host","0.0.0.0","--port","8000"]
