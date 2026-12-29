FROM python:3.12-slim

WORKDIR /app

# Bibliothèque requise par XGBoost
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

# PyTorch version CPU (beaucoup plus légère), pour le LSTM
RUN pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY configs/ ./configs/
COPY front/ ./front/
COPY results/ ./results/

EXPOSE 8000 7860 5000
CMD ["python", "-m", "src.api.main"]
