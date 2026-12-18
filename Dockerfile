FROM python:3.13-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 curl && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cpu
COPY requirements-server.txt .
RUN pip install --no-cache-dir -r requirements-server.txt
COPY core.py pipeline.py server.py ./
COPY web ./web
COPY cache/ecapa ./cache/ecapa
COPY runs/selected ./runs/selected
COPY runs/summary.json ./runs/summary.json
COPY runs/quality.json runs/improvement.json runs/extension.json ./runs/
COPY runs/resample-aug/patch-epoch-4.pt ./runs/resample-aug/patch-epoch-4.pt
COPY demo ./demo
ENV UAP_DEVICE=cpu
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
