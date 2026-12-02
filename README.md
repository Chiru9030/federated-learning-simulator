# Federated Learning Simulator (`v1.0.0`)

![Python](https://img.shields.io/badge/Python-3.12%2B%20FedAvg%20SGD-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Pydantic%20v2-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Privacy](https://img.shields.io/badge/Privacy-Differential%20Noise%20%CF%83-10B981?style=for-the-badge)
![SQLite WAL](https://img.shields.io/badge/SQLite-WAL%20Run%20History-003B57?style=for-the-badge&logo=sqlite&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Non--Root%20Read--Only-2496ED?style=for-the-badge&logo=docker&logoColor=white)

A decentralized **Federated Averaging (FedAvg)** simulation coordinator and convergence visualizer where autonomous edge nodes (`Hospital-North`, `Bank-Core`, `Telco-Edge`, `Clinic-South`, `Retail-EU`) execute local mini-batch SGD on private non-IID data shards and transmit only differentially private gradient/weight updates to a global coordinator backed by **SQLite WAL**.

## Live Demo & Screenshots

![Federated Learning Simulator Console Screenshot](docs/screenshot.png)

<details>
<summary>Watch Live Multi-Round FedAvg Convergence Curve & Edge Isolation Walkthrough (GIF)</summary>

![Federated Learning Simulator Live Demo](docs/demo.gif)

</details>

## Architecture

```mermaid
flowchart TB
  Coord["FedAvg Coordinator + Hold-Out Eval"] -->|Global Weights (w, b)| N1["Hospital-North (On-Device SGD)"]
  Coord -->|Global Weights (w, b)| N2["Bank-Core (On-Device SGD)"]
  Coord -->|Global Weights (w, b)| N3["Telco-Edge (On-Device SGD)"]
  N1 -->|Weighted Delta + DP Gaussian σ| Agg["Sample-Weighted Averager"]
  N2 -->|Weighted Delta + DP Gaussian σ| Agg
  N3 -->|Weighted Delta + DP Gaussian σ| Agg
  Agg --> DB[("SQLite WAL (federated_runs)")]
  UI["Canvas Convergence Dashboard (CSP-Strict)"] -->|scrypt / HS256 JWT| API["FastAPI + Sliding Rate Limit"]
  API --> Coord
```

## Quick Start

### 1. Local Setup (Python 3.12+)

```bash
cp .env.example .env
pip install -r requirements.txt
pytest -v

# Start Federated Coordinator UI
uvicorn app.main:app --host 0.0.0.0 --port 8000

# Run multi-round simulation via CLI
python main.py simulate --nodes 6 --rounds 10 --dp-noise 0.02
```

### 2. Docker (`--read-only` Non-Root)

```bash
docker compose up --build -d
```

Or run standalone container using `.env`:

```bash
docker build -t federated-learning-simulator:v1.0.0 .
docker run -d --name fl-simulator \
  --read-only \
  --tmpfs /tmp:rw,noexec,nosuid,size=64m \
  --tmpfs /app/data:rw,uid=1000,gid=1000 \
  --env-file .env \
  -p 8000:8000 \
  federated-learning-simulator:v1.0.0
```

### 3. Kubernetes, Render & Ubuntu VM

```bash
kubectl apply -f k8s/
sudo bash deploy/vm/bootstrap.sh
```

Render blueprint included in [`render.yaml`](render.yaml).
