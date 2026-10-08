# FeedRankAI

A production-style recommendation engine portfolio project utilizing synthetic user data and interactions to train and benchmark multiple candidate retrieval and ranking models.

## Architecture Overview

```mermaid
graph TD
    A[Synthetic Data Generator] -->|Saves CSVs| B[(data/raw)]
    B --> C[Simulation Engine / Session Simulator]
    C -->|Simulates Feed Scrolls| D[(data/processed)]
    D --> E[Feature Engineering Pipeline]
    E --> F[Candidate Retrieval]
    F -->|FAISS / Random / Hybrid| G[Candidate Set]
    G --> H[Ranking Factory]
    H -->|Random Forest / XGBoost / LightGBM / Neural Ranker| I[Ranked Feed]
    I --> J[FastAPI API Endpoint]
    J -->|CORS WebSocket / HTTP| K[React Web Dashboard]
```

## Quick Start

### Prerequisites
- Python 3.12+
- Docker & Docker Compose (optional)

### Installation
1. Clone the repository
2. Install the package in editable mode:
   ```bash
   make install
   ```
3. Copy environment configuration:
   ```bash
   cp .env.example .env
   ```

### Operational Pipeline Flow
Run the operations step-by-step using the `Makefile` hooks:
1. **Generate Data**: `make generate-data`
2. **Train Models**: `make train` (configures and triggers model training pipelines)
3. **Run Benchmark**: `make benchmark` (benchmarks metrics: MAE, RMSE, R², Precision@K, Recall@K, NDCG@K across all architectures)
4. **Evaluate Model**: `make evaluate`
5. **Start Dev Server**: `make dev`

## Core Directory Layout
- `feedrankai/app/`: Primary application source files
  - `generators/`: Synthetic user, content, and history creators
  - `simulation/`: Engine reproducing scroll events and sessions
  - `features/`: Pipeline transforming raw frames into features
  - `retrieval/`: Base interfaces and retriever subclasses (FAISS, Random, Hybrid)
  - `ranking/`: Base rankers, tree structures, PyTorch modules, factories
  - `neural/`: Deep learning model definitions (towers) and trainers
  - `evaluation/`: Scoring structures and benchmarking comparisons
  - `visualization/`: Matplotlib and Seaborn pipeline generators
  - `explainability/`: SHAP, feature-importance wrappers
- `configs/`: Hyperparameters and configuration overrides
- `scripts/`: Python run executors and command interfaces
- `frontend/`: React Vite dashboard client
