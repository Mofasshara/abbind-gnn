# AbBind-GNN v3 — User Manual

**Prescient-Style Antibody Design & Binding Prediction Platform**

---

## Quick Access

| Service | URL |
|---------|-----|
| **Dashboard** | http://localhost:8000 |
| **API Docs (Swagger)** | http://localhost:8000/docs |
| **API Docs (ReDoc)** | http://localhost:8000/redoc |
| **Health Check** | http://localhost:8000/health |

---

## 1. Installation (first time only)

```bash
cd ~/Programming/abbind_gnn

# Create virtual environment
uv venv .venv

# Install PyTorch (CPU)
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install PyTorch Geometric
uv pip install torch-geometric torch-scatter torch-sparse \
  -f https://data.pyg.org/whl/torch-2.11.0+cpu.html

# Install all other dependencies
uv pip install fastapi "uvicorn[standard]" pydantic pyyaml omegaconf \
  biopython pandas numpy scipy matplotlib seaborn plotly loguru \
  requests aiofiles httpx tqdm mlflow pytest pytest-asyncio pytest-cov

# Install the package itself
uv pip install -e . --no-deps
```

---

## 2. Start the API Server

### Option A — One-liner (recommended)
```bash
cd ~/Programming/abbind_gnn
./start.sh          # instant startup, mock embeddings (demo mode)
./start.sh real     # real ESM-2 embeddings (downloads 1.3GB on first run)
```

### Option B — Manual
```bash
cd ~/Programming/abbind_gnn

# Demo mode: instant, no model download, mock ESM-2 embeddings
USE_MOCK_ESM=true USE_SYNTHETIC=true .venv/bin/python -m uvicorn \
  abbind_gnn.api.app:app --host 0.0.0.0 --port 8000 --reload

# Production mode: real ESM-2 (first run downloads ~1.3GB)
USE_SYNTHETIC=true .venv/bin/python -m uvicorn \
  abbind_gnn.api.app:app --host 0.0.0.0 --port 8000 --reload
```

The server starts in ~3 seconds. You will see:
```
Uvicorn running on http://0.0.0.0:8000
Application startup complete.
```

Then open your browser at **http://localhost:8000**

> **Mock vs Real embeddings:** Mock mode uses deterministic random Gaussian vectors
> instead of ESM-2. The pipeline mechanics (design loop, scoring, active learning)
> work identically — only the biological meaning of the embedding is different.
> Use mock for demos, switch to real ESM-2 for actual research.

---

## 3. Using the Dashboard

### Dashboard Layout

```
┌─────────────────────────────────────────────────────────┐
│  AbBind-GNN v3            [API: Online ●]  [Run Status] │
├──────────────┬──────────────────────────────────────────┤
│              │  Stat tiles: Best Score / Candidates etc  │
│  Control     ├──────────────────────────────────────────┤
│  Panel       │  Chart 1: Binding Score Progression       │
│              │  Chart 2: Pareto Scatter (binding/stab)   │
│  [Run Design │  Chart 3: CDR-H3 Length Distribution      │
│   Loop]      │  Chart 4: Iteration Bar Chart             │
│              ├──────────────────────────────────────────┤
│  [Quick      │  Top Candidates Table                     │
│   Predict]   │                                           │
└──────────────┴──────────────────────────────────────────┘
```

### Step-by-Step: Run a Design Loop

1. **Paste antigen sequence** into the "Antigen Sequence" textarea
   - Example: `NITNLCPFGEVFNATRFASVYAWNRKRISNCVADYSVLYNSASFSTFKCYGVSPTKLNDLCFTNVYADSFVIRGDEVRQIAPGQTGKIADYNYKLPDDFTGCVIAWNSNNLDSKVGGNYNYLYRLFRKSNLKPFERDISTEIYQAGSTPCNGVEGFNCYFPLQSYGFQPTNGVGYQPYRVVVLSFELLHAPATVCGPKKSTNLVKNKCVNFNFNGLTGTGVLTESNKKFLPFQQFGRDIADTTDAVRDPQTLEILDITPCSFGGVSVITPGTNTSNQVAVLYQD`

2. **Adjust sliders:**
   - **Iterations**: 3–5 for demo, up to 10 for full run
   - **Candidates/iter**: 20 for fast demo, 50 for production
   - **Mutation rate**: 0.2 is default (20% of CDR residues mutated per pass)

3. **Select Focus CDR**: H3 (default — primary binding determinant)

4. **Click "Run Design Loop"** — results appear in ~10–30 seconds

5. Charts update automatically: progression line, Pareto scatter, CDR-H3 histogram, top candidates table

### Step-by-Step: Quick Predict

1. Scroll down in the sidebar to **Quick Predict**
2. Paste antibody sequence (heavy chain)
3. Paste antigen sequence
4. Click **Predict** — returns binding score + uncertainty in ~2 seconds

---

## 4. Using the API Directly

### POST /design — Full design loop

```bash
curl -X POST http://localhost:8000/design \
  -H "Content-Type: application/json" \
  -d '{
    "antigen_sequence": "MKTIIALSYIFCLVFAQASIMGSSMG...",
    "antigen_name": "my_target",
    "iterations": 3,
    "candidates_per_iter": 20,
    "mutation_rate": 0.2,
    "focus_cdr": "H3",
    "top_k": 5
  }'
```

**Response:**
```json
{
  "run_id": "a1b2c3d4",
  "status": "completed",
  "best_sequences": [
    {
      "name": "seed_ab_gen0023",
      "cdr_h3": "ARDNYGYYY",
      "predicted_score": 0.847,
      "uncertainty": 0.032,
      "observed_score": 0.821,
      "multi_objective_score": 0.763,
      "mutations": ["H3pos3D→Y", "H3pos7V→F"],
      "iteration": 2
    }
  ],
  "scores": [0.847, 0.831, ...],
  "history": [...],
  "total_candidates_evaluated": 30,
  "best_observed_score": 0.821
}
```

### POST /predict — Single prediction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "antibody_sequence": "EVQLVESGGGLVQPGG...",
    "antigen_sequence": "MKTIIALSYIFCLVFA...",
    "return_attention": true
  }'
```

### GET /runs — List all runs

```bash
curl http://localhost:8000/runs
```

### GET /runs/{run_id}/best — Top candidates from a run

```bash
curl "http://localhost:8000/runs/a1b2c3d4/best?top_k=5"
```

---

## 5. Run Tests

```bash
cd ~/Programming/abbind_gnn
.venv/bin/python -m pytest tests/ -v
```

Expected: **40 passed** in ~16 seconds. No GPU required.

---

## 6. Run the Jupyter Notebook

```bash
# Install notebook extras
uv pip install jupyter ipywidgets

# Start Jupyter
.venv/bin/jupyter notebook notebooks/01_demo_pipeline.ipynb
```

The notebook runs the full pipeline with synthetic data, generates all charts,
and demonstrates the mutation lineage tracking — no API needed.

---

## 7. Download Real Data (optional)

```bash
# Download SKEMPI 2.0 + SAbDab summary (~50MB total)
.venv/bin/python scripts/download_data.py

# Preprocess into train/val/test splits
.venv/bin/python scripts/preprocess_data.py
```

Then restart the server without `USE_SYNTHETIC=true` to use real data.

---

## 8. Docker (full stack)

```bash
docker-compose up
```

This starts:
- **API** at http://localhost:8000
- **MLflow tracking** at http://localhost:5000

---

## 9. Train the GNN

```bash
# Train on synthetic data (fast, ~5 min on CPU)
USE_SYNTHETIC=true .venv/bin/python -m abbind_gnn.training.trainer --synthetic

# Train on real SKEMPI data (requires download first)
.venv/bin/python -m abbind_gnn.training.trainer
```

Checkpoints saved to `models/checkpoints/best_model.pt`

---

## 10. Enable ESMFold (GPU required)

```bash
# Install ESMFold extras
uv pip install fair-esm openfold einops deepspeed

# Run with full structure prediction
USE_ESMFOLD=true .venv/bin/python -m uvicorn abbind_gnn.api.app:app --port 8000
```

---

## Environment Variables

| Variable | Default | Effect |
|----------|---------|--------|
| `USE_MOCK_ESM` | `false` | Use fast mock embedder (no download, demo mode) |
| `USE_SYNTHETIC` | `false` | Skip real data, use synthetic dataset |
| `USE_ESMFOLD` | `false` | Enable full ESMFold structure prediction (GPU) |
| `LOG_LEVEL` | `INFO` | Logging verbosity |

---

## Key Concepts (for interviews)

| Term | What it means in this system |
|------|------------------------------|
| **CDR-H3** | Heavy chain CDR loop 3 — primary antibody binding determinant |
| **ΔΔG** | Change in binding free energy on mutation (negative = better binding) |
| **GATv2Conv** | Graph Attention Network v2 — learns which residue contacts matter |
| **MC Dropout** | Monte Carlo Dropout — 20 forward passes with dropout ON → uncertainty estimate |
| **UCB** | Upper Confidence Bound — selects candidates with high score OR high uncertainty |
| **Pareto front** | Set of candidates where no single candidate beats all objectives simultaneously |
| **Lab-in-the-loop** | Simulated wet lab: adds realistic noise to model predictions |
