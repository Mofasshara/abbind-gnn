# AbBind-GNN v3 — User Manual

**Prescient-Style Antibody Design & Binding Prediction Platform**

---

## Table of Contents

- [What Is This?](#what-is-this)
  - [Simple Explanation](#simple-explanation-no-biology-or-ml-background-needed)
  - [In-Depth Technical Description](#in-depth-technical-description)
    - [Problem Domain](#problem-domain)
    - [Architecture Overview](#architecture-overview)
    - [Data](#data)
    - [API & Frontend](#api--frontend)
- [Current Status](#current-status)
- [Quick Access](#quick-access)
- [1. Installation](#1-installation-first-time-only)
- [2. Start the API Server](#2-start-the-api-server)
- [3. Using the Dashboard](#3-using-the-dashboard)
  - [Dashboard Layout](#dashboard-layout)
  - [Run a Design Loop](#step-by-step-run-a-design-loop)
  - [Quick Predict](#step-by-step-quick-predict)
- [4. Using the API Directly](#4-using-the-api-directly)
  - [POST /design](#post-design--full-design-loop)
  - [POST /predict](#post-predict--single-prediction)
  - [GET /runs](#get-runs--list-all-runs)
  - [GET /runs/{run_id}/best](#get-runsrun_idbest--top-candidates-from-a-run)
- [5. Run Tests](#5-run-tests)
- [6. Run the Jupyter Notebook](#6-run-the-jupyter-notebook)
- [7. Download Real Data](#7-download-real-data-optional)
- [8. Docker](#8-docker-full-stack)
- [9. Train the GNN](#9-train-the-gnn)
- [10. Enable ESMFold](#10-enable-esmfold-gpu-required)
- [Environment Variables](#environment-variables)
- [Key Concepts](#key-concepts-for-interviews)

---

## What Is This?

### Simple Explanation (no biology or ML background needed)

Your immune system makes proteins called **antibodies** — Y-shaped molecules that latch onto
foreign invaders (viruses, bacteria, cancer cells) and neutralise them. The part of the antibody
that actually grabs the target is a tiny loop called **CDR-H3** (think of it as the antibody's
"hand"). Even a single change to one amino acid in that hand can make the grip ten times stronger
or ten times weaker.

Designing a better antibody by hand is like trying to crack a combination lock with millions of
dials — there are more possible sequences than atoms in the observable universe. Pharmaceutical
companies employ entire teams of scientists running wet-lab experiments for years just to find one
good antibody.

**AbBind-GNN automates this search using AI.**

You give it the amino-acid sequence of a target protein (the thing you want the antibody to
attack). The system then:

1. **Generates** thousands of candidate antibody variants, each with slightly different "hand"
   shapes.
2. **Scores** every candidate using a neural network trained on real experimental binding data —
   predicting how tightly each antibody would grip the target.
3. **Simulates** what a wet lab would measure (including realistic experimental noise).
4. **Selects** the most promising candidates intelligently — balancing high predicted binding
   strength against uncertainty ("explore unknowns") and diversity ("don't put all eggs in one
   basket").
5. **Repeats** this cycle over multiple rounds, homing in on the best sequences.

The result: a ranked shortlist of antibody candidates ready to hand off to a real laboratory —
cutting months of experimental guesswork down to seconds of computation.

---

### In-Depth Technical Description

#### Problem Domain

Therapeutic antibody development requires optimising binding affinity (ΔΔG, change in binding
free energy upon mutation) across an astronomically large combinatorial sequence space. CDR-H3
alone can be 5–25 residues, giving ~20^17 possible sequences. Traditional directed evolution
(phage display, yeast display) is low-throughput and expensive. Computational design accelerates
this by learning a surrogate model from existing structural and thermodynamic data and using it to
guide search.

#### Architecture Overview

AbBind-GNN implements a closed-loop **active learning** pipeline inspired by Prescient Design's
AI4DD system. The pipeline has 8 tightly coupled components:

**1. Sequence Embedding — ESM-2 (650M parameters)**
Each residue in the antibody and antigen sequence is mapped to a 1280-dimensional vector using
Meta's ESM-2 protein language model (`esm2_t33_650M_UR50D`). ESM-2 was pre-trained on 250M
UniRef50 sequences via masked language modelling, so each embedding encodes evolutionary,
physicochemical, and structural context without requiring an experimentally solved structure.
A mock embedder (deterministic Gaussian, MD5-seeded per sequence) is provided for demo mode.

**2. Residue-Level Graph Construction**
The antibody heavy chain and antigen are jointly represented as a single heterogeneous graph
(PyTorch Geometric `Data` object):
- **Nodes**: one per residue; features = ESM-2 embedding (1280-dim)
- **Sequential edges** (type 0): connect residue *i* → *i+1* within each chain
- **Spatial edges** (type 1): connect any two residues within 8 Å Cα–Cα distance
- **Interface edges** (type 2): cross-chain pairs within 8 Å — the critical binding interface

CDR regions (H1, H2, H3, L1, L2, L3) are identified via Chothia numbering heuristics and
annotated with a binary mask. CDR-H3 nodes receive a learnable gate boost in the pooling layer.

**3. GNN Interaction Model — GATv2Conv**
A 4-layer Graph Attention Network v2 (`GATv2Conv`, 8 heads, 256 hidden dim) processes the joint
graph. GATv2 uses a dynamic attention mechanism — unlike GATv1, attention coefficients depend on
both source and target node features, preventing rank collapse. Each layer applies:
- Multi-head attention aggregation over neighbours
- Residual connection (projected input added back)
- LayerNorm + ELU activation

After 4 message-passing rounds, a CDR-gated attention pooling layer aggregates all node
representations into a fixed-size graph embedding. CDR nodes are upweighted by a learnable
sigmoid gate (`cdr_gate`). The pooled vector feeds a 3-layer MLP predictor outputting a binding
score in [0, 1] (transformed from ΔΔG via sigmoid: `1 / (1 + exp(ΔΔG / 2))`).

**4. Uncertainty Estimation — Monte Carlo Dropout**
During inference, dropout layers remain **active** (model stays in train mode with `_mc_dropout`
flag). The GNN runs 20 stochastic forward passes per candidate. The mean gives the predicted
score; the standard deviation gives **epistemic uncertainty** — a measure of how confident the
model is. High uncertainty flags under-explored regions of sequence space.

**5. Multi-Objective Scoring**
Each candidate is scored on four axes, all normalised to [0, 1]:
- **Binding** — GNN predicted score (primary objective)
- **Stability** — amino acid stability index (Roseman-like, penalises rare/destabilising residues)
- **Diversity** — Levenshtein distance from existing candidates (promotes sequence diversity)
- **Developability** — charge balance, hydrophobicity fraction, cysteine count (manufacturability proxies)

A **Pareto front** is computed via non-dominated sorting: a candidate is Pareto-optimal if no
other candidate beats it on all four objectives simultaneously. This avoids collapsing the
multi-objective problem into a single weighted sum.

**6. Lab Simulator**
A stochastic oracle mimics wet-lab measurement. For each selected candidate it adds:
- Gaussian noise (σ configurable, default 0.05)
- Systematic positive bias (simulating optimism in early-stage assays)
- Soft compression toward 0.5 (floor/ceiling effects in binding assays)
- Random catastrophic failures (probability configurable, default 1%)

This simulates the realistic feedback a lab would return before the next design iteration.

**7. Active Learning Selection — UCB Acquisition**
Candidates are ranked by Upper Confidence Bound:
```
UCB(x) = score(x) + β · uncertainty(x)
```
β starts at 1.0 and decays 10% per iteration (exploitation increases as the model gains
confidence). A diversity penalty subtracts a term proportional to the minimum Levenshtein
distance to already-selected candidates, preventing the selector from picking near-identical
sequences. Alternative strategies (greedy, Thompson sampling, Expected Improvement) are also
implemented and selectable via config.

**8. Iterative Design Loop**
Each round:
1. `generate` — `mutate_antibody()` applies random/conservative/hotspot CDR mutations to seed
   sequences; CDR-H3 is favoured by `focus_weight` (default 0.7)
2. `predict` — GNN + MC Dropout scores all candidates
3. `score` — multi-objective scorer computes Pareto front
4. `select` — UCB picks top-k candidates for simulated lab measurement
5. `observe` — lab simulator returns noisy scores
6. `update` — seeds for the next iteration = top observed candidates

Results, history, and attention weights are stored in memory and exposed via REST API.

#### Data

Training data is drawn from:
- **SKEMPI 2.0** — ~8,000 experimentally measured ΔΔG values for point mutations at
  protein–protein interfaces; binding score = `1 / (1 + exp(ΔΔG / 2))`
- **SAbDab** — structural antibody database (VH/VL sequences, CDR annotations, antigen partners)
- **Synthetic generator** — Chothia-distributed CDR lengths, realistic framework templates; used
  as fallback when real data is unavailable (`USE_SYNTHETIC=true`)

#### API & Frontend

A **FastAPI** async server exposes four endpoints:
- `POST /design` — runs the full multi-iteration design loop
- `POST /predict` — single-shot binding prediction with attention weights
- `GET /runs` / `GET /runs/{id}/best` — retrieve stored results

CPU-bound GNN inference runs in a `ThreadPoolExecutor` to avoid blocking the async event loop.

The **dashboard** (Plotly.js + Tailwind CSS dark theme, no framework) provides:
- Binding score progression line chart (mean ± std per iteration)
- Pareto scatter plot (binding vs. stability, sized by developability)
- CDR-H3 length distribution histogram
- Per-iteration candidate count bar chart
- Sortable top-candidates table with colour-coded scores

---

## Current Status

✅ **Build complete and production-ready** (as of 2026-04-03)
- 40/40 tests passing
- Server runs on port **8000** (owned by this project — no conflict)
- Two modes: `./start.sh` (instant mock, ~3s) or `./start.sh real` (real ESM-2 650M, ~1.3GB download on first run)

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
