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
- [Key Concepts & Glossary](#key-concepts--glossary)
  - [Data Sources](#data-sources) — PDB, SAbDab, SKEMPI
  - [Embeddings & Structure Prediction](#embeddings--structure-prediction) — ESM-2, ESMFold
  - [Antibody Biology](#antibody-biology) — CDR, VH/VL, ΔΔG, Developability
  - [Machine Learning](#machine-learning) — GNN, GATv2Conv, MC Dropout, UCB, Pareto, R²
  - [Pipeline & System](#pipeline--system) — Design Loop, Active Learning, Surrogate Model, MLflow, SPR, ITC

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
flag). The GNN runs 20 stochastic (intentional randomness) forward passes per candidate (evaluates each candidate 20 times). The mean gives the predicted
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

## Key Concepts & Glossary

---

### Data Sources

**PDB — Protein Data Bank**
The primary global repository of experimentally determined 3D structures of proteins,
antibodies, and protein–protein complexes. Structures are solved by X-ray crystallography,
cryo-EM, or NMR and deposited by research groups worldwide. Each entry is identified by a
4-character PDB ID (e.g., `1IQD`).
AbBind-GNN uses PDB-derived structures as a source of geometric templates, interface
contacts, and residue-level spatial relationships for training and benchmarking.

**SAbDab — Structural Antibody Database**
A curated database built on top of the PDB, containing cleaned, annotated, and standardised
antibody structures. It provides:
- VH/VL sequences (variable heavy and variable light chain)
- CDR definitions under Chothia, IMGT, and Kabat numbering schemes
- Antigen partners and binding interface annotations
- Standardised metadata for computational use

AbBind-GNN uses SAbDab to obtain antibody-specific structural priors, especially for
CDR-H3 length distributions and interface patterns.

**SKEMPI — Structural Kinetic and Energetic Mutant Protein Interactions**
A dataset of ~8,000 experimentally measured changes in binding free energy (ΔΔG) caused
by point mutations at protein–protein interfaces, derived from published biophysical
assays (SPR, ITC, fluorescence). Covers >300 protein complexes.

AbBind-GNN transforms ΔΔG into a normalised binding score using:

```
score = 1 / (1 + exp(ΔΔG / 2))
```

This sigmoid maps ΔΔG=-4 → score≈0.88 (strong binder) and ΔΔG=+4 → score≈0.12
(weak binder), providing thermodynamic supervision for the surrogate model.

---

### Embeddings & Structure Prediction

**ESM-2 — Evolutionary Scale Modeling 2**
A large protein language model (650M parameters, `esm2_t33_650M_UR50D`) pre-trained by
Meta AI on ~250 million UniRef50 protein sequences via masked language modelling — the
protein equivalent of BERT. For each residue, ESM-2 produces a 1280-dimensional embedding
encoding:
- Evolutionary conservation across species
- Biochemical properties (hydrophobicity, charge, size)
- Structural tendencies (helix/sheet propensity)

AbBind-GNN uses ESM-2 embeddings as initial node features for both antibody and antigen
residues. No 3D structure is required.

**ESMFold**
A structure prediction model (also from Meta AI) that uses ESM-2 internals to predict
full 3D coordinates (Cα positions) directly from sequence — similar to AlphaFold2 but
faster. Requires GPU. In AbBind-GNN, ESMFold is available behind the `USE_ESMFOLD=true`
flag; when disabled, spatial graph edges are inferred from ESM-2 embeddings alone.

**Mock Embedder**
A deterministic substitute for ESM-2 used in demo mode (`USE_MOCK_ESM=true`). Produces
Gaussian random vectors seeded by the MD5 hash of the input sequence — same vector for
the same sequence, different for different sequences. Enables instant startup with no
1.3GB model download; pipeline mechanics are identical, only biological meaning differs.

---

### Antibody Biology

**CDR — Complementarity Determining Region**
The six hypervariable loops of an antibody (H1, H2, H3 on the heavy chain; L1, L2, L3
on the light chain) that form the antigen-binding site. CDRs are embedded within more
conserved framework regions (FR1–FR4) that provide structural scaffold.

**CDR-H3**
Heavy chain CDR loop 3 — the most variable CDR in length (5–25 residues) and sequence,
and typically the primary determinant of binding specificity and affinity. It is the main
target for computational and experimental antibody engineering.
AbBind-GNN assigns CDR-H3 a mutation `focus_weight` of 0.7 (70% of mutations target H3)
and upweights H3 nodes in the GNN attention pooling via a learnable `cdr_gate`.

**VH / VL**
Variable Heavy chain / Variable Light chain — the antigen-binding domains of an antibody.
Each contains three CDR loops. Together they form the Fv (fragment variable) region.
AbBind-GNN currently models VH only; VL integration is a planned extension.

**ΔΔG — Change in Binding Free Energy**
The thermodynamic quantity measuring how a mutation changes binding strength:
`ΔΔG = ΔG_mutant − ΔG_wildtype` (units: kcal/mol).
- ΔΔG < 0: mutation strengthens binding (favourable)
- ΔΔG > 0: mutation weakens binding (destabilising)
- Most mutations are destabilising; finding ΔΔG < -1 kcal/mol is considered a significant
  improvement in drug development.

**Developability**
The set of biophysical properties determining whether an antibody candidate can be
manufactured, formulated, stored, and delivered safely. Key factors:
- **Aggregation** (high hydrophobic fraction → instability)
- **Charge** (extreme pI → viscosity/solubility problems)
- **Disulfide bonds** (extra cysteines → scrambling and heterogeneity)
AbBind-GNN scores these as a composite normalised metric in the multi-objective scorer.

**Chothia Numbering**
A residue numbering scheme for antibodies that aligns structurally equivalent positions
across different antibody sequences, enabling consistent CDR boundary definitions
regardless of insertion/deletion variations. AbBind-GNN uses Chothia heuristics to
locate CDR positions when exact subsequence matching fails.

---

### Machine Learning

**GNN — Graph Neural Network**
A class of neural networks that operate directly on graph-structured data by passing
messages between connected nodes. Each node aggregates information from its neighbours
iteratively, building up representations that capture local and global graph structure.
AbBind-GNN uses GNNs because protein interactions are inherently graph-shaped: residues
are nodes, contacts are edges.

**GATv2Conv — Graph Attention Network v2 Convolution**
The specific GNN layer used in AbBind-GNN. Extends GAT (Graph Attention Network) with
*dynamic* attention: the attention coefficient between residues i and j depends on both
their features simultaneously — `a(W·[hi || hj])` — preventing rank collapse seen in
GATv1. Uses multi-head attention (8 heads, 256 hidden dimensions) with residual
connections and LayerNorm.

**MC Dropout — Monte Carlo Dropout**
An uncertainty estimation technique: dropout layers are kept active at inference time
(rather than being turned off as in standard evaluation). Running 20 stochastic forward
passes produces a distribution of predictions. The mean is the point estimate; the
standard deviation is the **epistemic uncertainty** — how confident the model is.
High uncertainty flags sequences the model has not seen enough training examples to
evaluate reliably.

**UCB — Upper Confidence Bound**
An acquisition function from the multi-armed bandit literature used here for active
learning candidate selection:
```
UCB(x) = score(x) + β · uncertainty(x)
```
β controls exploration vs exploitation. High β → favour uncertain candidates (explore);
low β → favour high-score candidates (exploit). β decays 10% per iteration in AbBind-GNN.

**Pareto Front**
The set of candidates where no single other candidate dominates on *all* objectives
simultaneously. A candidate is "dominated" if another exists that scores strictly better
on every axis (binding, stability, diversity, developability). Non-dominated candidates
form the Pareto front. Used instead of a weighted sum to avoid pre-committing to
objective weights before the trade-off landscape is known.

**R² — Coefficient of Determination**
A regression metric measuring what fraction of the variance in the true scores is
explained by the model. R²=1 is perfect; R²=0 means the model does no better than
predicting the mean. Used to evaluate GNN surrogate quality on the SKEMPI holdout set.

**MAE — Mean Absolute Error**
Average absolute difference between predicted and true binding scores. Reported alongside
R² as a human-interpretable error (e.g., "average error of ±0.07 score units").

**MSE — Mean Squared Error**
The training loss function for the GNN: mean of squared differences between predicted and
true binding scores. Penalises large errors more heavily than MAE.

**MLP — Multi-Layer Perceptron**
A standard fully-connected feedforward neural network. In AbBind-GNN, a 3-layer MLP
(with ReLU activations and dropout) takes the pooled graph embedding as input and outputs
the final binding score prediction.

**LayerNorm — Layer Normalisation**
A normalisation technique applied after each GATv2Conv layer. For each node's feature
vector, it subtracts the mean and divides by the standard deviation across the feature
dimension, then applies learnable scale and shift parameters. Unlike BatchNorm (which
normalises across the batch), LayerNorm normalises within each individual sample —
making it well-suited for graphs where the number of nodes varies across examples.
In AbBind-GNN it stabilises training by preventing internal covariate shift across the
4-layer GNN stack.

**ELU — Exponential Linear Unit**
The activation function applied after each GATv2Conv + LayerNorm block. Defined as:
- `ELU(x) = x` if x > 0
- `ELU(x) = α(eˣ − 1)` if x ≤ 0 (α = 1.0 by default)

Unlike ReLU, ELU produces negative outputs for negative inputs rather than clipping to
zero. This means the mean activation is closer to zero, which reduces bias shift and
speeds up learning. The smooth, non-zero gradient for negative inputs also avoids the
"dying ReLU" problem where neurons become permanently inactive.

---

### Pipeline & System

**Lab-in-the-loop**
The pattern of simulating wet-lab measurement feedback within the computational design
cycle. After each iteration, selected candidates are passed to a stochastic oracle
(the lab simulator) that adds realistic noise, systematic bias, soft score compression,
and occasional catastrophic failures to mimic real assay variability. Observed scores
feed back into the next iteration's seed selection.

**Active Learning**
A machine learning paradigm where the model iteratively selects the most informative
examples to label (here: to "test in the lab"). Contrasted with passive learning (random
sampling). In AbBind-GNN, the UCB acquisition function implements active learning —
prioritising candidates that are either predicted to be good *or* highly uncertain.

**Design Loop**
The core iterative cycle: generate → predict → score → select → observe → update.
Each iteration produces a new generation of antibody candidates informed by what was
learned in the previous round. Analogous to directed evolution but guided by a learned
surrogate model rather than random mutagenesis.

**Surrogate Model**
A fast computational approximation (here: the GNN) that stands in for an expensive
measurement (wet-lab binding assay). The surrogate is trained on historical data and used
to pre-screen thousands of candidates at negligible cost before committing to lab testing.

**MLflow**
An open-source platform for tracking machine learning experiments. AbBind-GNN logs
train/val loss, R², and hyperparameters to MLflow per epoch. Available at
http://localhost:5000 when running via Docker.

**API — Application Programming Interface**
The set of HTTP endpoints exposed by the FastAPI server (`POST /design`, `POST /predict`,
`GET /runs`, `GET /health`). Allows programmatic access to the pipeline from any
language or tool.

**SPR — Surface Plasmon Resonance**
A label-free biophysical technique for measuring binding kinetics (kon, koff) and
equilibrium affinity (Kd) between an antibody and antigen. A common source of
experimentally measured ΔΔG values in SKEMPI. The gold standard for validating
computational binding predictions.

**ITC — Isothermal Titration Calorimetry**
A biophysical technique that directly measures the thermodynamics of binding
(ΔH, ΔS, Kd) by detecting heat released or absorbed during complex formation.
Another primary source of experimental ΔΔG values in SKEMPI.
