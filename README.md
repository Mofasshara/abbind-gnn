# AbBind-GNN v3

**Prescient-style antibody design & binding prediction platform**

A portfolio-scale system combining sequence embeddings, graph neural networks, and iterative active learning to design and evaluate antibody candidates against target antigens — inspired by Roche Prescient Design's AI4DD architecture.

---

## System Architecture

```
Target Antigen (PDB / Sequence)
        ↓
Antibody Generator (CDR-focused mutations)
        ↓
ESM-2 Embeddings  [ESMFold stub available via USE_ESMFOLD=true]
        ↓
Graph Construction (residue-level graph, <8Å + interface edges)
        ↓
GNN Interaction Model (GATv2Conv, joint Ab+Ag graph)
        ↓
Multi-Objective Scoring (binding · stability · diversity · developability)
        ↓
Lab Simulator (stochastic feedback)
        ↓
Active Learning Selection (UCB, budget-aware)
        ↓
Next Iteration
```

---

## Features

- **Sequence + Structure fusion** via ESM-2 (650M) embeddings
- **Interaction-aware GNN** — joint antibody + antigen residue graph
- **CDR-H3-focused** mutation generation
- **Uncertainty estimation** via MC Dropout (20 forward passes)
- **Interface attention visualization** — per-residue importance maps
- **Multi-objective Pareto optimization** — binding, stability, diversity, developability
- **Lab-in-the-loop simulation** — stochastic observed scores
- **UCB active learning** — balances exploration vs. exploitation
- **FastAPI REST API** — POST /design endpoint
- **Docker-ready** deployment
- **Frontend dashboard** — design run visualization

---

## Quick Start

```bash
# Install
pip install -e ".[dev,notebook]"

# Run with synthetic data (no downloads needed)
USE_SYNTHETIC=true python -m abbind_gnn.design.loop

# Start API
abbind-api

# Or with Docker
docker-compose up
```

---

## Data Sources

| Dataset | Purpose |
|---------|---------|
| SKEMPI 2.0 | ΔΔG binding affinity on mutations |
| SAbDab | Antibody structural database |
| PDB | Protein structures |

```bash
# Download real data
python scripts/download_data.py
```

---

## Project Structure

```
abbind_gnn/
├── abbind_gnn/
│   ├── config.py           # Config loader (YAML + env overrides)
│   ├── types.py            # Shared dataclasses
│   ├── exceptions.py       # Domain exceptions
│   ├── data/               # Data loading + preprocessing
│   ├── graph/              # Graph construction
│   ├── models/             # GNN model
│   ├── design/             # Antibody generator + design loop
│   ├── simulation/         # Lab simulator
│   ├── scoring/            # Multi-objective scoring
│   ├── api/                # FastAPI application
│   └── training/           # Training pipeline
├── configs/
│   └── default.yaml
├── data/
│   ├── raw/
│   ├── processed/
│   └── synthetic/
├── scripts/                # Data download + utility scripts
├── notebooks/              # Demo notebooks
├── tests/
├── dashboard/              # Frontend
├── Dockerfile
└── docker-compose.yml
```

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `USE_ESMFOLD` | `false` | Enable full ESMFold structure prediction |
| `USE_SYNTHETIC` | `false` | Use synthetic data instead of real datasets |

---

## Interview Notes

This system demonstrates:
1. **Production ML system design** — modular, config-driven, API-first
2. **Domain expertise** — CDR regions, ΔΔG, Kd, interface residues
3. **Advanced ML** — GNN, uncertainty quantification, active learning
4. **Iterative design thinking** — Prescient-style lab-in-the-loop
5. **Scalability** — Docker, async API, MLflow tracking
