# 🧬 AbBind-GNN v3 — Prescient-Style Antibody Design & Binding Platform (Portfolio Edition)

---

# 🎯 1. PROJECT VISION

Build a **portfolio-scale approximation of Roche Prescient Design AI4DD system**, focused on:

- Sequence + Structure modelling
- Antibody–antigen interaction modelling
- Binding prediction
- Iterative design loop (lab-in-the-loop simulation)
- Multi-objective optimization
- Production-ready system design

---

# 🧠 2. CORE IDEA

“Design, evaluate, and iteratively improve antibodies against a target antigen using sequence + structure ML with simulated lab feedback.”

---

# ⚖️ 3. HOW THIS DIFFERS FROM BASIC PROJECTS

This is NOT:
- just a GNN
- just ESM embeddings
- just a binding predictor

This IS:

- Sequence + Structure fusion  
- Interaction-aware modelling  
- Iterative design loop (Prescient-style)  
- Multi-objective optimization  
- Lab-in-the-loop simulation  
- Production-ready API system  

---

# 🏗️ 4. SYSTEM ARCHITECTURE

Target Antigen (PDB / Sequence)
        ↓
Antibody Generator (CDR-focused mutations)
        ↓
Structure Prediction (ESMFold)
        ↓
Graph Construction (Residue-level graph)
        ↓
GNN Interaction Model
        ↓
Multi-objective Scoring
        ↓
Lab Simulator (stochastic feedback)
        ↓
Selection Strategy (Active Learning)
        ↓
Next Iteration

---

# 🧬 5. CORE MODULES

## 5.1 Sequence Generator (Antibody Design)
- Start with known antibody scaffold
- Mutate CDR regions

## 5.2 Structure Prediction
- ESMFold → PDB

## 5.3 Graph Construction
- Nodes: residues
- Edges: <8Å + interface edges
- Features: ESM embeddings

## 5.4 Interaction Graph
- Joint antibody + antigen graph

## 5.5 GNN Model
- GATv2Conv
- Output: binding score

## 5.6 Multi-Objective Scoring
- binding + stability + diversity + developability

## 5.7 Lab Simulator
observed_score = predicted_score + noise

## 5.8 Active Learning
- UCB strategy

## 5.9 Iterative Loop
- generate → predict → score → select → mutate

---

# 📊 6. DATA
- SKEMPI 2.0
- SAbDab
- PDB

---

# 🧠 7. ADVANCED FEATURES
- CDR-H3 focus
- Interface attention
- Mutation sensitivity
- Uncertainty estimation
- Multi-round optimization

---

# 🖥️ 8. PROJECT STRUCTURE
abbind_gnn/
├── data/
├── models/
├── graph/
├── design/
├── simulation/
├── scoring/
├── api/
├── training/
├── configs/
├── notebooks/
├── tests/

---

# 🌐 9. API DESIGN

POST /design
Input:
{
  "antigen_pdb": "...",
  "iterations": 5
}

Output:
{
  "best_sequences": [...],
  "scores": [...],
  "history": [...]
}

---

# 🧾 10. LOGGING & GOVERNANCE
- sequence version
- scores
- mutation history
- decisions

---

# ⚙️ 11. CLAUDE CODE MASTER PROMPT

Build a Python project using FastAPI and PyTorch Geometric with:
- ESM embeddings
- GNN
- interaction graphs
- active learning
- lab simulation

---

# 🧩 12. IMPLEMENTATION TASKS
1. Data + embeddings
2. Graph builder
3. GNN model
4. Binding prediction
5. Design loop
6. Lab simulation
7. Active learning
8. API

---

# ⚠️ 13. LIMITATIONS
- no real wet lab
- simulated feedback
- small dataset

---

# 🚀 14. INTERVIEW POSITIONING
Prescient-style system combining sequence, structure, GNN, and iterative loop.

---

# 🔥 15. BONUS
- budget-aware selection
- explainability
- dashboard
