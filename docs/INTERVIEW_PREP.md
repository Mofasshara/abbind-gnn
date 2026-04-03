# AbBind-GNN v3 — Interview Preparation Guide

**For: Machine Learning Scientist roles (computational biology / drug discovery)**

All answers are grounded in what is actually built in this project. Do not bluff — every answer
below maps directly to code you can point to.

---

## Table of Contents

- [1. Evaluation & Correctness](#1-evaluation--correctness)
- [2. Model Architecture](#2-model-architecture)
- [3. Uncertainty Estimation](#3-uncertainty-estimation)
- [4. Active Learning](#4-active-learning)
- [5. Multi-Objective Optimization](#5-multi-objective-optimization)
- [6. Data & Training](#6-data--training)
- [7. Biological Domain Knowledge](#7-biological-domain-knowledge)
- [8. System Design & Production](#8-system-design--production)
- [9. Limitations & Future Work](#9-limitations--future-work)
- [10. Comparison to Other Approaches](#10-comparison-to-other-approaches)
- [11. Behavioural / Deep-Dive Questions](#11-behavioural--deep-dive-questions)

---

## 1. Evaluation & Correctness

---

**Q: How do you evaluate whether the output of your system is correct?**

Correctness is evaluated at three levels:

**Level 1 — Surrogate model (GNN):** Evaluated on a held-out SKEMPI 2.0 test set using R²,
MSE, and MAE. The split is stratified by PDB ID — not random — to prevent structure leakage
(a test antibody mutation cannot come from the same crystal structure as a training example).
A random predictor scores R²=0; a perfect predictor scores R²=1. On synthetic data with CPU
training, R²≈0.5–0.7 is realistic. With real SKEMPI + GPU you'd target R²>0.8.

**Level 2 — Pipeline / loop:** The design loop should show monotonic improvement in
`best_observed_score` across iterations. If it doesn't, UCB β is miscalibrated, the mutation
rate is too aggressive, or the diversity penalty is too strong. The dashboard progression chart
makes this immediately visible.

**Level 3 — Unit sanity checks (40 tests):** Every scoring function is tested for direction
and range: negative ΔΔG maps to higher score; proline-rich sequences score lower on stability;
high-cysteine sequences are penalised for developability; Levenshtein distance is exact;
Pareto dominance logic is correct; PDB ID sets are disjoint across splits.

---

**Q: Why R² and not just MSE?**

MSE penalises absolute error, but for candidate ranking what matters is *relative* ordering —
whether a sequence predicted to score 0.8 actually scores higher than one predicted at 0.6.
R² measures explained variance; if R²=0.7 the model explains 70% of the binding score
variance in the holdout set, which directly predicts whether rankings will be preserved.
MAE is reported alongside R² as a human-interpretable absolute error (e.g., "average error
of ±0.07 binding score units").

---

**Q: How do you know the Pareto front is computed correctly?**

Two unit tests in `test_scoring.py`:
1. A candidate that dominates another on all 4 objectives — the dominated candidate must
   not appear in the front.
2. Two candidates that trade off (one high binding/low stability, one low binding/high stability)
   — both must appear in the front. Neither dominates the other.

---

## 2. Model Architecture

---

**Q: Why GATv2Conv over a simpler GCN or GraphSAGE?**

Three reasons specific to this problem:

1. **Dynamic attention** — GATv2 computes attention as `a(W·[hi || hj])` where both source
   and target features are combined before the linear projection. GATv1 computes
   `a(W·hi || W·hj)` — static in the source — which causes rank collapse (all neighbours
   get similar attention). For interface residues, which residue *pairs* matter depends on
   both partners simultaneously, so dynamic attention is critical.

2. **Interpretability** — attention weights can be extracted with `get_attention_weights()` and
   returned via the `/predict` endpoint. This maps directly to which residue contacts the model
   attends to — useful for biologists to validate or for explainability in drug discovery.

3. **Heterogeneous edges** — the graph has three edge types (sequential, spatial, interface).
   GraphSAGE and vanilla GCN treat all edges identically; GATv2 can learn different
   attention patterns per edge type via separate weight matrices.

---

**Q: Why 4 layers? Why not deeper?**

Each GATv2 layer expands the receptive field by 1 hop. With 4 layers, a CDR-H3 residue
can "see" information from antigen residues up to 4 bonds away in the graph — sufficient to
capture the entire local binding interface without over-smoothing. Deeper GNNs suffer from
over-smoothing: all node representations collapse toward the same vector as depth increases.
Residual connections mitigate this but don't eliminate it. 4 layers was chosen empirically;
the config is tunable via `model.num_layers`.

---

**Q: What is the CDR gate and why does it exist?**

After the 4 GATv2 layers, all node representations are pooled into a single graph-level
vector. A naive mean-pool treats all residues equally, but CDR residues (which make direct
contact with the antigen) are far more informative for binding prediction than framework
residues (which provide structural scaffold but don't touch the antigen).

The CDR gate is a learnable sigmoid: `gate = sigmoid(W_cdr · [is_cdr])` applied per node
before pooling. CDR nodes are upweighted; framework nodes are downweighted. The gate is
learned end-to-end — the model discovers how much to boost CDR nodes based on their
contribution to prediction loss.

---

**Q: How do you handle variable-length antibody sequences?**

ESM-2 produces per-residue embeddings of fixed dimension (1280) regardless of sequence
length, so node features are always 1280-dim. The graph has a variable number of nodes
but graph-level pooling (sum of CDR-gated node vectors) always produces a fixed-size
vector before the MLP predictor. PyTorch Geometric's `Batch` object handles variable-size
graphs in a minibatch by concatenating node/edge tensors and tracking graph membership
via `batch` index.

---

**Q: Why ESM-2 and not a learned embedding from scratch?**

Training a protein language model from scratch requires hundreds of millions of sequences
and weeks of GPU time. ESM-2 (650M parameters, pre-trained on 250M UniRef50 sequences)
already encodes evolutionary co-variation, secondary structure propensity, and
physicochemical context in each residue vector. Fine-tuning the GNN on top of frozen ESM-2
embeddings lets the GNN focus on learning *interaction* patterns rather than basic amino
acid properties. This is analogous to using ImageNet-pretrained features for a
downstream vision task.

---

## 3. Uncertainty Estimation

---

**Q: How do you estimate uncertainty and why does it matter here?**

Monte Carlo Dropout: during inference, dropout layers are kept active (model stays in
`train()` mode, controlled by the `_mc_dropout` flag). 20 stochastic forward passes are
run per candidate. The mean across passes is the predicted binding score; the standard
deviation is the epistemic uncertainty.

It matters because the design loop must balance *exploitation* (pick sequences predicted
to be good) vs *exploration* (pick sequences the model is uncertain about — they might
be even better, or reveal new information). Without uncertainty, a greedy strategy would
keep selecting near-identical sequences around the current best, ignoring potentially
superior unexplored regions. UCB formalises this: `score + β·uncertainty`.

---

**Q: What is epistemic vs aleatoric uncertainty? Which are you measuring?**

- **Epistemic** (model) uncertainty: the model doesn't have enough data to be confident.
  Reducible by collecting more training examples. MC Dropout captures this.
- **Aleatoric** (data) uncertainty: inherent noise in the measurement (e.g., experimental
  assay variability). Irreducible. The lab simulator models this via Gaussian noise.

MC Dropout measures epistemic uncertainty only. In a production system you'd also model
aleatoric uncertainty explicitly — e.g., predicting a mean and variance with a
heteroscedastic loss, or using deep ensembles which capture both.

---

**Q: Is 20 forward passes enough for MC Dropout?**

20 passes gives a reasonable estimate for ranking purposes and is computationally cheap.
The standard deviation estimate converges at roughly sqrt(1/T) where T is the number
of passes — so 20 passes gives ~22% error on the std estimate vs the true value.
For production you'd use 50–100 passes and check that the ranking of candidates is stable
across different random seeds. The count is configurable via `model.mc_samples` in the
YAML config.

---

## 4. Active Learning

---

**Q: Explain your active learning strategy.**

UCB (Upper Confidence Bound): `UCB(x) = score(x) + β · uncertainty(x)`

β starts at 1.0 and decays 10% per iteration. Early iterations: high β → model explores
uncertain regions (exploit uncertainty). Later iterations: low β → model exploits known
high-score regions (exploit knowledge). This annealing schedule is the same principle as
epsilon-greedy decay in reinforcement learning.

A diversity penalty is applied after UCB ranking: for each candidate already selected,
any remaining candidate within Levenshtein distance ≤ 3 of a selected one is penalised.
This prevents the selector from choosing 20 nearly identical sequences — a failure mode
called "mode collapse" in generative models.

---

**Q: Why UCB over greedy or pure Thompson sampling?**

- **Greedy** (score only): ignores uncertainty entirely. The model is most confident about
  sequences similar to training data. Greedy selection converges to a local optimum quickly
  and never explores.
- **Thompson sampling**: samples a score from the posterior for each candidate and picks
  the highest. Theoretically elegant but can be noisy when the posterior is poorly
  calibrated early in training.
- **UCB**: explicit, interpretable tradeoff with a single tunable parameter (β). The
  exploration bonus is proportional to uncertainty — the model puts high acquisition value
  exactly where it needs more data. All four strategies are implemented and selectable
  via config; UCB is the default.

---

**Q: What is the exploitation-exploration tradeoff in this context?**

In antibody design: exploitation means designing variants of the best-known sequence
(likely gives modest incremental improvement); exploration means testing structurally
diverse candidates the model has never seen (might be much better, or might fail
completely). UCB with β>0 explicitly values uncertainty, so the loop doesn't get stuck
optimising a single CDR-H3 motif. The β decay schedule gradually shifts from exploration
(early rounds, high β) to exploitation (later rounds, low β) as the model accumulates
observations and becomes more confident.

---

## 5. Multi-Objective Optimization

---

**Q: Why not just optimise for binding affinity alone?**

Three practical reasons from drug development:

1. **Stability** — a sequence with great binding but poor thermal stability will aggregate
   during manufacturing or storage. Optimising binding alone produces unstable candidates.
2. **Developability** — high charge (poor solubility), high hydrophobicity (aggregation),
   too many cysteines (disulfide scrambling) are all reasons a candidate fails in the
   clinic even with excellent binding. Penalising these early saves expensive late-stage
   failures.
3. **Diversity** — if all top candidates are nearly identical CDR-H3 sequences, one
   mutation in the antigen (immune evasion, viral escape) could knock out the entire
   portfolio. Maintaining a diverse set hedges against this.

---

**Q: Explain Pareto front and why it's better than a weighted sum.**

A Pareto front is the set of candidates where no single other candidate is better on
*all* objectives simultaneously. A candidate is "dominated" if another exists that beats
it on every axis — dominated candidates are discarded; the rest form the front.

**Why not weighted sum:** to use `w1·binding + w2·stability + ...` you must specify the
relative importance of objectives before you know the trade-off landscape. In early
drug discovery this is unknown. Different project teams might weight binding vs
developability differently. The Pareto front preserves *all* non-dominated solutions
and lets a human (or a downstream decision rule) choose based on explicit trade-off
preferences. It separates the optimisation problem from the decision problem.

---

**Q: What are your four objectives and how is each computed?**

1. **Binding** — GNN predicted score + uncertainty penalty: `binding_score(pred, uncertainty)`
   → `pred * (1 - 0.1 * uncertainty)`. Higher = better binding.
2. **Stability** — Roseman-like amino acid stability index. Each residue gets a score
   from an empirical table (e.g., Cys, Pro penalised; Ala, Gly favoured). Mean over
   sequence, normalised to [0,1].
3. **Diversity** — `min(Levenshtein(candidate, p) for p in existing_pool) / max_len`.
   Measures how novel the candidate is relative to the current pool. A candidate
   identical to an existing one scores 0.0; one with no similar neighbours scores 1.0.
4. **Developability** — composite of: charge balance (|net charge| penalised), hydrophobic
   fraction (>30% penalised), cysteine count (>2 penalised). Normalised to [0,1].

---

## 6. Data & Training

---

**Q: What training data does the GNN use?**

SKEMPI 2.0: ~8,000 experimentally measured ΔΔG values for point mutations at
protein–protein interfaces. ΔΔG is the change in binding free energy upon mutation
(negative = tighter binding). Converted to a [0,1] binding score via
`1 / (1 + exp(ΔΔG / 2))` — a monotone sigmoid that maps ΔΔG=-4 → score≈0.88 and
ΔΔG=+4 → score≈0.12.

SAbDab provides antibody heavy/light chain sequences and CDR annotations. For
sequences without experimental ΔΔG, a synthetic generator creates training examples
with Chothia-distributed CDR lengths and realistic framework templates.

---

**Q: Why split by PDB ID rather than randomly?**

Random splits would put mutations from the same crystal structure (same antibody-antigen
pair) in both train and test. The GNN would learn to recognise that structure and memorise
its binding score — inflating test R² without actually generalising to new targets.
Splitting by PDB ID ensures the model is evaluated on antigen-antibody pairs it has
never seen, which is the actual deployment scenario. This is the protein equivalent of
"patient-level" splits in clinical ML.

---

**Q: How does the synthetic data generator work and when is it used?**

When `USE_SYNTHETIC=true`, the system generates random antibody sequences using:
- Fixed VH framework templates (FR1–FR4)
- CDR-H1, H2 from Chothia-length distributions (H1: 5–7aa, H2: 9–12aa)
- CDR-H3 from realistic distribution (5–17aa, Chothia)
- Paired with random antigen sequences of 80–200aa

Binding scores are assigned via a simple physicochemical scoring function (charge
complementarity + hydrophobic patch matching) to produce a non-degenerate distribution.
Synthetic data is used for fast demos, CI tests, and initial pipeline validation — not
for production predictions.

---

**Q: What is the training loop and how is overfitting prevented?**

`AbBindTrainer.fit()` runs for `max_epochs` (default 50) with early stopping
(patience=10 — stop if val loss doesn't improve for 10 consecutive epochs). Dropout
(rate 0.1–0.2) is applied in the GNN and MLP. The best checkpoint (lowest val loss)
is saved and loaded for inference — not the final epoch weights. MLflow logs
train/val loss and val R² per epoch so training curves can be inspected.

---

## 7. Biological Domain Knowledge

---

**Q: What is CDR-H3 and why is it the focus?**

CDR = Complementarity Determining Region. The six CDR loops (H1, H2, H3, L1, L2, L3)
form the antigen-binding site of an antibody. CDR-H3 is the most important:
- It is the most variable in length (5–25 residues) and sequence
- It typically makes the most contacts with the antigen
- It contributes the most to binding specificity and affinity
- It is the primary target in therapeutic antibody engineering

CDR-H3 receives a focus weight of 0.7 in the mutation operator (70% of mutations are
applied to H3 vs 30% distributed across H1, H2, L1, L2, L3).

---

**Q: What is ΔΔG and how does it relate to binding affinity?**

ΔG is the binding free energy of a protein complex (negative = spontaneous binding).
ΔΔG = ΔG_mutant - ΔG_wildtype is the *change* in binding free energy upon mutation.
- ΔΔG < 0: mutation strengthens binding (favourable)
- ΔΔG > 0: mutation weakens binding (destabilising)

In practice, most mutations are destabilising (ΔΔG > 0). Finding CDR mutations with
ΔΔG < -1 kcal/mol is considered a significant improvement. SKEMPI 2.0 provides
experimentally measured ΔΔG values from ITC, SPR, and other biophysical assays.

---

**Q: What does "developability" mean in antibody drug development?**

Developability is the set of biophysical properties that determine whether an antibody
can be manufactured, formulated, stored, and delivered safely. Key issues:
- **Aggregation**: hydrophobic patches cause aggregation during manufacturing — penalised
  by high hydrophobic fraction in the scoring function
- **Charge**: extreme pI (isoelectric point) causes viscosity problems at high
  concentration — penalised by large |net charge|
- **Disulfide bonds**: extra cysteines (beyond the conserved VH/VL pair) cause
  disulfide scrambling and heterogeneity — penalised by cysteine count > 2
- **Solubility**: related to above factors

Early-stage developability filtering cuts down candidates that would fail in Phase 1
manufacturing before expensive wet-lab validation.

---

**Q: Why simulate a wet lab? Why not just use the GNN score directly?**

Two reasons:

1. **Model calibration**: the GNN predicts a score based on sequence features, but
   experimental assays (SPR, ITC, ELISA) have systematic biases — optimistic early
   readouts, compression at extreme values, occasional complete failures. The lab
   simulator (Gaussian noise + positive bias + soft compression + failure rate) models
   this mismatch. The active learning loop is trained to handle noisy observed scores,
   not perfect GNN scores.

2. **Realistic pipeline**: in a real deployment, after the GNN selects candidates, a
   wet lab team would test them and return Kd values. Those values feed back into the
   next iteration. The simulator closes this loop computationally so the full pipeline
   can be tested end-to-end without actual lab infrastructure.

---

## 8. System Design & Production

---

**Q: Why FastAPI? Why async?**

GNN inference is CPU-bound (no GPU in this deployment). If a `/design` request ran
synchronously in the event loop, it would block all other requests (health checks,
concurrent `/predict` calls) for the 10–30 seconds the design loop takes.
`ThreadPoolExecutor` offloads the CPU-bound work to a worker thread, freeing the async
event loop to handle other requests concurrently. FastAPI's async route handlers +
`loop.run_in_executor()` is the standard pattern for this.

---

**Q: How would you scale this to handle 100 concurrent design requests?**

Current architecture is single-server, in-memory run store. To scale:
1. **Async task queue**: move design loop to Celery + Redis. `POST /design` returns a
   `run_id` immediately (202 Accepted); client polls `GET /runs/{run_id}` for status.
2. **Worker pool**: multiple Celery workers each running GNN inference, scaled
   horizontally on a CPU cluster (or GPU workers for throughput).
3. **Persistent storage**: replace in-memory `_run_store` dict with PostgreSQL or
   a document store (MongoDB) so runs survive restarts.
4. **Model serving**: extract GNN inference to a dedicated TorchServe or Triton instance.
   The API orchestrator calls it via gRPC — separates model versioning from API versioning.

---

**Q: How is the model versioned and deployed?**

Checkpoints are saved to `models/checkpoints/best_model.pt` with metadata (epoch,
val_loss, config hash) embedded in the file via `torch.save()`. MLflow tracks
hyperparameters and metrics for each training run with a unique `run_id`. In a production
setting you'd add a model registry (MLflow Model Registry or Weights & Biases) that
enforces a staging → production promotion workflow with rollback capability.

---

**Q: What's in the Docker setup?**

`docker-compose.yml` starts two services:
- **api**: Python 3.11 slim image, installs CPU PyTorch + all dependencies, runs uvicorn
  on port 8000. `USE_SYNTHETIC=true` by default so no data download needed.
- **mlflow**: official MLflow image on port 5000 with a local SQLite tracking store.

The services communicate via Docker network; MLflow URI is injected as an env var.
Volumes mount `models/` and `data/` so checkpoints and datasets persist across
container restarts.

---

## 9. Limitations & Future Work

---

**Q: What are the main limitations of this system?**

Be honest — interviewers at ML companies value intellectual honesty over overselling.

1. **No structure prediction**: ESMFold is behind a flag and requires GPU. Without 3D
   coordinates, the "spatial" graph edges are absent — the graph is built from sequence
   only, using approximate Cα distances estimated from ESM-2 embeddings. Real binding
   affinity is determined by 3D contacts, so this is a meaningful limitation.

2. **Simulated lab feedback**: the lab simulator is a parameterised noise model, not a
   real assay. The noise parameters (σ, bias, failure rate) are guesses. A real system
   would be calibrated against historical assay data from the specific lab.

3. **No generalisation to new antigen classes**: SKEMPI 2.0 is dominated by a few
   well-studied antigen families (lysozyme, barnase, etc.). The GNN may not generalise
   well to a novel antigen with no close SKEMPI relatives.

4. **No light chain modelling**: only the heavy chain is used. In reality VL CDRs
   (L1, L2, L3) also contribute to binding. Full VH+VL modelling requires paired
   sequence data (available in OAS — Observed Antibody Space).

5. **Surrogate model drift**: as the design loop generates sequences far from the
   training distribution, the GNN's predictions become unreliable. A real system would
   retrain the surrogate periodically on observed data (online learning).

---

**Q: What would you add if you had 3 more months?**

1. **ESMFold integration** (GPU server): real 3D structure prediction enables true
   spatial edges and structure-based scoring (Rosetta ΔΔG calculations).
2. **Paired VH/VL modelling**: use OAS paired sequences to train on full antibody context.
3. **Online surrogate retraining**: after each lab round, fine-tune the GNN on observed
   data. This is the true "Bayesian optimisation" regime — the surrogate improves as the
   loop runs.
4. **Prospective validation**: take a known strong binder from SAbDab, run the design loop
   starting from a random initialisation, and check whether the known binder (or a close
   variant) is recovered in the top-k.
5. **Epitope-constrained design**: constrain mutations to residues that contact a
   specific epitope region, using interface mask from ESMFold output.

---

## 10. Comparison to Other Approaches

---

**Q: How does this compare to RFdiffusion or ProteinMPNN?**

| | AbBind-GNN | RFdiffusion | ProteinMPNN |
|---|---|---|---|
| **Task** | Binding affinity optimisation | De novo protein backbone generation | Sequence design given backbone |
| **Input** | Sequence only | 3D backbone | 3D backbone |
| **Output** | Binding score + candidates | Full protein structure | Sequence for given structure |
| **Loop** | Active learning iteration | Single-shot generation | Single-shot sequence design |
| **GPU** | CPU-capable | GPU required | GPU preferred |
| **Interpretable** | Attention weights | Low | Low |

AbBind-GNN is complementary: RFdiffusion would generate a new antibody backbone;
ProteinMPNN would design a sequence for it; AbBind-GNN would then iteratively
optimise the CDR regions and predict binding scores without needing to re-run
structure prediction at every step.

---

**Q: How does this compare to AlphaFold-Multimer for binding prediction?**

AlphaFold-Multimer predicts the 3D structure of a protein complex and can indirectly
indicate binding (interface quality, pLDDT scores). It does not directly predict ΔΔG
or rank mutations. Running AlphaFold-Multimer for thousands of candidates per iteration
is computationally infeasible (~minutes per structure). AbBind-GNN runs in milliseconds
per candidate after the initial embedding step — making it suitable for the inner loop
of an active learning optimisation. In practice, the two are used at different stages:
AlphaFold-Multimer validates a shortlist of ~10 final candidates; AbBind-GNN screens
thousands.

---

**Q: What is the difference between this and a standard Bayesian optimisation (BO) approach?**

Standard BO uses a Gaussian Process (GP) as the surrogate model. GPs have exact
uncertainty quantification but scale as O(n³) with training set size — infeasible beyond
a few thousand points, and they don't naturally handle variable-length sequences.

AbBind-GNN replaces the GP with a neural surrogate (GNN), which:
- Scales linearly with data size (mini-batch SGD)
- Handles variable-length sequences natively via graph representation
- Leverages pre-trained protein language model features
- Uses MC Dropout as an approximate Bayesian posterior

The acquisition function (UCB) and the iterative loop structure are identical to BO.
This is sometimes called "neural Bayesian optimisation" or "deep BO".

---

## 11. Behavioural / Deep-Dive Questions

---

**Q: Walk me through a single iteration of your design loop.**

*Step 1 — Generate:* `mutate_antibody()` takes the current seed sequences (top candidates
from the previous round). For each seed, it randomly selects 1–3 CDR positions weighted
toward CDR-H3 (70% probability) and substitutes each with a random amino acid (or
conservative substitute from a physicochemical similarity table). This produces
`candidates_per_iter` new sequences.

*Step 2 — Predict:* Each candidate is embedded with ESM-2 (1280-dim per residue), the
joint Ab+Ag graph is built, and the GNN runs 20 forward passes with MC Dropout. Output:
`binding_score` (mean) and `uncertainty` (std).

*Step 3 — Score:* The multi-objective scorer computes binding, stability, diversity, and
developability for each candidate. A Pareto front is computed; Pareto-optimal candidates
are flagged.

*Step 4 — Select:* UCB ranks all candidates by `score + β·uncertainty`. The diversity
penalty removes near-duplicates. Top-k candidates are selected for lab observation.

*Step 5 — Observe:* The lab simulator adds Gaussian noise, systematic bias, and
occasional failures to each selected candidate's predicted score. This returns a
`DesignCandidate` with `observed_score` set.

*Step 6 — Update:* The top observed candidates become seeds for the next iteration.
`best_observed_score` is updated. History is appended and returned in the API response.

---

**Q: How would you debug a run where the binding scores don't improve across iterations?**

Systematic checklist:
1. **Check mutation rate**: if `mutation_rate=1.0`, every residue changes every round
   — effectively random search with no exploitation. Reduce to 0.1–0.3.
2. **Check UCB β**: if β=0, strategy is purely greedy — it may be stuck in a local
   optimum. Increase β or switch to Thompson sampling.
3. **Check diversity penalty**: if penalty is too aggressive, all high-scoring candidates
   are penalised away. Temporarily disable it (`diversity_weight=0`) and see if scores
   improve.
4. **Check lab simulator noise**: if σ is very large, observed scores are dominated by
   noise and the UCB ranking becomes meaningless. Reduce σ or increase `top_k`.
5. **Check GNN predictions**: are predicted scores all clustering near 0.5? The model
   might not have learned — check val R² from training. If R²<0.2, the model is not
   informative and the loop can't do better than random.
6. **Check seed initialisation**: if seeds are already near-optimal, there is no room
   to improve. Try initialising with lower-quality random seeds to test improvement
   capacity.

---

**Q: If a senior scientist says "your scores look unrealistically high, I don't trust them" — what do you do?**

First, agree that the scores are not experimental Kd values — they are a surrogate model
output on a [0,1] scale derived from SKEMPI ΔΔG via a sigmoid transform. A score of 0.8
means "predicted to be as good as or better than 80% of the SKEMPI training set mutations
at their respective interfaces" — not that it binds with 0.8 nM affinity.

Second, offer concrete validation steps:
1. Run the model on held-out SKEMPI entries with known ΔΔG and show Pearson correlation.
2. Take a known strong binder from SAbDab as a positive control — the model should rank
   it highly.
3. Take a sequence where a single mutation is known experimentally to abolish binding
   — the model should score it low.
4. Acknowledge that scores from sequences far outside the training distribution (novel
   CDR-H3 lengths, unusual amino acid compositions) are less reliable — the uncertainty
   estimate from MC Dropout should be higher for these.

---

**Q: What would you monitor in production if this were deployed at a pharma company?**

1. **Prediction distribution drift**: if the mean/std of binding scores shifts over time
   (e.g., as the model is queried with increasingly out-of-distribution sequences), the
   surrogate may be extrapolating. Monitor with a KL divergence alert.
2. **Uncertainty calibration**: periodically compare predicted uncertainty to actual
   observed error on lab readouts. If MC Dropout std is 0.02 but actual error is 0.15,
   the model is overconfident — recalibrate.
3. **Loop efficiency**: fraction of selected candidates that actually improve on the
   current best (hit rate). If hit rate drops below ~20%, the exploration/exploitation
   balance needs retuning.
4. **API latency**: GNN inference time per candidate scales with sequence length. Monitor
   p95 latency; set alerts if sequences are too long (>500 residues).
5. **Lab simulator alignment**: as real lab data accumulates, compare simulated noise
   parameters to real assay noise. Recalibrate σ and bias terms.
