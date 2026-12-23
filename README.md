# TLA — Transformer–Liquid–Adaptive Architecture

**TLA** is a compact, permutation-equivariant neural architecture (**25.30M parameters**, under 800 MB training VRAM) built for **textual Odd-One-Out reasoning** under a strict sub-100M parameter budget.

Instead of relying on standard self-attention alone, TLA combines a compact semantic embedder with two custom reasoning modules built from scratch:
1. **AREM (Adaptive Relational Equilibrium Module):** Computes symmetric pairwise item relations and evaluates **Leave-One-Out (LOO)** group consensus ($G_{-i}$) and coherence ($c_{-i}$) to isolate the item whose removal makes the remaining group cohere.
2. **CfC Liquid Settling Loop:** Runs weight-tied AREM updates through a **Closed-form Continuous-time (CfC)** liquid cell over $K = 3$ iterative ticks, refining item states before scoring.

---

## Key Results

### 1. External Human Benchmark — EMNLP 2018 *Spot the Odd Man Out* (Blind Zero-Shot)
Evaluated strictly **zero-shot** with no category hints on **1,577 real human-authored puzzles** (random chance ≈ 20%):

| Checkpoint | Architecture | Params | Common Test | Proper Test | Crowd Test (1,173) | **Overall (1,577)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `cand_a_difflr` | Group Transformer (Baseline) | 26.34M | 42.2% | 38.2% | 49.0% | **45.9%** |
| `tla_gru_frozen` | AREM + GRU Control (Frozen) | 25.30M | **63.7%** | **45.1%** | 54.0% | **52.8%** |
| `cand_c_difflr` | Static LOO-AREM | 26.04M | 55.9% | 43.1% | 57.5% | **55.0%** |
| `tla_cfc_difflr_ls05` | **TLA-CfC** (`starter_v1`, 10k) | **25.30M** | 55.9% | 44.1% | 59.1% | **56.2%** |
| `tla_cfc_v2_50k` | **TLA-CfC** (`v2_multidomain`, 50k) | **25.30M** | 53.9% | **45.1%** | **62.2%** | **58.5%** *(+12.6)* |

### 2. Phase 1 Controlled Ablations (`starter_v1` — 10k Train / 1k Familiar / 1k Unseen)

| Model | Mode | Trainable / Total | Test Familiar | Test Unseen | Familiar ECE | Unseen ECE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Candidate A (Transformer) | Frozen | 3.62M / 26.34M | 68.60% | 60.40% | 0.1048 | 0.1274 |
| Candidate C (Static AREM) | Frozen | 3.33M / 26.04M | 78.00% | 69.20% | 0.0773 | 0.1339 |
| Control (TLA-GRU) | Frozen | 2.59M / 25.30M | 83.10% | 70.00% | 0.0934 | 0.1945 |
| **Candidate D (TLA-CfC)** | Frozen | **2.59M / 25.30M** | **85.20%** | **71.90%** | **0.0616** | 0.1697 |
| Candidate A (Transformer) | Diff-LR | 26.34M / 26.34M | 82.20% | 71.80% | 0.0750 | 0.1662 |
| Candidate C (Static AREM) | Diff-LR | 26.04M / 26.04M | 87.80% | 75.60% | 0.0605 | 0.1632 |
| Candidate D (TLA-CfC) | Diff-LR | 25.30M / 25.30M | 88.40% | 77.20% | 0.0693 | 0.1695 |
| **Candidate D (TLA-CfC, `ls=0.05`)** | Diff-LR | **25.30M / 25.30M** | **89.10%** | **77.40%** | **0.0258** | **0.1168** |

### 3. Phase 2 Multi-Domain Scaling (`v2_multidomain` — 50k Train) & Robustness
* **Familiar Test (2,000 puzzles):** `93.75%` Top-1 (`89.1%` WordNet, `98.3%` Numeric, `ECE = 0.0463`)
* **Unseen Test (2,000 puzzles):** `71.25%` Top-1 (`81.6%` unseen WordNet; dragged down by held-out `mult7` numeric rule at `22.3%`)
* **Permutation Robustness:** **0.00% flip rate** across all models under repeated random item shuffles
* **Inference Latency:** **0.48 – 0.73 ms / puzzle** on a single NVIDIA T4 GPU

---

## Repository Structure

```text
TLA/
├── notebooks/
│   └── 00_colab_runner.ipynb         # Colab Free T4 + Google Drive workflow
├── src/
│   ├── checkpointing/
│   │   └── manager.py                # Atomic verified save/resume CheckpointManager
│   ├── data/
│   │   ├── schema.py                 # OddOneOutSample schema & JSONL I/O
│   │   ├── dataset.py                # Variable group-size PyTorch Dataset & Collator
│   │   ├── generate_starter.py       # Phase 0/1 dataset generator (10k WordNet + Numeric)
│   │   └── generate_v2.py            # Phase 2 multi-domain + context-switching generator (50k)
│   ├── models/
│   │   ├── baseline.py               # Candidate A: Permutation-equivariant Group Transformer
│   │   ├── arem.py                   # Candidate C: Leave-One-Out AREM
│   │   └── hybrid_tla.py             # Candidate D (TLA-CfC) & Control (TLA-GRU)
│   ├── training/
│   │   └── train.py                  # Resumable FP16 trainer (Frozen / Diff-LR / Masked LS)
│   └── evaluation/
│       ├── metrics.py                # Top-1, Macro F1, Precision/Recall, MCC, ECE
│       ├── benchmark_suite.py        # Curated OOD suite, FlipRate check, Interactive CLI
│       └── eval_emnlp2018.py         # Zero-shot EMNLP 2018 Odd-Man-Out evaluator
└── requirements.txt
```

## Quickstart
### 1. Install Dependencies
`pip install -r requirements.txt`

### 2. Generate the 50k Multi-Domain Dataset
```
python -m src.data.generate_v2 \
    --out-dir data/splits/v2_multidomain \
    --num-train 50000 --num-val 2000 \
    --num-test-familiar 2000 --num-test-unseen 2000
```

### 3. Train TLA-CfC (Resumable FP16)
```
python -m src.training.train \
    --model tla_cfc \
    --data-dir data/splits/v2_multidomain \
    --save-dir checkpoints/tla_cfc_v2_50k \
    --epochs 6 --batch-size 32 --grad-accum 2 \
    --backbone-lr 2e-5 --head-lr 2e-4 \
    --label-smoothing 0.05 --resume
```

### 4. Evaluate Zero-Shot on EMNLP 2018 Odd-Man-Out
```
python -m src.evaluation.eval_emnlp2018 \
    --checkpoints checkpoints/tla_cfc_v2_50k/best.pt \
    --show-samples 10
```

### 5. Interactive Testing
```
python -m src.evaluation.benchmark_suite \
    --checkpoints checkpoints/tla_cfc_v2_50k/best.pt \
    --interactive
```

### Roadmap
- [x] Phase 0: Schema, concept-grouped splits, surface-bias audit, atomic CheckpointManager, Candidate A baseline

- [x] Phase 1: Full metrics suite (F1, MCC, ECE), Leave-One-Out AREM, TLA-CfC vs. TLA-GRU ablation, masked label smoothing

- [x] Phase 2: 50k multi-domain + context-switching dataset, permutation robustness verification, EMNLP 2018 human benchmark (+12.6 pts over baseline)

- [ ] Phase 3: Stronger modern backbone upgrade (bge-small-en-v1.5 / granite-embedding-small-english-r2), standalone predict.py CLI, and multi-seed error bars