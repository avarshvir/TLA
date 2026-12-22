# TLA - Transformer + Liquid + Adaptive Architecture

**Research Organisation:** Jaiho Labs
**Researcher Name:** Arshvir  
**Blueprint Version:** v2.0 (Text-First Development)  
**Initial Task:** Textual Odd-One-Out Reasoning  
**Framework & Hardware:** PyTorch · Google Colab Free T4 GPU (FP16) · Google Drive Persistent Storage

TLA is an experimental compact hybrid neural architecture designed to understand relationships between textual concepts, identify group-level patterns, and detect conceptual outliers—without relying on brute-force parameter scaling (strict ceiling: ≤100M parameters, starting in the 10–30M range).

**Example:**
* **Items:** `["Python", "Java", "C++", "HTML"]`  
* **Context (optional):** `"programming languages"`  
* **Predicted Outlier:** `HTML` *(markup language, whereas the others are general-purpose programming languages)*

---

## Core Design Principles

1. **Text-First Scope (v1):** Purely textual and conceptual reasoning (taxonomic, semantic, numerical, logical, and context-dependent). No visual or audio encoders in v1.
2. **Permutation Equivariance:** Models use position-free group layers and a shared per-item scoring head so shuffling item order produces mathematically identical predictions and variable group sizes (3–8 items) work natively.
3. **Zero-Leakage Evaluation:** Datasets are split by concept families and rule categories—not random rows—so unseen-concept generalization is tested honestly.
4. **Surface-Bias Verification:** Every synthetic dataset is audited with a group-relative surface classifier (item length, word count, digit/vowel ratios) to ensure models cannot cheat via formatting artifacts.
5. **Disconnect-Proof Colab Training:** All training runs use atomic local-save → reload-verify → Google Drive sync → pointer-update checkpointing (`CheckpointManager`).

---

## Architecture Candidates & Research Status

| Candidate | Architecture | Purpose | Status |
| :--- | :--- | :--- | :--- |
| **Candidate A** | Pretrained Compact Encoder (`all-MiniLM-L6-v2`) + Group Transformer | Permutation-equivariant attention baseline (26.34M params) | Implemented & Verified |
| **Candidate B** | Transformer + LNN (`LTC` / `CfC`) | Test dynamic iterative state refinement (benchmarked vs. GRU/MLP) | Planned |
| **Candidate C** | Transformer + **AREM** (Adaptive Relational Equilibrium Module) | Leave-one-out pairwise relational consensus ($G_{-i}$) and coherence scoring | Planned |
| **Candidate D** | Complete **TLA Hybrid** (Transformer + AREM + LNN feedback loop) | Full iterative relational equilibrium architecture | Planned |

---

## Repository Structure

```text
TLA/
├── configs/
│   └── base.yaml                  # Paths, T4 FP16 settings, and split defaults
├── notebooks/
│   └── 00_colab_runner.ipynb      # Lightweight Colab T4 GPU launcher
├── src/
│   ├── data/
│   │   ├── schema.py              # Universal OddOneOutSample contract + validation
│   │   ├── generate_starter.py    # WordNet + numeric generator, concept splits, bias check
│   │   └── dataset.py             # Variable-group PyTorch Dataset & Collator
│   ├── models/
│   │   └── baseline.py            # Candidate A: Permutation-equivariant Transformer
│   ├── checkpointing/
│   │   └── manager.py             # Atomic verified checkpoint manager for Colab + Drive
│   ├── training/                  # Resumable FP16 training engine (next)
│   └── evaluation/                # Top-1, Macro F1, MCC, ECE suites (next)
├── requirements.txt               # Dependencies (PyTorch provided by Colab)
├── LICENSE
└── README.md
```

> **Storage Separation:** Code and configs live in this GitHub repository. Large datasets, logs, and `.pt` checkpoints live in Google Drive under `MyDrive/TLA_Research/` and are excluded via `.gitignore`.

---

## Development Workflow

* **Local PC:** Write and edit all `.py` modules and configs, run fast CPU unit tests, and push to GitHub.
* **Google Colab (T4 GPU):** Mount Google Drive, `git pull`, and execute dataset generation, training, and evaluation scripts.

### Local Setup (Windows PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt

# Verify schema
python src\data\schema.py

# Dry-run starter dataset generator + surface-bias check
python -m src.data.generate_starter --out-dir data/starter_dryrun --num-train 500 --num-val 100 --num-test-familiar 100 --num-test-unseen 100
```

### Colab T4 Execution

```python
%cd /content/TLA
!git pull
!pip install -q -r requirements.txt

# Generate 10k starter splits directly to Google Drive
!python -m src.data.generate_starter \
    --out-dir /content/drive/MyDrive/TLA_Research/datasets/splits/starter_v1 \
    --num-train 10000 --num-val 1000 --num-test-familiar 1000 --num-test-unseen 1000

# Verify checkpoint manager & Candidate A on CUDA FP16
!python -m src.checkpointing.manager --test-dir /content/drive/MyDrive/TLA_Research/checkpoints/_selftest
!python -m src.models.baseline
```

---

## Phase 0 Verification Log

* **Starter Dataset (`starter_v1`):** 10,000 train / 1,000 val / 1,000 familiar test / 1,000 unseen-concept test (1,176 seen vs. 293 unseen WordNet categories + held-out numeric rules).
* **Surface-Bias Sanity Check (Unseen Test):** `16.40%` vs. `22.46%` random chance (**PASS**).
* **CheckpointManager:** Verified weights, optimizer, `GradScaler`, and RNG state restoration on Colab T4 + Google Drive (**PASS**).
* **Candidate A Baseline:** `26.34M` params — FP16 forward pass, padding mask, and strict permutation equivariance verified on Tesla T4 (**PASS**).

---

## Next Milestones

1. **Evaluation & Training Engine:** Implement `src/evaluation/metrics.py` (Top-1, Macro F1, ECE) and `src/training/train.py` (FP16 + cosine decay + mid-epoch disconnect/resume test).
2. **Candidate A Benchmark:** Record baseline scores on familiar vs. unseen-concept splits and integrate EMNLP 2018 *Odd-Man-Out* as a real human anchor.
3. **AREM & LNN Research:** Implement Leave-One-Out AREM (`Candidate C`), CfC/LTC iterative settling (`Candidate B` & `D`), and controlled GRU/MLP ablations.
4. **Optimization:** Quantization, pruning, knowledge distillation, and ONNX Runtime export for CPU/GPU inference.

---

## License

See [LICENSE](LICENSE) for full details.