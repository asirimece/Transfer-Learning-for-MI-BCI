# Transfer Learning for Motor Imagery EEG Decoding

This repository contains a complete experimental pipeline for **cross-subject transfer learning in motor imagery (MI) brain–computer interfaces (BCIs)**.  
The project investigates how **subject clustering and few-shot calibration** can improve EEG decoding performance under realistic data-scarce conditions.

The work focuses on **offline generalization**, **cluster-aware model initialization**, and **early-stage personalization**, and served as the **foundational project for a subsequent MSc thesis** on cluster-based transfer learning for MI BCIs.

The codebase is designed as a **reproducible research pipeline**, with clear separation between:
- data handling and preprocessing
- feature extraction and representation learning
- clustering and transfer strategies
- evaluation and statistical analysis


## What’s Included

### Motor Imagery EEG Decoding
- Multi-class motor imagery EEG classification
- Subject-wise and cross-subject evaluation
- Standard MI paradigms (e.g., left vs. right hand imagery)

### Feature Extraction & Representation
- Common Spatial Patterns (CSP)–based feature extraction
- Band-specific processing for MI-relevant frequency ranges
- Feature normalization and dimensionality control

### Transfer Learning Strategies
- Cross-subject transfer without calibration (zero-shot)
- Few-shot subject adaptation
- Cluster-conditioned transfer learning
- Comparison against pooled and subject-specific baselines

### Subject Clustering
- Clustering subjects based on EEG-derived feature representations
- Evaluation of cluster stability and interpretability
- Analysis of when and why clustering benefits transfer performance

### Evaluation & Analysis
- Systematic performance comparison across transfer modes
- Subject-level and group-level analysis
- Statistical evaluation of decoding accuracy under different calibration regimes

## Quickstart

### 1) Create the environment

**Option A – Conda**
```bash
conda env create -f environment.yml
conda activate bci-transfer
```

**Option B – pip**
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2) Run experiments
The main experiment scripts can be executed directly via Python.
Exact experiment configurations (datasets, transfer mode, clustering settings) are defined within the codebase and experiment scripts.
Example:
`python main.py`

(See inline documentation and configuration files for available experiment variants.)

## Repository Structure
```text
.
├── data/
│   └── processed/            # Preprocessed EEG datasets
│
├── features/
│   └── csp/                  # CSP-based feature extraction
│
├── models/
│   └── classifiers/          # MI classifiers and transfer variants
│
├── clustering/
│   └── subject_clustering.py # Subject clustering logic
│
├── evaluation/
│   └── metrics.py            # Accuracy and evaluation utilities
│
├── main.py                   # Main experiment entrypoint
├── environment.yml
├── requirements.txt
└── README.md
```

## Key Takeaways
- Subject clustering can meaningfully improve transfer learning under limited calibration
- Benefits are subject-dependent and not universal
- Few-shot calibration remains critical for robust personalization
- Careful representation choice matters as much as model complexity

## Notes
This repository reflects a research-oriented experimental codebase rather than a production system.
It prioritizes clarity, reproducibility, and controlled evaluation over deployment concerns. 
The project is part of the MSc thesis **[Cluster-Based Transfer Learning for Brain–Computer Interfaces](https://github.com/asirimece/Cluster-Based-Transfer-Learning-for-Brain-Computer-Interfaces.git)**, which contains the finalized experimental framework, evaluations, and thesis artifacts.