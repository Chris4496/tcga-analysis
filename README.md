# TCGA Multi-Omics Cancer Survival Prediction

Multi-omics survival analysis pipeline on **The Cancer Genome Atlas (TCGA) Kidney Clear Cell Carcinoma (KIRC)** cohort, developed during a research program at **The Hong Kong Polytechnic University (PolyU)** supervised by Dr. Kin Yau Wong.

For the full research write-up, methodology discussion, and plots, see the blog post: **[Predicting Kidney Cancer Survival with Multi-Omics Data](https://chriskwok.dev/blog/multi-omics-cancer-survival-prediction)**.

## Overview

This repository integrates four molecular data platforms from TCGA-KIRC (via UCSC Xena) with right-censored clinical survival outcomes to evaluate whether combining multi-omics features improves survival prediction over single-platform baselines.

| Omics Platform | Samples | Raw Features |
|---|---|---|
| Copy Number Variation (CNV) | 528 | 24,777 |
| mRNA Expression (RSEM) | 606 | 20,531 |
| microRNA Expression (miRNA) | 311 | 2,049 |
| Protein Expression (RPPA) | 454 | 132 |

## Pipeline & Key Findings

- **Preprocessing (`utils/preprocessing.py`):** Aligns raw omics matrices with clinical survival records, handles right-censored observations, applies KNN imputation (`KNNImputer`), and uses 80:20 train/test splits.
- **Feature Screening (`utils/cox_univariate_screening.py`):** Marginal univariate Cox screening to reduce high-dimensional feature space prior to regularized modeling.
- **Modeling (`utils/coxnet_alpha_selection.py`, `utils/weight_selection.py`):** Evaluates Cox proportional hazards and standard vs. adaptively weighted Elastic Net regularization via cross-validated C-index tuning.
- **Visualization (`utils/graph_plotting_script.py`):** Generates C-index vs. regularization plots, penalty factor plots, top-feature coefficient plots, and Kaplan-Meier survival curves.
- **Results:** Combining mRNA expression and copy number variation achieved a peak **0.739 C-index** (vs. **0.736** for mRNA alone), identifying prognostic markers including **MIG6** and **IGFBP2**; standard unweighted Elastic Net outperformed adaptive group weighting on this cohort.

## Tech Stack

- Python 3.11+, Poetry
- `scikit-learn`, `lifelines`, `pandas`, `numpy`, `matplotlib`

## Local Setup

### Prerequisites
- Python 3.11+
- [Poetry](https://python-poetry.org/docs/#installation)

### Install & Run

```bash
git clone https://github.com/Chris4496/tcga-analysis.git
cd tcga-analysis
poetry install
poetry shell
python main.py
```

> **Note:** Raw TCGA-KIRC data files from [UCSC Xena](https://xenabrowser.net/datapages/) are expected by the raw preprocessing routines in `utils/preprocessing.py`.
