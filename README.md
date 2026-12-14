# Towards Trustworthy Scientific AI: Evaluating the Robustness of XAI Methods (SHAP & LIME) on NASA Exoplanet Data

[![Domain](https://img.shields.io/badge/Domain-Explainable%20AI%20%7C%20Exoplanets-1f6feb)](#overview)
[![Dataset](https://img.shields.io/badge/Dataset-NASA%20Exoplanet%20Archive-d97706)](#dataset)
[![Validation](https://img.shields.io/badge/Validation-5--Fold%20Host--Star%20Grouped-16a34a)](#methodology)
[![License](https://img.shields.io/badge/License-MIT-6b7280)](LICENSE)

> Empirical benchmark of **SHAP** and **LIME** explanation stability on habitability-proxy exoplanet classification using the **NASA Exoplanet Archive** (snapshot: June 20, 2026), separating asymmetric catalogue measurement noise from LIME's intrinsic sampling variance, model complexity, and class imbalance.

**Authors:** Ahmed Abdalnasr Alngeer · Dr. Mahmoud R. Morgan — HICIT, El-Shorouk Academy, Cairo, Egypt

---

## Overview

Post-hoc explanations are routinely used to justify scientific ML predictions, yet their reliability under real observational uncertainties is rarely audited. This repository evaluates **SHAP** (`LinearExplainer`, `TreeExplainer`) and **LIME** (`LimeTabularExplainer`) across **Logistic Regression**, **Random Forest**, and **XGBoost** using **5-fold host-star-grouped splits** (`StratifiedGroupKFold`) to prevent system-level leakage.

### Core Research Question
How robust and stable are SHAP and LIME explanations under varying levels of class imbalance, asymmetric catalogue noise, and nonlinear feature interactions in exoplanet candidate classification?

---

## Key Findings

* **Predictive Performance:** **XGBoost** leads (**0.902 ± 0.019 F1-Macro**, **0.897 ± 0.042 PR-AUC**), followed by **Random Forest** (**0.889 ± 0.022**, **0.868 ± 0.051**), while **Logistic Regression** lags (**0.616 ± 0.016**, **0.282 ± 0.023**), reflecting non-linear separability.
* **SHAP Under Catalogue Noise:** Direction stays highly aligned even at **4×** asymmetric error (**cosine > 0.94** across all models), though top-5 feature membership degrades for tree ensembles (XGBoost `Jaccard@5` from **0.918** at `0.5×` to **0.751** at `4×`).
* **LIME's Intrinsic Variance Dominates:** Changing LIME's random seed alone (42 vs. 101) drops top-5 overlap to **0.300–0.318** for tree models—worse than **4×** catalogue noise—with XGBoost seed-to-seed cosine around **0.352**.
* **Complexity vs. Stability:** Simpler models yield more stable explanations than tree ensembles, so higher predictive accuracy does not guarantee attribution stability.
* **Class Imbalance & Size-Matched Control:** Undersampling to **20%**, **35%**, and **50%** positives hurts performance mainly via **training-set shrinkage**; at equal training size, balanced training raises **PR-AUC**, leaves SHAP stability essentially unchanged, and improves LIME stability modestly.

---

## Dataset & Exploratory Analysis

* **Snapshot & Filtering:** 6,366 confirmed planets (84 columns) from the NASA Exoplanet Archive (June 20, 2026); 10 redundant/non-physical columns dropped, leaving **5,838 labelled planets** (**445 habitable, 7.6%**; rule-based proxy from insolation `[0.25, 2.2] S_⊕` or equilibrium temperature `[180, 310] K`, excluding `pl_insol` and `pl_eqt` from inputs).
* **Perturbed Features:** 14 numeric features perturbed using asymmetric bounds (`*err1`, `*err2`, clipped at `ρ = 0.5`), with fallback to training-set median relative uncertainty when published errors are missing.

| Class Distribution | Missingness by Discovery Method | Feature Collinearity |
| :---: | :---: | :---: |
| ![Class distribution](fig_class%20-%20Copy.png) | ![Missingness heatmap](fig_missing.png) | ![Spearman correlation](fig_corr%20-%20Copy.png) |

---

## Methodology & Experimental Setup

| Component | Configuration |
| :--- | :--- |
| **Splits** | 5-fold `StratifiedGroupKFold` grouped by host star (~4,670 train / ~1,168 test per fold) |
| **Preprocessing** | Median + `StandardScaler` (numeric); most-frequent + One-Hot (categorical, fitted per fold) |
| **Models** | Logistic Regression (`max_iter=1000`, balanced), Random Forest (200 trees, balanced), XGBoost (200 trees, `lr=0.05`, `max_depth=5`, `scale_pos_weight`) |
| **Explainers** | SHAP (`LinearExplainer` / `TreeExplainer`); LIME (`LimeTabularExplainer`, 1,000 samples, seeds `42` & `101`) |
| **Noise Scales** | `0.5×`, `1×`, `2×`, `4×` asymmetric catalogue errors (50 test planets/fold) |
| **Imbalance Ablation** | Undersampling (`20%`, `35%`, `50%`) vs. size-matched `7.6%` controls (3 folds, 40 test planets/fold, `1×` noise) |
| **Metrics** | `F1-Macro`, `PR-AUC`, `Jaccard@5`, `Cosine Similarity`, `Spearman Correlation` |

---

## Results & Visual Evidence

### 1. Predictive Performance (5-Fold Mean ± SD)

| Model | F1-Macro | PR-AUC |
| :--- | :---: | :---: |
| Logistic Regression | 0.616 ± 0.016 | 0.282 ± 0.023 |
| Random Forest | 0.889 ± 0.022 | 0.868 ± 0.051 |
| **XGBoost** | **0.902 ± 0.019** | **0.897 ± 0.042** |

### 2. Robustness to Catalogue Noise vs. Seed Variance

| Noise / Seed Stability | Seed vs. Noise (LIME) |
| :---: | :---: |
| ![Noise stability](fig_noise%20-%20Copy.png) | ![Seed vs noise](fig_seed.png) |

### 3. Class-Imbalance Ablation (XGBoost, 3-Fold Mean)

| Condition | N train | F1-Macro | PR-AUC | SHAP J@5 | LIME J@5 | LIME cos |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Natural (7.6%) | 4,671 | 0.897 | 0.886 | 0.873 | 0.502 | 0.831 |
| Matched (20% scale) | 1,780 | 0.867 | 0.813 | 0.838 | 0.545 | 0.732 |
| Under. 20% | 1,780 | 0.864 | 0.853 | 0.847 | 0.534 | 0.801 |
| Matched (35% scale) | 1,017 | 0.852 | 0.772 | 0.882 | 0.552 | 0.812 |
| Under. 35% | 1,017 | 0.840 | 0.807 | 0.858 | 0.584 | 0.850 |
| Matched (50% scale) | 712 | 0.819 | 0.685 | 0.851 | 0.498 | 0.802 |
| Under. 50% | 712 | 0.789 | 0.768 | 0.881 | 0.563 | 0.904 |

---

## Repository Structure

```text
exoplanet-xai-robustness/
├── NASA.ipynb
├── README.md
├── LICENSE
├── .gitignore
├── fig_class - Copy.png
├── fig_corr - Copy.png
├── fig_missing.png
├── fig_noise - Copy.png
├── fig_seed.png
├── image.png
└── image-2 - Copy.png
```

---

## Quick Start

```bash
git clone [https://github.com/ahmedngar/exoplanet-xai-robustness.git](https://github.com/ahmedngar/exoplanet-xai-robustness.git)
cd exoplanet-xai-robustness
```

1. Place the NASA Exoplanet Archive snapshot in your working directory (respecting archive terms).
2. Open and run `NASA.ipynb` (in Jupyter or Google Colab) to reproduce Tables 3–7 and Figures 1–7.

---

## Limitations & Practical Guidance

* **Proxy Target:** Labels reflect a rule-based habitability proxy rather than confirmed astrobiological habitability.
* **Single-Run LIME Caution:** Prefer **SHAP** when explanations back scientific claims; treat single-run LIME attributions cautiously and report multi-seed agreement when used.
* **Metric Caveat:** Zero-inflated SHAP attributions can inflate Spearman rank correlation via ties, so prioritize `Jaccard@5` and cosine similarity.

---

## Citation

```bibtex
@misc{alngeer2026xai_exoplanets,
  author  = {Alngeer, Ahmed Abdalnasr and Morgan, Mahmoud R.},
  title   = {Towards Trustworthy Scientific AI: Evaluating the Robustness of XAI Methods (SHAP \& LIME) on NASA Exoplanet Data},
  year    = {2026},
  note    = {Manuscript / Preprint}
}
```
