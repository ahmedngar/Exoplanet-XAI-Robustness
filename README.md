# Towards Trustworthy Scientific AI: Evaluating the Robustness of XAI Methods (SHAP & LIME) on NASA Exoplanet Data

[![Domain](https://img.shields.io/badge/Domain-Explainable%20AI%20%7C%20Exoplanets-blue)](#overview)
[![Dataset](https://img.shields.io/badge/Dataset-NASA%20Exoplanet%20Archive-orange)](#dataset)
[![Validation](https://img.shields.io/badge/Validation-5--Fold%20Host--Star%20Grouped-success)](#methodology)

Empirical evaluation of **SHAP** and **LIME** explanation stability on habitability-proxy exoplanet classification using the **NASA Exoplanet Archive** (snapshot downloaded June 20, 2026), testing sensitivity to asymmetric measurement errors, intrinsic sampling variance (random seeds), model complexity, and training class imbalance[cite: 12, 14].

**Authors:** Ahmed Abdalnasr Alngeer · Dr. Mahmoud R. Morgan (HICIT, El-Shorouk Academy, Cairo, Egypt)[cite: 12, 26]

---

## Overview

Post-hoc explainable AI (XAI) methods are widely used to justify scientific ML predictions, yet their reliability under real observational uncertainties is rarely audited[cite: 12]. This repository benchmarks **SHAP** (`LinearExplainer`, `TreeExplainer`) and **LIME** (`LimeTabularExplainer`) across three classifiers—**Logistic Regression**, **Random Forest**, and **XGBoost**—using **StratifiedGroupKFold** grouped by host star to prevent data leakage[cite: 12, 17, 18].

### Core Research Question
> How robust and stable are SHAP and LIME explanations under varying levels of class imbalance, data noise, and model nonlinearity/complexity in exoplanet candidate classification[cite: 13, 18]?

---

## Key Findings

* **Best Predictive Performance (5-fold CV):** **XGBoost** achieved **0.902 ± 0.019 F1-Macro** and **0.897 ± 0.042 PR-AUC**, closely followed by **Random Forest** (**0.889 ± 0.022** / **0.868 ± 0.051**), while **Logistic Regression** lagged (**0.616 ± 0.016** / **0.282 ± 0.023**), indicating non-linear separability[cite: 20].
* **SHAP vs. Catalogue Noise:** SHAP attribution vectors remained strongly aligned even at **4×** asymmetric catalogue error (**cosine > 0.94** across models), though top-5 feature membership degraded for tree ensembles (e.g., XGBoost Jaccard@5 from **0.92** at 0.5× to **0.75** at 4×)[cite: 12, 20, 21].
* **LIME's Intrinsic Variance Dominates:** Changing LIME's random seed alone (seed 42 vs. 101) dropped top-5 overlap to **Jaccard@5 0.30–0.32** for tree models—worse than 4× catalogue noise (**0.49–0.60**)—with XGBoost seed-to-seed cosine around **0.35**[cite: 12, 19, 22].
* **Model Complexity Trade-off:** Simpler models yielded more stable explanations than tree ensembles, meaning higher accuracy did not guarantee higher attribution stability[cite: 21, 22, 24].
* **Class Imbalance & Size-Matched Control:** Undersampling to **20%**, **35%**, and **50%** positives lowered predictive performance primarily due to **training-set shrinkage** rather than class ratio alone; at matched training sizes, balanced training improved **PR-AUC**, left SHAP stability largely unchanged, and modestly improved LIME stability[cite: 12, 20, 21, 23, 24].

---

## Dataset

* **Source:** NASA Exoplanet Archive (6,366 confirmed planets, 84 columns; snapshot dated **June 20, 2026**)[cite: 14].
* **Labelled Cohort:** **5,838 planets** with valid insolation flux (`[0.25, 2.2] S_⊕`) or equilibrium temperature (`[180, 310] K`) habitability-proxy labels (**445 habitable, 7.6%**)[cite: 14, 15].
* **Feature Set:** 20 model input features across planetary, stellar, system, and discovery-flag groups (with `pl_insol` and `pl_eqt` excluded from inputs to avoid target leakage)[cite: 14, 15].
* **Uncertainty Handling:** 14 numeric features perturbed using asymmetric catalogue bounds (`*err1`, `*err2`, clipped at `ρ = 0.5`), falling back to training-set median relative uncertainty when published errors are missing[cite: 14, 18, 19].

---

## Experimental Setup

| Component | Configuration |
| :--- | :--- |
| **CV Scheme** | 5-fold `StratifiedGroupKFold` grouped by host star (~4,670 train / ~1,168 test per fold)[cite: 16, 17] |
| **Preprocessing** | Median + `StandardScaler` (numeric); most-frequent + One-Hot (categorical, fitted per fold)[cite: 18] |
| **Models** | Logistic Regression (`max_iter=1000`, balanced weights), Random Forest (200 trees, balanced), XGBoost (200 trees, `lr=0.05`, `max_depth=5`, `scale_pos_weight`)[cite: 18] |
| **Explainers** | SHAP (`LinearExplainer` / `TreeExplainer`); LIME (`LimeTabularExplainer`, 1,000 samples, seeds `42` & `101`)[cite: 18, 19] |
| **Noise Scales** | `0.5×`, `1×`, `2×`, `4×` asymmetric catalogue errors (50 test planets/fold)[cite: 18, 20] |
| **Imbalance Ablation** | Undersampling (`20%`, `35%`, `50%`) vs. size-matched `7.6%` controls (3 folds, 40 test planets/fold, `1×` noise)[cite: 20, 21, 23] |
| **Metrics** | `F1-Macro`, `PR-AUC`, `Jaccard@5`, `Cosine Similarity`, `Spearman Correlation`[cite: 18, 19, 20] |

---

## Repository Structure

```text
├── notebooks/          # Training, SHAP/LIME stability, seed separation, and imbalance notebooks
├── src/                # Reusable pipelines, noise injector, and stability metric helpers
├── results/            # CSV outputs (e.g., cv_noise_results.csv, imbalance tables)
├── figures/            # fig_class.png, fig_missing.png, fig_corr.png, fig_noise.png, fig_seed.png
├── paper/              # LaTeX source (main.tex), bibliography, author biographies, and compiled PDF
└── README.md

## Quick Start

```bash
git clone [https://github.com/ahmedngar/exoplanet-xai-robustness.git](https://github.com/ahmedngar/exoplanet-xai-robustness.git)
cd exoplanet-xai-robustness
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

@misc{alngeer2026xai_exoplanets,
  author  = {Alngeer, Ahmed Abdalnasr and Morgan, Mahmoud R.},
  title   = {Towards Trustworthy Scientific AI: Evaluating the Robustness of XAI Methods (SHAP \& LIME) on NASA Exoplanet Data},
  year    = {2026},
  note    = {Manuscript / Preprint}
}


