# Towards Trustworthy Scientific AI: Evaluating the Robustness of XAI Methods (SHAP & LIME) on NASA Exoplanet Data

[![Domain](https://img.shields.io/badge/Domain-Explainable%20AI%20%7C%20Exoplanets-1f6feb)](#1-overview--research-gap)
[![Dataset](https://img.shields.io/badge/Dataset-NASA%20Exoplanet%20Archive-d97706)](#3-dataset--exploratory-analysis)
[![Validation](https://img.shields.io/badge/Validation-5--Fold%20Host--Star%20Grouped-16a34a)](#4-methodology-formulations--experimental-setup)
[![License](https://img.shields.io/badge/License-MIT-6b7280)](LICENSE)

> **Empirical benchmark of SHAP and LIME explanation stability on habitability-proxy exoplanet classification using the NASA Exoplanet Archive (snapshot: June 20, 2026).** Separates asymmetric catalogue measurement noise from LIME's intrinsic sampling variance, model complexity, and class imbalance.

**Authors:**  
* **Ahmed Abdalnasr Alngeer** — Business Information Systems (Fourth Year), HICIT, El-Shorouk Academy, Cairo, Egypt (`ahmedalngar797@gmail.com`)  
* **Dr. Mahmoud Rehan Morgan** — Department of Computer Science, HICIT, El-Shorouk Academy, Cairo, Egypt (`dr.mahmoud.rehan@sha.edu.eg`)

---

## Table of Contents
1. [Overview & Research Gap](#1-overview--research-gap)
2. [Key Findings at a Glance](#2-key-findings-at-a-glance)
3. [Dataset & Exploratory Analysis](#3-dataset--exploratory-analysis)
4. [Methodology, Formulations & Experimental Setup](#4-methodology-formulations--experimental-setup)
5. [Results & Visual Evidence](#5-results--visual-evidence)
6. [Discussion & Practical Implications](#6-discussion--practical-implications)
7. [Limitations & Future Work](#7-limitations--future-work)
8. [Repository Structure & Quick Start](#8-repository-structure--quick-start)
9. [Citation](#9-citation)

---

## 1. Overview & Research Gap

Machine-learning models achieve strong predictive accuracy on astronomical catalogues, yet post-hoc explanation methods such as **SHAP** (Shapley values) and **LIME** (local weighted linear surrogates) are frequently used to justify scientific conclusions without auditing whether the explanations themselves are reliable. If a feature ranking shifts under realistic measurement perturbations or random re-sampling, it offers weak evidence about the underlying astrophysics.

Exoplanet catalogues present a demanding stress test for explanation trust:
* **Asymmetric uncertainties:** Published measurements carry directional error bounds (`*err1`, `*err2`) rather than symmetric Gaussian noise.
* **Structured missingness:** Missing values follow discovery physics (e.g., transit and radial velocity are far more complete than microlensing or imaging).
* **Physical coupling & collinearity:** Orbital period and semi-major axis (Kepler's third law), stellar mass/radius/temperature, and apparent magnitudes are strongly coupled, allowing related features to swap ranks under minor perturbations.
* **Severe class imbalance:** Only **7.6%** of labelled planets fall into the habitable proxy class, making raw accuracy misleading.

### Core Contributions
1. Benchmarks **SHAP** and **LIME** stability under input noise calibrated to **asymmetric catalogue measurement errors** (`0.5×` to `4×`) rather than generic synthetic noise.
2. Separates LIME's **input-noise sensitivity** from its **internal sampling randomness** by comparing seed changes (`42` vs. `101`) against perturbed inputs.
3. Compares three model families of increasing complexity (**Logistic Regression**, **Random Forest**, **XGBoost**) and multiple positive-class training ratios with a **size-matched control** to isolate class-ratio effects from training-set size.

---

## 2. Key Findings at a Glance

* **Predictive Performance:** **XGBoost** achieves the highest discrimination (**0.902 ± 0.019 F1-Macro**, **0.897 ± 0.042 PR-AUC**), closely followed by **Random Forest** (**0.889 ± 0.022**, **0.868 ± 0.051**). **Logistic Regression** underperforms (**0.616 ± 0.016**, **0.282 ± 0.023**), confirming non-linear decision boundaries.
* **SHAP Under Catalogue Noise:** Vector direction stays highly consistent even at **4×** asymmetric error (**cosine ≥ 0.949** across all models), though top-5 feature membership degrades for tree ensembles (XGBoost `Jaccard@5` drops from **0.918** at `0.5×` to **0.751** at `4×`).
* **LIME's Intrinsic Variance Dominates:** Changing LIME's random seed alone lowers top-5 overlap to **0.300–0.318** for tree models—worse than **4×** catalogue noise (`0.487–0.604`)—with XGBoost seed-to-seed cosine at **0.352**.
* **Complexity vs. Stability:** Simpler models produce more stable explanations than tree ensembles; higher predictive accuracy does **not** guarantee explanation stability.
* **Class Imbalance & Size-Matched Control:** Undersampling to **20%**, **35%**, and **50%** positives lowers performance mainly due to **training-set shrinkage**. At equal training size, balanced training improves **PR-AUC**, leaves SHAP stability largely unchanged, and modestly improves LIME stability.

---

## 3. Dataset & Exploratory Analysis

* **Source & Cleaning:** Snapshot from the **NASA Exoplanet Archive** (downloaded **June 20, 2026**), containing **6,366 confirmed planets** and **84 columns**. Ten redundant or non-physical columns were removed (sky coordinates, duplicate Jupiter-unit radius/mass, discovery metadata, sparse text columns). The 36 uncertainty columns (`*err1`, `*err2`) and 14 limit flags (`*lim`) were reserved exclusively for noise calibration.
* **Habitability Proxy Target:** Planets are labelled habitable if insolation flux lies in $[0.25, 2.2]\,S_{\oplus}$ or equilibrium temperature lies in $[180, 310]\,\text{K}$. Dropping **528** unlabelled planets leaves **5,838 planets** (**445 habitable / 7.6%**, **5,393 non-habitable / 92.4%**). Both `pl_insol` and `pl_eqt` are excluded from model inputs to prevent target leakage.
* **Data Nuances:** Derived masses (`pl_bmasse` estimated via mass–radius relations or $M \sin i$), **46** imaged planets with zero-rounded `pl_insol`, **58** controversial-flag planets retained as features, and incomplete published error bounds (e.g., ~70% missing eccentricity, ~51% missing mass; imputed using training-set median relative error).

### Figure 1: Class Distribution (5,838 Labelled Planets)
<img src="fig_class%20-%20Copy.png" alt="Class distribution" width="75%">

### Figure 2: Missingness by Discovery Method (All 6,366 Planets)
<img src="fig_missing.png" alt="Missingness heatmap" width="95%">

### Figure 3: Spearman Feature Correlation Matrix
<img src="fig_corr%20-%20Copy.png" alt="Spearman correlation" width="85%">

---

## 4. Methodology, Formulations & Experimental Setup

### 4.1 Splits, Preprocessing & Class Weighting
* **Leakage-Safe Splits:** **5-fold `StratifiedGroupKFold`** grouped by **host star** (~4,670 train / ~1,168 test planets per fold) so planets from the same system never span train and test sets.
* **Preprocessing (Fitted Per Fold Only):** Median imputation + `StandardScaler` for numeric features; most-frequent imputation + One-Hot encoding for categorical features (20 input features across planet, host-star, system, and discovery-method groups).
* **Inverse-Frequency Class Weights:** For Logistic Regression and Random Forest:

$$w_c = \frac{n}{2 n_c}$$

For XGBoost, `scale_pos_weight` is set to $n_- / n_+$.

| Component | Configuration |
| :--- | :--- |
| **Logistic Regression** | `max_iter=1000`, balanced class weights |
| **Random Forest** | 200 trees, balanced class weights |
| **XGBoost** | 200 trees, `learning_rate=0.05`, `max_depth=5`, `scale_pos_weight = n_- / n_+` |
| **SHAP** | Exact `LinearExplainer` (LR) and `TreeExplainer` (RF, XGB) |
| **LIME** | Tabular explainer, 1,000 samples/explanation, one-hot features marked categorical, seeds `42` & `101` |
| **Stability Metrics** | `Jaccard@5` (top-5 membership), `Cosine Similarity` (vector direction), `Spearman ρ` (rank correlation) |

### 4.2 Explanation Formulations
* **SHAP:** For the set $F$ of $d$ preprocessed features, the Shapley attribution of feature $j$ is:

$$\phi_j = \sum_{S \subseteq F \setminus \{j\}} \frac{\vert{}S\vert{}!\,(d - \vert{}S\vert{} - 1)!}{d!} \left[ f(S \cup \{j\}) - f(S) \right]$$

* **LIME:** Fits a local weighted linear surrogate $g$ around instance $x$ using proximity kernel $\pi_x$ and complexity penalty $\Omega(g)$:

$$\arg\min_{g}\; \mathcal{L}(f, g, \pi_x) + \Omega(g)$$

### 4.3 Asymmetric Catalogue-Calibrated Noise
Perturbs **14 numeric features** across scales $s \in \{0.5, 1, 2, 4\}$ by drawing $z \sim \mathcal{N}(0, 1)$ and clipping at $\rho = 0.5$:

$$\tilde{x}_{ij} = x_{ij} + \text{clip}\!\left(s\,z\,\sigma_{ij},\; -\rho\vert{}x_{ij}\vert{},\; \rho\vert{}x_{ij}\vert{}\right), \qquad \sigma_{ij} = \begin{cases} e_{ij}^{+}, & z \ge 0, \\ e_{ij}^{-}, & z < 0 \end{cases}$$

When published uncertainties $(e_{ij}^{+}, e_{ij}^{-})$ are unavailable, $\sigma_{ij} = r_j \vert{}x_{ij}\vert{}$, where $r_j$ is the training-set median relative uncertainty of feature $j$. Categorical features are not perturbed.

### 4.4 Seed-vs-Noise Separation
For each of **50 test planets per fold**, three explanations are compared:
* **A vs. B** (clean input at LIME seed `42` vs. noisy input at seed `42`) → **catalogue noise effect**
* **A vs. C** (clean input at seed `42` vs. clean input at seed `101`) → **intrinsic LIME sampling/seed effect**

### 4.5 Stability Metrics
Given two attribution vectors $v^{(1)}, v^{(2)} \in \mathbb{R}^d$ and top-5 index sets $T_5(v)$ by $\vert{}v_j\vert{}$:

$$\text{Jaccard@5} = \frac{\vert{}T_5(v^{(1)}) \cap T_5(v^{(2)})\vert{}}{\vert{}T_5(v^{(1)}) \cup T_5(v^{(2)})\vert{}}$$

$$\rho = \text{Spearman}\!\left(\vert{}v^{(1)}\vert{},\, \vert{}v^{(2)}\vert{}\right)$$

$$\cos = \frac{v^{(1)} \cdot v^{(2)}}{\Vert{}v^{(1)}\Vert{}_2\,\Vert{}v^{(2)}\Vert{}_2 + \epsilon}, \qquad \epsilon = 10^{-12}$$

### 4.6 Class-Imbalance Undersampling Formula
To reach positive training fraction $\pi$ in **20%, 35%, 50%** while retaining all positives:

$$n_- = n_+ \frac{1 - \pi}{\pi}$$

Each ratio is paired with a **size-matched control** at the natural **7.6%** positive rate (evaluated over 3 splits, 40 test planets/split, `1×` noise).

---

## 5. Results & Visual Evidence

### 5.1 Predictive Performance (5-Fold Mean ± SD)

| Model | F1-Macro | PR-AUC | Takeaway |
| :--- | :---: | :---: | :--- |
| Logistic Regression | 0.616 ± 0.016 | 0.282 ± 0.023 | Insufficient for non-linear habitability proxy |
| Random Forest | 0.889 ± 0.022 | 0.868 ± 0.051 | Strong ensemble performance |
| **XGBoost** | **0.902 ± 0.019** | **0.897 ± 0.042** | Best overall ranking and macro balance |

### 5.2 Robustness to Catalogue Noise (Tables 4 & 5)

| Model | Method | Jaccard@5 (`0.5× / 1× / 2× / 4×`) | Cosine (`0.5× / 1× / 2× / 4×`) |
| :--- | :--- | :---: | :---: |
| Logistic Regression | SHAP | 0.955 / 0.933 / 0.894 / 0.842 | 0.998 / 0.995 / 0.987 / 0.968 |
| Logistic Regression | LIME | 0.834 / 0.814 / 0.826 / 0.801 | 0.975 / 0.972 / 0.965 / 0.952 |
| Random Forest | SHAP | 0.914 / 0.862 / 0.808 / 0.736 | 0.994 / 0.988 / 0.974 / 0.952 |
| Random Forest | LIME | 0.632 / 0.641 / 0.607 / 0.604 | 0.940 / 0.924 / 0.917 / 0.905 |
| XGBoost | SHAP | 0.918 / 0.870 / 0.816 / 0.751 | 0.995 / 0.987 / 0.973 / 0.949 |
| XGBoost | LIME | 0.550 / 0.534 / 0.525 / 0.487 | 0.834 / 0.813 / 0.781 / 0.735 |

### Figure 6: Stability Curves Across Noise Scales (SHAP Solid vs. LIME Dashed)
<img src="fig_noise%20-%20Copy.png" alt="Noise stability curves" width="100%">

### 5.3 Catalogue Noise vs. LIME Random Seed (Table 6)

| Model | Jaccard@5 (Noise `1×` / Seed) | Cosine (Noise `1×` / Seed) |
| :--- | :---: | :---: |
| Logistic Regression | 0.814 / 0.660 | 0.972 / 0.867 |
| Random Forest | 0.641 / 0.300 | 0.924 / 0.565 |
| XGBoost | 0.534 / 0.318 | 0.813 / 0.352 |

### Figure 7: LIME Stability Under Noise (`1×`, `4×`) vs. Seed Change
<img src="fig_seed.png" alt="Seed vs noise bar chart" width="100%">

### 5.4 Class-Imbalance Ablation (XGBoost, 3-Fold Mean, 40 Planets/Fold, `1×` Noise)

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

## 6. Discussion & Practical Implications

* **Why SHAP and LIME Diverge:** Exact tree and linear SHAP explainers are deterministic, so shifts reflect input/model sensitivity. LIME fits local surrogates on random samples, which is especially brittle on piecewise tree boundaries—meaning a single LIME run cannot distinguish real data noise from sampling luck.
* **Vector Alignment vs. Top-5 Swaps:** High SHAP cosine similarity paired with declining `Jaccard@5` suggests correlated features (e.g., orbital period vs. semi-major axis) swap ranks locally without flipping the overall attribution vector.
* **Actionable Guidance:** Prefer **SHAP** when explanations back scientific claims. If **LIME** is used, never rely on a single seed—report multi-seed agreement alongside the explanation.

---

## 7. Limitations & Future Work

* **Limitations:** Rule-based habitability proxy (not astrobiological confirmation); incomplete published errors (e.g., ~70% missing eccentricity, ~51% missing mass); clipping at $\rho = 0.5$; smaller sample sizes in the imbalance ablation (`3` folds × `40` planets) without formal hypothesis tests; zero-inflated SHAP ties can inflate Spearman rank correlation.
* **Future Work:** Feature-correlated noise injection, stabilized LIME variants/kernel tuning, cross-catalogue validation with expert labels, and neural/foundation-model benchmarks.

---

## 8. Repository Structure & Quick Start

```text
Exoplanet-XAI-Robustness/
├── NASA.ipynb
├── app2.py
├── NASA Exoplanet.xlsx
├── clean_data.csv
├── cv_imbalance_results.csv
├── cv_noise_results.csv
├── errors.csv
├── limits.csv
├── noise_curve.csv
├── test_idx.csv
├── train_idx.csv
├── exoplanet_xai_bundle.joblib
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

```bash
git clone [https://github.com/ahmedngar/Exoplanet-XAI-Robustness.git](https://github.com/ahmedngar/Exoplanet-XAI-Robustness.git)
cd Exoplanet-XAI-Robustness
```

1. Open and run `NASA.ipynb` (in Jupyter or Google Colab) to reproduce Tables 3–7 and Figures 1–7 using the bundled data and split artifacts.
2. Run `app2.py` to launch the interactive application backed by `exoplanet_xai_bundle.joblib`.

---

## 9. Citation

```bibtex
@misc{alngeer2026xai_exoplanets,
  author  = {Alngeer, Ahmed Abdalnasr and Mahmoud Rehan Morgan},
  title   = {Towards Trustworthy Scientific AI: Evaluating the Robustness of XAI Methods (SHAP \& LIME) on NASA Exoplanet Data},
  year    = {2026},
  note    = {Manuscript / Preprint}
}
```
