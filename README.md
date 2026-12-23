# Hybrid Spatial Hurdle Modeling for Fire Hotspots in Kalimantan

Two-stage **Hybrid Spatial Hurdle** framework with **hard gating** for predicting forest and land fire hotspot occurrence and intensity across Indonesian Kalimantan (August 2026; 17,147 grid cells at 0.05° × 0.05° resolution; 83,574 active VIIRS S-NPP vegetation fire hotspots).

## Overview

Six model configurations are systematically evaluated by combining three Optuna-tuned gradient-boosting classifiers in **Stage 1** with two zero-truncated count models in **Stage 2**:

- **Stage 1 (Binary Occurrence / Hard Gating, $Y > 0$ vs. $Y = 0$)**:
  1. `XGBoost` (Optuna TPE tuned)
  2. `FL-XGB Fusion` (Decoupled Focal Loss DNN + XGBoost with spatial-OOF MLP gating and MAP temperature calibration)
  3. `XGB-DualFocal` (Entropy-adaptive dual-view focal weighting)
- **Stage 2 (Positive Hotspot Count, $Y \mid Y > 0$)**:
  1. `ZTNB` (Non-spatial Zero-Truncated Negative Binomial via `glmmTMB`)
  2. `ZTNB-BYM2` (Spatial ZTNB with BYM2 random effects under Queen contiguity via `R-INLA`, with leakage-free Monte Carlo outlier guard)

Final hard-gated prediction:
$$\hat{Y}_{i,\text{hard}} = \mathbb{I}(\hat{\pi}_i \ge \tau)\cdot \widehat{E}[Y_i \mid Y_i > 0]$$

All models are evaluated under a **nested 5-fold outer / 4-fold inner 1° × 1° Spatial Block Cross-Validation** protocol with strict anti-leakage safeguards.

---

## Repository Structure

```text
.
├── main_spatial_hurdle_v2_optuna.R   # Main R pipeline (6 configurations, Optuna, INLA BYM2, diagnostics)
├── fl_xgb_fusion.py                  # Python module for FL-XGB Fusion & native Optuna tuning
├── data_model_11kovariat_2026_08.csv # Gridded dataset (17,147 cells, 11 covariates, August 2026)
├── requirements-python.txt           # Python dependencies
├── results/                          # Summary CSV tables (CV metrics, IRR, BYM2 hyper, SHAP, Moran's I)
└── figures/                          # Publication-ready maps and diagnostic plots
```

---

## Key Results (5-Fold 1° × 1° Spatial Block CV)

### Stage 1 Classification
| Model | PR-AUC | ROC-AUC | Brier Score | F1-Score | MCC |
|---|---:|---:|---:|---:|---:|
| **XGBoost (Optuna)** | **0.655 ± 0.082** | 0.826 ± 0.048 | **0.159 ± 0.025** | 0.679 ± 0.031 | 0.484 ± 0.069 |
| **FL-XGB Fusion** | 0.651 ± 0.082 | **0.828 ± 0.048** | 0.163 ± 0.025 | **0.681 ± 0.032** | **0.488 ± 0.068** |
| **XGB-DualFocal** | 0.628 ± 0.054 | 0.811 ± 0.042 | 0.218 ± 0.032 | 0.651 ± 0.036 | 0.438 ± 0.060 |

### Stage 2 & Overall Hurdle (6 Configurations)
| Configuration | RMSE | MAE | wMAPE (%) | Bias | Spearman | Top-10% Capture |
|---|---:|---:|---:|---:|---:|---:|
| **FL-XGB Fusion + ZTNB-BYM2** | **20.565 ± 9.671** | 6.378 ± 2.581 | 131.46 ± 23.83 | 0.317 ± 1.493 | **0.523 ± 0.064** | **0.479 ± 0.092** |
| **XGBoost + ZTNB-BYM2** | 20.668 ± 9.638 | **6.357 ± 2.606** | **130.66 ± 21.65** | 0.272 ± 1.379 | 0.521 ± 0.060 | 0.478 ± 0.095 |
| **XGB-DualFocal + ZTNB-BYM2** | 20.738 ± 9.640 | 6.434 ± 2.668 | 131.96 ± 22.22 | **0.229 ± 1.296** | 0.493 ± 0.050 | 0.466 ± 0.093 |
| **FL-XGB Fusion + ZTNB** | 29.179 ± 10.530 | 9.124 ± 4.236 | 184.66 ± 30.93 | 3.769 ± 2.230 | 0.487 ± 0.058 | 0.423 ± 0.087 |
| **XGB-DualFocal + ZTNB** | 29.330 ± 9.822 | 8.837 ± 3.909 | 179.16 ± 27.40 | 3.197 ± 1.331 | 0.460 ± 0.048 | 0.417 ± 0.084 |
| **XGBoost + ZTNB** | 30.677 ± 11.562 | 9.231 ± 4.412 | 186.18 ± 27.50 | 3.820 ± 2.368 | 0.485 ± 0.053 | 0.422 ± 0.095 |

- **Spatial Structure**: Posterior BYM2 mixing parameter $\phi = 0.9959$ (95% CrI: 0.9760–1.0000); Global Moran's I on Stage 2 residuals drops from `0.2899` (`ZTNB`) to `0.0713` (`ZTNB-BYM2`) on raw scale (`0.3645` to `-0.0230` on log scale).

---

## Visual Outputs

![Stage 1 Binary Classification](figures/peta_klasifikasi_biner_tahap1_3model.png)
![Stage 2 6-Model Predictions](figures/peta_prediksi_6model_hard.png)

---

## How to Run

### 1. Prerequisites
- **R** (≥ 4.3) with packages: `data.table`, `xgboost`, `PRROC`, `glmmTMB`, `reticulate`, `ggplot2`, `sf`, and `INLA` (installed from `https://inla.r-inla-download.org/R/stable`).
- **Python** (3.10/3.11):
  ```bash
  pip install -r requirements-python.txt
  ```

### 2. Execute Pipeline
```bash
Rscript main_spatial_hurdle_v2_optuna.R
```
All outputs and per-fold checkpoints will be written automatically to `hasil_perbandingan_6model_v2/`.
