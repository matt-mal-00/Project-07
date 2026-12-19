# Post-Hoc Probability Calibration and Cost-Sensitive Classification for Imbalanced Web Analytics

This repository contains the executed Google Colab notebook, pinned dependency manifest, aggregate experimental result tables, and publication-ready figures accompanying the manuscript **"Post-Hoc Probability Calibration and Cost-Sensitive Classification for Imbalanced Web Analytics"**.

## Overview

Class rebalancing techniques (class weighting, Random Under-Sampling, SMOTE, and SMOTE-NC) are frequently applied to sparse, imbalanced web analytics logs, yet they systematically distort posterior probability estimates and degrade cost-sensitive decisions under temporal drift. Using **63,440 cleaned visit records** spanning ten years (2016–2026; 8.62% international minority class), this project evaluates four classifiers (**Logistic Regression**, **Random Forest**, **XGBoost**, and **MLP**) across five imbalance treatments under:

1. **Leakage & Visitor-Grouped Cross-Validation:** Contrasts 5-fold Random Stratified K-Fold (48.41% visitor overlap) against leakage-free 5-fold Visitor-Grouped Stratified K-Fold across all 19 classifier-treatment pairs.
2. **Multi-Seed Chronological Hold-Out (56% Train / 14% Calibration / 30% Test):** Evaluates 3-seed stability under multi-year temporal drift (8.34% / 7.55% / 9.62% prevalence), comparing `Uncalibrated`, closed-form `Analytical` prior-shift correction (Saerens et al. 2002; Dal Pozzolo et al. 2015), `Platt` scaling, `Isotonic` regression, `Direct Threshold-Moving`, and trivial baselines.
3. **Visitor-Block Bootstrap Uncertainty:** Computes 500-resample visitor-block bootstrap 95% confidence intervals and paired significance tests.
4. **Construct Validity Ablation & Continuous Cost Sensitivity:** Evaluates referrer TLD ablations (`Full` 120 features vs. `No-TLD` 109 features vs. `No-Referrer` 92 features) and continuous Expected Cost across FN:FP ratios from `1:1` to `20:1`.

## Key Findings

* **Entity Leakage & Calibration Degradation:** Random splits leak 48.41% of test visits across partitions. Under visitor-grouped CV, uncalibrated rebalancing inflates ECE by **12.6×–31×** (`0.1892–0.3330` vs. `0.0106–0.0150`) without improving ROC AUC.
* **Temporal Resilience:** Under multi-seed chronological testing, calibrated tree ensembles with RUS (**RF+RUS** and **XGBoost+RUS**) achieve statistically tied top performance (ROC AUC `0.743–0.747`, Brier Score `0.077–0.078`, Brier Skill Score `~0.10`) and the fastest training speed (`0.66–0.86 s`).
* **Data-Driven vs. Analytical Calibration & Threshold-Moving:** Platt scaling and isotonic regression significantly outperform closed-form analytical prior-shift correction on Cost 10:1 (`p < 0.001`) and adaptive ECE (`p = 0.028`), while matching direct threshold-moving on expected cost and preserving calibrated probabilities.

## Repository Structure

```text
├── notebook_jtit_calibration.ipynb   # Executed unified Google Colab notebook (10 code cells)
├── requirements.txt                  # Pinned package versions (Python 3.13.18)
├── .gitignore                        # Excludes raw datasets and temporary files
├── LICENSE                           # MIT License
├── README.md                         # Project documentation
├── results/                          # Aggregate CSV summary tables (11 files)
│   ├── audit_dataset_summary.csv
│   ├── audit_yearly_distribution.csv
│   ├── expA_random_vs_grouped_cv.csv
│   ├── expB_temporal_all_seeds_raw.csv
│   ├── expB_temporal_multiseed_summary.csv
│   ├── expB_trivial_baselines.csv
│   ├── expC_paired_significance.csv
│   ├── expC_visitor_block_bootstrap_ci.csv
│   ├── expD_tld_referrer_ablation.csv
│   ├── expE_cost_curve.csv
│   └── tabel1_cv_kalibrasi.csv
└── figures/                          # Publication-ready figures (300 DPI)
    ├── fig1_workflow.png
    ├── fig2_cv_brier_ece.png
    ├── fig3_reliability_diagram.png
    ├── fig4_cost_sensitivity_curve.png
    └── fig5_pareto.png
```

## Data Availability

The raw web analytics dataset (`64,684` raw rows; `63,440` cleaned visit records) is **not included** in this repository due to platform terms of use and visitor privacy safeguards. To run the notebook on your own analytics export (or synthetic data), supply a CSV file containing the columns: `Timestamp`, `Visitor ID`, `URL`, `Referrer`, and `Country`, and update `FILE_PATH` in Cell 1.

## License

This code is released under the **MIT License**. See the `LICENSE` file for details.
