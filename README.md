# Post-Hoc Probability Calibration and Cost-Sensitive Classification for Imbalanced Web Analytics

This repository contains the reproducible Google Colab notebook, aggregate experimental outputs, and publication figures accompanying the manuscript **"Post-Hoc Probability Calibration and Cost-Sensitive Classification for Imbalanced Web Analytics"**.

## Overview

Class rebalancing techniques (such as SMOTE, SMOTE-NC, Random Under-Sampling, and inverse class weighting) are widely applied to imbalanced web logs, yet they systematically distort posterior probability estimates. This project evaluates four classifier families (**Logistic Regression**, **Random Forest**, **XGBoost**, and **MLP**) across five imbalance treatments under two leakage-free validation protocols:

1. **Visitor-Grouped 5-Fold Cross-Validation:** Prevents entity-level data leakage from recurring visitors.
2. **Chronological Hold-Out (56% Train / 14% Calibration / 30% Test):** Simulates multi-year temporal drift (2016–2026) and evaluates post-hoc **Platt Scaling** and **Isotonic Regression**.
3. **Cost-Sensitive Decision Analysis:** Computes Expected Cost per visit at Bayes-optimal thresholds across asymmetric False Negative to False Positive (FN:FP) cost ratios (`1:1`, `5:1`, and `10:1`).

## Key Findings

* **Calibration Degradation:** Uncalibrated rebalancing inflates Expected Calibration Error (ECE) by 15×–30× (`0.189–0.333` vs. `0.011–0.015` for uncorrected baselines) without improving ROC AUC.
* **Temporal Resilience:** Under chronological testing, **XGBoost + RUS** achieves the highest ROC AUC (`0.7512`) and fastest training runtime (`0.53 s`).
* **Post-Hoc Recovery & Cost Reduction:** Applying **Isotonic Regression** to **XGBoost + RUS** reduces ECE by **92.8%** (`0.3062 → 0.0219`), achieves the lowest Brier Score (`0.0770`), and lowers Expected Cost at FN:FP = 10:1 by **38.1%** (`0.8982 → 0.5556`).

## Repository Structure

```text
├── notebook_jtit_calibration.ipynb   # Main Google Colab experiment notebook
├── requirements.txt                  # Python package dependencies
├── .gitignore                        # Excludes raw datasets and temporary files
├── LICENSE                           # MIT License
├── README.md                         # Project documentation
├── results/                          # Aggregate CSV summary tables
│   ├── tabel1_cv_kalibrasi.csv
│   ├── tabel2_temporal_kalibrasi.csv
│   └── tabel3_cost_sensitive.csv
└── figures/                          # Publication-ready figures
    ├── fig1_workflow.png
    ├── fig2_cv_brier_ece.png
    ├── fig3_reliability_diagram.png
    └── fig4_expected_cost.png
```

## Data Availability

The raw web analytics dataset (`64,684` raw rows; `63,440` cleaned records) is **not included** in this repository due to platform terms of use and third-party visitor privacy restrictions. To run the notebook on your own data (or synthetic data), supply a CSV file containing the following columns:

* `Timestamp` (UTC datetime)
* `Visitor ID` (anonymized visitor identifier)
* `URL` (visited page URL)
* `Referrer` (referrer URL)
* `Country` (visitor country label)

## Quick Start (Google Colab)

1. Upload `notebook_jtit_calibration.ipynb` to Google Colab.
2. Place your CSV dataset in Google Drive and update `FILE_PATH` in Cell 2.
3. Run all cells sequentially (`Runtime > Run all`).

## License

This code is released under the **MIT License**. See the `LICENSE` file for details.
