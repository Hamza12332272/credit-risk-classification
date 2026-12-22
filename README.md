# Credit Risk: Classifier Comparison

Classification of loan default using the [OpenML Credit Risk dataset (43454)](https://www.openml.org/d/43454). The dataset has 32,581 records, 11 input features and binary target `loan_status` (0 = no default, 1 = default). About 21.82% of records are defaults.

## Results

| Classifier | Selected configuration | CV F1 | CV ROC-AUC | Holdout F1 | Holdout ROC-AUC | Holdout recall |
|---|---|---:|---:|---:|---:|---:|
| Logistic Regression | C=100; scaled | 0.6441 | 0.8674 | 0.6554 | 0.8718 | 0.5678 |
| k-NN | k=5; scaled | 0.6992 | 0.8583 | 0.6978 | 0.8585 | 0.6023 |
| CatBoost | depth=6, learning rate=0.2, 200 iterations; unscaled | 0.8334 | 0.9403 | 0.8357 | 0.9458 | 0.7391 |

## Experimental setup

- Stratified 67/33 holdout split (seed 42), with 21,829 training and 10,752 test records.
- Five-fold stratified cross-validation on training data. The highest mean CV F1 selects the setting for each classifier. ROC-AUC is an additional metric.
- Age 144 is marked as missing. Numeric features use median imputation and categorical features use one-hot encoding inside each fitted pipeline.
- Scaling is evaluated with StandardScaler and without scaling. Logistic Regression and k-NN use scaling in their main configuration; CatBoost uses the unscaled pipeline.
- Compare six C settings, six neighbor settings, and eleven unique CatBoost depth/learning-rate configurations.
- Compare runtime on subsets of 5,000, 10,000 and 20,000 training records.
- Verify confusion-matrix scores and ROC-AUC independently from prediction counts and probability ranks.

## Figures

![Classifier comparison](figures/cv_classifier_comparison.png)

![CatBoost parameter sensitivity](figures/catboost_parameters.png)

![Holdout ROC curves](figures/holdout_roc_curves.png)

![Cross-validation vs holdout](figures/cv_vs_holdout.png)

![Runtime by dataset size](figures/runtime_vs_size.png)

Additional parameter, scaling and confusion-matrix plots are in [figures](figures/).

## Repository structure

- `credit_risk.ipynb` — full notebook, including exploration, preprocessing, experiments and verification.
- `run_analysis.py` — equivalent Python code.
- `requirements.txt` — dependencies.
- `figures/` — exported plots from the saved experiment.
- `results/` — exported CSV tables for cross-validation, holdout, parameter sensitivity, scaling, runtime and verification.

## Run locally

```bash
pip install -r requirements.txt
jupyter notebook credit_risk.ipynb
```

Alternatively run `python run_analysis.py` from the repository root.

Place the original CSV at `data/credit_risk.csv` to reproduce the exact saved split; otherwise the notebook attempts to download the dataset using OpenML. Run all cells in order. Runtime depends on hardware. Unscaled Logistic Regression reached its iteration limit during the experiment, so interpret that scaling comparison with this limitation.

This repository packages the Credit Risk part of the group classification exercise. The original course requires documentation of generative AI assistance; the student should include the applicable disclosure in the submission.
