# Estimating asking prices for cash-sale Pride vehicles

How much does shrinkage help when a test listing has a combination of features absent from training? In a grouped holdout of 782 listings, ridge cut mean squared error by **0.78%** relative to ordinary least squares. Its advantage varied substantially across training folds.

Based on a coursework exercise.

**My contribution.** I implemented Persian numeral and vehicle attribute preprocessing, custom linear, ridge and lasso regressors, and comparisons with scikit-learn. The portfolio revision adds a grouped evaluation and convergence checks and reorganizes the numerical solvers.

## Data and evaluation

The local [vehicle listings](https://www.kaggle.com/datasets/arianghasemi/divar-cars) snapshot has 56,402 rows. Excluding 23,677 incomplete rows leaves 32,725. Restricting these to cash-sale listings whose brand contains پراید leaves 3,987. I use asking prices as recorded. The currency unit and final sale prices were unavailable.

1. Normalize numeric strings and categorical spelling. Keep unknown numeric values missing. Exclude brand variants, timestamps, selling method and location from the model. City remains a feature.
2. Remove 38 repeated combinations of retained predictors and price. The remaining 3,949 records describe 3,753 distinct predictor profiles. Different prices for the same profile stay together.
3. Hold out 20% of profiles with seed 42. This gives 3,167 training rows and 782 test rows. Fit numeric imputation, scaling and one-hot encoding separately inside each training fold. Unseen categories encode as zeros.
4. Compare fixed estimators on the same rows. OLS uses a least-squares solve. Ridge adds a unit L2 penalty to the sum of squared errors. Lasso uses accelerated soft thresholding with an L1 penalty of 10,000 on the half mean squared loss scale. Intercepts are unpenalized.

## Measured results

| Model | Test MSE in squared price units | Test MAE in price units |
|---|---:|---:|
| Training mean | 9.5923 × 10¹⁴ | 23,166,320 |
| OLS | 7.9553 × 10¹³ | 6,954,372 |
| Ridge | 7.8934 × 10¹³ | 6,921,401 |
| Lasso | 7.7074 × 10¹³ | 6,841,493 |

The five grouped training folds gave relative ridge MSE reductions of 4.96%, 5.95%, 0.34%, 17.49% and −0.04%. These are descriptive comparisons. Each custom implementation is checked against its scikit-learn counterpart.

The earlier 14.7% figure came from a row-level split with repeated profiles, a different encoding scheme and 798 test rows. Ten test rows matched training records on retained raw fields and price. Multiple protocol changes prevent attributing the difference to any single fix.

## Run locally

Tested with Python 3.11. Create a fresh environment from this directory.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python study.py data/cars.csv
```

Supply an authorized CSV with the original column names listed in `study.py`, plus Brand, Selling_Method and Price. No listings or shared access links are distributed. The current public dataset version may differ from the local snapshot.

## Limits

Complete-case filtering can bias the sample. Grouping predictor values cannot establish vehicle identity. A random grouped holdout measures neither future price drift nor generalization to other makes. Year conversion uses an approximate calendar offset.
