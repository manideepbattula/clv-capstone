# Pipeline run (quick), 2026-12-14 17:23

MLflow run id: `45e932c4d6fd4f429cd7d92417f36c3b`  |  22 seconds

* Churn model: Gradient boosting (tuned) {'learning_rate': 0.03, 'max_iter': 200, 'max_leaf_nodes': 7, 'min_samples_leaf': 20}
* Spend model: Random forest
* Test set (1,034 customers): AUC 0.966, accuracy 89.3%, MAE $160, RMSE $375
* Baselines: recency rule AUC 0.937, last-90-day pace MAE $182
* Tiers: High = predicted CLV $463.27 or more; Low = under $53.80
* Customers scored as of 2026-09-24: Monitor 1,836, Grow 856, Protect 667, Retain now 85

## Checks

* PASS: No leakage: features identical without any data after the cutoff
* PASS: Customer table identical to the Weeks 4-5 notebooks
* PASS: Split identical to Week 7
* PASS: Main model beats the baselines (AUC, accuracy, MAE)
* PASS: Test results identical to the Week 9 notebook
* PASS: Tier cut-offs identical to the Week 11 notebook
* PASS: Production bundle reloads and predicts
