# CFPB Decision Tree — Daniel Zhu

Files: [Notebook](CFPB_Decision_Tree_Daniel.ipynb), [Python source](CFPB_Decision_Tree_Daniel.py), [results](decision_tree_results.csv), [feature importance](decision_tree_feature_importance.csv).

If GitHub cannot preview the notebook, open the Python source or download the notebook and import it into Databricks.

## Run the notebook
1. Use a Databricks Python notebook with Spark ML support.
2. Create workspace.default.cfpb_project volume.
3. Upload the supplied complaints.csv.zip snapshot to the volume.
4. Import CFPB_Decision_Tree_Daniel.ipynb and run the cells in order.
5. Review the two results rows, confusion matrix, timings and feature importance.

Data download: https://files.consumerfinance.gov/ccdb/complaints.csv.zip
Supplied CSV bytes: 5,976,307,682. Live downloads can differ from the supplied snapshot.

## Method
Predict Timely response? with 1=No, 0=Yes. Features: Product, Sub-product, Issue, Sub-issue, Company, State, Submitted via. Outcome fields are excluded. Missing categorical values use Unknown; missing labels/IDs are removed; duplicate IDs are removed. No modeling sample is used. An ID-hash split reserves about 20% for final testing. Complete Spark pipelines are fitted within each tuning fold. CV: 3 folds. TVS: internal trainRatio=0.8. Depth grid: [4,6]. Minimum leaf instances: 20. Random seed: 42. Tuning metric: ROC AUC. Class 1 precision and recall are calculated from TP/FP/FN, not weighted metrics.

## Timing and runtime
Fit time includes encoding, all candidate models and refitting. Evaluation time includes prediction and metrics. Databricks Serverless. Spark 4.2.0; Python 3.12.3 (main, Aug 31 2026, 10:18:26) [GCC 13.3.0]; Linux-6.1.190-237.431.amzn2023.aarch64-aarch64-with-glibc2.39. CPU/RAM allocation for the remote Spark workers was not verified.

## Results

| Method | Precision, class 1 | Recall, class 1 | ROC AUC | Fit and tuning time |
|---|---:|---:|---:|---:|
| Cross Validation | 99.5638% | 7.9027% | 0.886731 | 221.79 s |
| TrainValidationSplit | 99.5638% | 7.9027% | 0.886731 | 91.88 s |

Both methods select depth 6 and refit on the same full training set with the same seed, yielding the same test predictions. The model identifies 1,826 of 23,106 non-timely responses and misses 21,280. Its high precision does not imply high recall. ROC AUC is a ranking measure, not a percentage of correct predictions.

### Full metrics and feature importance

```text
 Accuracy  Best_maxDepth  Evaluation_seconds  F1_class1  Fit_and_tuning_seconds               Method         Model   PR_AUC  Precision_class1  ROC_AUC  Recall_class1
  0.99459              6            9.325641   0.146431               221.79228     Cross Validation Decision Tree 0.318891          0.995638 0.886731       0.079027
  0.99459              6            8.135458   0.146431                91.88293 TrainValidationSplit Decision Tree 0.318891          0.995638 0.886731       0.079027

Feature importance (CV model):
      Feature  Tree_importance
      company         0.911805
  sub_product         0.087904
        issue         0.000291
      product         0.000000
    sub_issue         0.000000
        state         0.000000
submitted_via         0.000000

```

## Limitations
The positive class is rare, so accuracy alone is misleading. This experiment does not rebalance classes or tune the prediction threshold. Tree importance is not causal and may favor high-cardinality features. A hash split measures performance on held-out records, not a future-time forecasting test. Compare other algorithms only with matching data, features, split and metric definitions.

## References
https://spark.apache.org/docs/latest/ml-tuning.html
https://spark.apache.org/docs/latest/api/python/reference/api/pyspark.ml.classification.DecisionTreeClassifier.html
