# CIS5560 Term Project Tutorial: Decision Tree

**Author:** Daniel Zhu (Decision Tree)  
**Team:** Kejie Wang; Daniel Zhu; Eric Harris; Shyheim Parm  
**Instructor:** Jongwook Woo  
**Date:** 12/18/2026

## Predicting Late Company Responses to CFPB Consumer Complaints Using a Spark ML Decision Tree

This tutorial rebuilds the Decision Tree part of our term project on Databricks. You will download the CFPB Consumer Complaint Database (5.98 GB, 19,686,396 complaints), prepare the shared data with Spark, train and tune a Spark ML decision tree with CrossValidator and TrainValidationSplit, improve the tree for the rare late-response class, test it on newer data, time it on growing data sizes, measure permutation feature importance, and chart the results.

## Objectives

In this hands-on lab, you will learn how to:

- Download a 5.98 GB public dataset and store it in a Databricks Unity Catalog volume
- Clean the data with Spark and save one shared Delta table for every model
- Split the data with a deterministic hash so the train and test sets never change
- Build a Spark ML pipeline with StringIndexer, VectorAssembler, and DecisionTreeClassifier
- Tune models with CrossValidator and TrainValidationSplit and record the computing time
- Evaluate an imbalanced problem with precision, recall, F1, ROC AUC, and PR AUC
- Use class weights and a validation-chosen cutoff to catch more late responses
- Test the model on newer data and measure how training time grows with data size
- Measure permutation feature importance and visualize the results

## Platform Spec

The decision tree notebooks (`01`, `03`, `04`) recorded this environment.

| Item | Value |
|---|---|
| Platform | Databricks Serverless compute |
| Spark version | 4.2.0 |
| Python version | 3.12.3 |
| Driver CPU cores | 4 |
| Driver memory | 15.28 GiB |
| Number of worker nodes | Managed automatically by Databricks Serverless (not shown to the user) |
| CPU speed | Not shown on Serverless compute |
| Storage | Unity Catalog volume (`/Volumes/workspace/default/cfpb_project/`) and a Delta table |

## Data and Source Code

| | Link |
|---|---|
| Dataset page | https://www.consumerfinance.gov/data-research/consumer-complaints/ |
| Direct download (ZIP) | https://files.consumerfinance.gov/ccdb/complaints.csv.zip |
| Dataset size | 5,976,307,682 bytes unzipped (5.98 GB), 19,686,396 complaints, 0.59% late responses |
| Decision tree repository | https://github.com/Daniel-051/CIS5560-CFPB-Decision-Tree |
| Team repository | https://github.com/kejiewang415-coder/kejie |

Notebooks used in this tutorial:

| Notebook | What it does |
|---|---|
| `01_data_prep.ipynb` | Reads the CSV, cleans it, creates the label, saves the shared Delta table, and makes the 80/20 split |
| `03_decision_tree.ipynb` | Baseline decision tree tuned with CrossValidator and TrainValidationSplit |
| `04_decision_tree_experiments.ipynb` | Class weights, cutoff choice, 2025+ test, scaling test, permutation importance |

To get the code, either clone the repository:

```bash
git clone https://github.com/Daniel-051/CIS5560-CFPB-Decision-Tree.git
```

or open the repository page, click each notebook file, and download it with the **Download raw file** button.

---

## Step 1: Get the data

This step puts the raw CFPB file into storage that Spark can read.

1. Sign in to Databricks.
2. In the left sidebar, click **Catalog**, open the **workspace** catalog, and open the **default** schema.
3. Click **Create > Volume**, name it `cfpb_project`, and click **Create**.
4. Download the ZIP file from https://files.consumerfinance.gov/ccdb/complaints.csv.zip to your computer.
5. Open the `cfpb_project` volume, click **Upload to this volume**, and upload `complaints.csv.zip`.

If your workspace allows outbound internet access, you can download the file straight into the volume from a notebook cell instead of doing steps 4 and 5:

```python
import urllib.request
urllib.request.urlretrieve("https://files.consumerfinance.gov/ccdb/complaints.csv.zip",
                           "/Volumes/workspace/default/cfpb_project/complaints.csv.zip")
```

You do not need to unzip the file yourself. The first notebook unzips it inside the volume the first time it runs. The CFPB updates the file every day, so your row count may be a little higher than ours.

## Step 2: Import the notebooks and attach compute

This step loads our code into your workspace.

1. In the left sidebar, click **Workspace**, open your home folder, and create a folder named `cfpb_project`.
2. Open the folder menu, choose **Import**, and import the three `.ipynb` files from the repository. Keep the notebook names exactly as shown above (without the extension), because the notebooks call each other with `%run ./01_data_prep` and `%run ./03_decision_tree`.
3. Open `01_data_prep` and select **Serverless** in the compute menu at the top right.

## Step 3: Prepare the shared data (`01_data_prep`)

This step reads the 5.98 GB CSV with Spark, removes duplicate complaint IDs, fills blank categories with `Unknown`, creates the label (1 = late response, 0 = timely), and saves the result as a Delta table. It then splits the data with `xxhash64(complaint_id, 42) mod 10`: buckets 0 to 7 are training data and buckets 8 and 9 are test data. Because the split uses a hash of the ID, everyone gets exactly the same training and test rows.

We only use the seven fields that are known when a complaint is filed. We do not use `Company response to consumer`, because it is filled in after the company answers and it contains the value `Untimely response`, which would leak the label.

Run this cell:

```python
import os, json, zipfile, shutil, time, platform
from pyspark.sql import functions as F

SEED = 42
folder = '/Volumes/workspace/default/cfpb_project/'
csv_path = folder + 'complaints.csv'
zip_path = folder + 'complaints.csv.zip'
if not os.path.isfile(csv_path):
    assert os.path.isfile(zip_path), 'Upload the same complaints.csv.zip snapshot first.'
    with zipfile.ZipFile(zip_path) as archive:
        with archive.open('complaints.csv') as source, open(csv_path, 'wb') as target:
            shutil.copyfileobj(source, target, length=8 * 1024 * 1024)
source_bytes = os.path.getsize(csv_path)
categories = ['product', 'sub_product', 'issue', 'sub_issue', 'company', 'state', 'submitted_via']
rename = {'Complaint ID': 'complaint_id', 'Product': 'product', 'Sub-product': 'sub_product',
          'Issue': 'issue', 'Sub-issue': 'sub_issue', 'Company': 'company', 'State': 'state',
          'Submitted via': 'submitted_via'}
raw = spark.read.options(header=True, inferSchema=False, multiLine=True,
                         quote='"', escape='"', mode='FAILFAST').csv(csv_path)
common_table = f'workspace.default.cfpb_common_{source_bytes}_v2'
if not spark.catalog.tableExists(common_table):
    cleaned = raw.select(*[F.col(k).alias(v) for k, v in rename.items()],
        F.lower(F.trim(F.col('Timely response?'))).alias('response'),
        F.to_date('Date received', 'yyyy-MM-dd').alias('date_received'))
    cleaned = cleaned.filter(F.col('response').isin('yes', 'no')).filter(F.col('complaint_id').isNotNull())
    cleaned = cleaned.dropDuplicates(['complaint_id'])
    cleaned = cleaned.withColumn('label', F.when(F.col('response') == 'no', 1.0).otherwise(0.0)).drop('response')
    cleaned = cleaned.fillna('Unknown', subset=categories)
    for c in categories:
        cleaned = cleaned.withColumn(c, F.when(F.trim(F.col(c)) == '', 'Unknown').otherwise(F.col(c)))
    cleaned = cleaned.withColumn('split_bucket', F.pmod(F.xxhash64('complaint_id', F.lit(SEED)), F.lit(10)))
    cleaned.write.format('delta').mode('append').saveAsTable(common_table)
data = spark.table(common_table)
df = data
train = data.filter('split_bucket < 8').drop('split_bucket')
test = data.filter('split_bucket >= 8').drop('split_bucket')
split_counts = data.groupBy('split_bucket', 'label').count().orderBy('split_bucket', 'label')
display(split_counts)
counts = split_counts.collect()
train_n = sum(r['count'] for r in counts if r.split_bucket < 8)
test_n = sum(r['count'] for r in counts if r.split_bucket >= 8)
raw_n = raw.count()
try:
    driver_ram = round(os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1024**3, 2)
except (AttributeError, ValueError, OSError):
    driver_ram = None
manifest = dict(source_path=csv_path, source_bytes=source_bytes, source_GB=source_bytes/1e9,
    source_GiB=source_bytes/1024**3, raw_rows=raw_n, cleaned_rows=train_n+test_n,
    train_rows=train_n, test_rows=test_n, seed=SEED, positive_class='1 = late response (No)',
    features=categories, table=common_table, delta_version=spark.sql(f'DESCRIBE HISTORY {common_table} LIMIT 1').first().version,
    split='pmod(xxhash64(complaint_id, lit(42)), 10): <8 train; >=8 test',
    spark=spark.version, python=platform.python_version(), driver_cores=os.cpu_count(), driver_RAM_GiB=driver_ram,
    hardware_scope='Driver process/host only; does not establish executor allocation')
with open(folder + 'shared_data_manifest.json', 'w') as out:
    json.dump(manifest, out, indent=2)
print(json.dumps(manifest, indent=2))
print('All models must use this snapshot, positive class, feature list, and split.')
print('Company grouping is an experimental pipeline change; the common baseline keeps the original company values.')
```

Expected output: a JSON manifest that shows `source_GB: 5.976`, `raw_rows: 19686396`, `train_rows: 15751264`, `test_rows: 3935132`, the Spark and Python versions, and the driver's cores and memory. These counts are for our 5,976,307,682-byte snapshot; a newer download will give slightly different counts and metrics.

## Step 4: Train and tune the baseline decision tree (`03_decision_tree`)

This step builds a Spark ML Pipeline (StringIndexer, VectorAssembler, DecisionTreeClassifier) and tunes the maximum depth (4 or 6) twice: once with a 3-fold CrossValidator and once with a TrainValidationSplit (80/20). Both use ROC AUC to choose the setting. The cell then measures precision, recall, F1, ROC AUC, PR AUC, accuracy, and computing time on the test set, and saves the tree's built-in feature importance.

Open `03_decision_tree`. The first cell runs the data notebook:

```python
%run ./01_data_prep
```

Then run the training cell:

```python
import time
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.classification import DecisionTreeClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.tuning import CrossValidator, TrainValidationSplit, ParamGridBuilder
import os
os.environ["SPARKML_TEMP_DFS_PATH"] = "/Volumes/workspace/default/cfpb_project/sparkml_tmp"
dbutils.fs.mkdirs(os.environ["SPARKML_TEMP_DFS_PATH"])
# Pipeline is refitted within each fold, so test data do not fit the encoders.
indexed = [c + "_idx" for c in categories]
indexer = StringIndexer(inputCols=categories, outputCols=indexed, handleInvalid="keep")
assembler = VectorAssembler(inputCols=indexed, outputCol="features")
cardinalities = train.agg(*[F.countDistinct(c).alias(c) for c in categories]).first().asDict()
max_bins = max(32, max(cardinalities.values()) + 2)
print("Training category counts:", cardinalities, "maxBins:", max_bins, flush=True)
dt = DecisionTreeClassifier(labelCol="label", featuresCol="features", seed=42, minInstancesPerNode=20, maxBins=max_bins)
pipeline = Pipeline(stages=[indexer, assembler, dt])
grid = ParamGridBuilder().addGrid(dt.maxDepth, [4, 6]).build()
# Positive class is 1 (not timely). Probability, not predicted class, is used for AUC.
roc = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="probability", metricName="areaUnderROC")
pr = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="probability", metricName="areaUnderPR")
cv = CrossValidator(estimator=pipeline, estimatorParamMaps=grid, evaluator=roc, numFolds=3, seed=42, parallelism=1)
tvs = TrainValidationSplit(estimator=pipeline, estimatorParamMaps=grid, evaluator=roc, trainRatio=0.8, seed=42, parallelism=1)
results = []
models = {}
for method, tuner in [("Cross Validation", cv), ("TrainValidationSplit", tvs)]:
    print("STARTING:", method, flush=True)
    fit_start = time.perf_counter()
    tuned = tuner.fit(train)
    fit_seconds = time.perf_counter() - fit_start
    best = tuned.bestModel
    models[method] = best
    eval_start = time.perf_counter()
    predicted = best.transform(test)
    counts = {(float(r.label), float(r.prediction)): r["count"] for r in predicted.groupBy("label", "prediction").count().collect()}
    tp = counts.get((1.0, 1.0), 0)
    fp = counts.get((0.0, 1.0), 0)
    fn = counts.get((1.0, 0.0), 0)
    tn = counts.get((0.0, 0.0), 0)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    auc = roc.evaluate(predicted)
    auc_pr = pr.evaluate(predicted)
    eval_seconds = time.perf_counter() - eval_start
    row = {"Model": "Decision Tree", "Method": method, "Precision_class1": float(precision), "Recall_class1": float(recall), "F1_class1": float(f1), "ROC_AUC": float(auc), "PR_AUC": float(auc_pr), "Accuracy": float((tp+tn)/(tp+tn+fp+fn)), "Fit_and_tuning_seconds": float(fit_seconds), "Evaluation_seconds": float(eval_seconds), "Best_maxDepth": int(best.stages[-1].getMaxDepth())}
    results.append(row)
    print(row, flush=True)
    print("Confusion matrix counts: TP, FP, FN, TN =", tp, fp, fn, tn)
    print("Always-timely baseline accuracy:", (tn+fp)/(tp+tn+fp+fn))
    if method == "Cross Validation":
        print("Mean validation ROC AUC by grid:", list(zip([4, 6], tuned.avgMetrics)))
    else:
        print("Validation ROC AUC by grid:", list(zip([4, 6], tuned.validationMetrics)))

result_df = spark.createDataFrame(results)
display(result_df.select("Model", "Method", "Precision_class1", "Recall_class1", "ROC_AUC", "PR_AUC", "F1_class1", "Accuracy", "Fit_and_tuning_seconds", "Evaluation_seconds", "Best_maxDepth"))
result_df.toPandas().to_csv(folder + "decision_tree_results.csv", index=False)
# Explain the CV model; the held-out test set is not used to tune parameters.
cv_model = models["Cross Validation"]
weights = cv_model.stages[-1].featureImportances
importance = {c: float(weights[i]) for i, c in enumerate(categories)}
importance_df = spark.createDataFrame([(c, float(v)) for c, v in importance.items()], ["Feature", "Tree_importance"]).orderBy(F.desc("Tree_importance"))
display(importance_df)
importance_df.toPandas().to_csv(folder + "decision_tree_feature_importance.csv", index=False)
print("Importance describes this fitted tree, not causal effects.")
print("Results saved in:", folder)
```

Then run this cell to check the chosen depth, print the confusion matrices, and print the tree rules:

```python
print('Both methods picked depth 6, so the refit final model is the same.' if all(m.stages[-1].getMaxDepth()==6 for m in models.values()) else 'Selected depths changed: inspect the results before updating slides.')
for method, model in models.items():
    print(method)
    model.transform(test).groupBy('label','prediction').count().orderBy('label','prediction').show()
print(models['Cross Validation'].stages[-1].toDebugString[:5000])
```

Expected result: both tuning methods choose depth 6. On the test set the tree has 99.56% precision, 7.90% recall, ROC AUC 0.887, and PR AUC 0.319 (TP = 1,826, FP = 8, FN = 21,280). CrossValidator takes about 2.4 times as long as TrainValidationSplit. Accuracy is 99.46%, which is barely above the 99.41% you would get by always predicting "timely," so do not use accuracy to judge this model.

## Step 5: Improve and analyze the decision tree (`04_decision_tree_experiments`)

This step tries to catch more late responses and explains what the tree learned. Open `04_decision_tree_experiments` and run the cells in order. The first cell runs the baseline notebook:

```python
%run ./03_decision_tree
```

### 5.1 Helper functions

This cell defines the class weights, the company grouping (top 200 companies plus "other"), the pipeline builder, and the metric functions.

```python
import json, time, os, re
import pandas as pd
import numpy as np
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.classification import DecisionTreeClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.tuning import CrossValidator, TrainValidationSplit, ParamGridBuilder
from pyspark.ml.functions import vector_to_array

outdir = folder + 'decision_tree_revision/'
os.makedirs(outdir, exist_ok=True)
os.environ['SPARKML_TEMP_DFS_PATH'] = folder + 'sparkml_tmp'
dbutils.fs.mkdirs(os.environ['SPARKML_TEMP_DFS_PATH'])

def save_rows(name, rows):
    pd.DataFrame(rows).to_csv(outdir + name + '.csv', index=False)
    print(name, flush=True)
    display(pd.DataFrame(rows))

def group_companies(fit_data, *other_data):
    top = [r.company for r in fit_data.groupBy('company').count().orderBy(F.desc('count'), F.asc('company')).limit(200).collect()]
    def apply(x):
        return x.withColumn('company', F.when(F.col('company').isin(top), F.col('company')).otherwise('__OTHER_COMPANY__'))
    return [apply(x) for x in (fit_data,) + other_data], top

def with_weights(x):
    r = x.agg(F.avg('label').alias('pos')).first()
    pos = float(r.pos)
    assert 0 < pos < 1, 'Both classes are required.'
    return x.withColumn('w', F.when(F.col('label') == 1, 1-pos).otherwise(pos)), pos

def make_pipeline(x, weighted=False, depth=6, leaf=20):
    idx = [c + '_idx' for c in categories]
    cards = x.agg(*[F.countDistinct(c).alias(c) for c in categories]).first().asDict()
    dt = DecisionTreeClassifier(labelCol='label', featuresCol='features', seed=42,
        maxDepth=int(depth), minInstancesPerNode=int(leaf), maxBins=max(32, max(cards.values())+2))
    if weighted:
        dt = dt.setWeightCol('w')
    pipe = Pipeline(stages=[StringIndexer(inputCols=categories, outputCols=idx, handleInvalid='keep'),
        VectorAssembler(inputCols=idx, outputCol='features'), dt])
    return pipe, dt

pr_eval = BinaryClassificationEvaluator(labelCol='label', rawPredictionCol='probability', metricName='areaUnderPR')
roc_eval = BinaryClassificationEvaluator(labelCol='label', rawPredictionCol='probability', metricName='areaUnderROC')

def metrics(pred, threshold=0.5):
    p = pred.withColumn('p1', vector_to_array('probability')[1])
    q = F.col('p1') >= float(threshold)
    r = p.agg(F.sum((q & (F.col('label') == 1)).cast('long')).alias('TP'),
              F.sum((q & (F.col('label') == 0)).cast('long')).alias('FP'),
              F.sum((~q & (F.col('label') == 1)).cast('long')).alias('FN'),
              F.sum((~q & (F.col('label') == 0)).cast('long')).alias('TN')).first().asDict()
    r = {k: int(v or 0) for k,v in r.items()}
    tp, fp, fn, tn = (r[k] for k in ['TP','FP','FN','TN'])
    pre, rec = tp/max(tp+fp, 1), tp/max(tp+fn, 1)
    r.update(Threshold=float(threshold), Precision_class1=pre, Recall_class1=rec,
             F1_class1=2*pre*rec/max(pre+rec, 1e-15), F2_class1=5*pre*rec/max(4*pre+rec,1e-15),
             Accuracy=(tp+tn)/max(tp+fp+fn+tn,1), ROC_AUC=float(roc_eval.evaluate(p)), PR_AUC=float(pr_eval.evaluate(p)))
    return r

def threshold_grid(pred):
    # One aggregate job covers all thresholds; AUC does not depend on a cutoff.
    p = pred.withColumn('p1', vector_to_array('probability')[1])
    expr = []
    levels = [0.1,0.2,0.3,0.5,0.7]
    for i,t in enumerate(levels):
        q = F.col('p1') >= t
        for name, cond in [('tp',q & (F.col('label')==1)), ('fp',q & (F.col('label')==0)), ('fn',~q & (F.col('label')==1))]:
            expr.append(F.sum(cond.cast('long')).alias(f'{name}{i}'))
    r=p.agg(*expr).first().asDict()
    rows=[]
    for i,t in enumerate(levels):
        tp,fp,fn=(int(r[f'{k}{i}'] or 0) for k in ['tp','fp','fn'])
        pre,rec=tp/max(tp+fp,1),tp/max(tp+fn,1)
        rows.append(dict(Threshold=t,TP=tp,FP=fp,FN=fn,Precision_class1=pre,Recall_class1=rec,
            F2_class1=5*pre*rec/max(4*pre+rec,1e-15)))
    return rows
```

### 5.2 Save the baseline rules and confusion matrix

This cell saves the baseline tree's confusion matrix, its full if-then rules, and the mapping from category index to category name, so you can read which companies and products the tree splits on.

```python
# Keep baseline raw counts and complete readable rule text.
baseline_diagnostics=[]
for name, model in models.items():
    row = dict(Experiment='original baseline', Method=name, **metrics(model.transform(test)))
    baseline_diagnostics.append(row)
save_rows('baseline_confusion_matrix', baseline_diagnostics)
baseline_model=models['Cross Validation']
rules=baseline_model.stages[-1].toDebugString
with open(outdir+'baseline_tree_rules.txt','w') as f: f.write(rules)
indexer_model=baseline_model.stages[0]
labels_by_feature={c:list(v) for c,v in zip(categories,indexer_model.labelsArray)}
with open(outdir+'baseline_category_mapping.json','w') as f: json.dump(labels_by_feature,f,indent=2)
print('BASELINE TOP RULES\n'+rules[:5000], flush=True)
```

### 5.3 Weighted tree with a validation-chosen cutoff

This cell splits the training data again into a development part and a validation part. It tunes a weighted tree over maximum depth {4, 6, 8, 10, 12} and minimum instances per node {1, 20, 100} with both CrossValidator and TrainValidationSplit, using PR AUC. It then picks the probability cutoff with the best F2 score on the validation part. The test set is used only once, at the end.

```python
# Threshold validation remains outside BOTH CV and TVS candidate selection.
inner=train.withColumn('_v',F.pmod(F.xxhash64('complaint_id',F.lit(314159)),F.lit(10)))
dev_fit=inner.filter('_v < 8').drop('_v')
dev_valid=inner.filter('_v >= 8').drop('_v')
(grouped_fit, grouped_valid, grouped_test), top200 = group_companies(dev_fit,dev_valid,test)
weighted_fit, pos = with_weights(grouped_fit)
with open(outdir+'improved_top200_companies.json','w') as f: json.dump(top200,f,indent=2)
print('DEV FIT / VALID:',dev_fit.count(),dev_valid.count(),'positive prevalence:',pos,flush=True)
improved_pipe, improved_dt=make_pipeline(weighted_fit,weighted=True)
grid=ParamGridBuilder().addGrid(improved_dt.maxDepth,[4,6,8,10,12]).addGrid(improved_dt.minInstancesPerNode,[1,20,100]).build()
choices=[]
candidate_models={}
for method, tuner in [
    ('CV',CrossValidator(estimator=improved_pipe,estimatorParamMaps=grid,evaluator=pr_eval,numFolds=3,seed=42,parallelism=1)),
    ('TVS',TrainValidationSplit(estimator=improved_pipe,estimatorParamMaps=grid,evaluator=pr_eval,trainRatio=0.8,seed=42,parallelism=1))]:
    print('START expanded weighted grouped grid',method,flush=True)
    started=time.perf_counter()
    tuned=tuner.fit(weighted_fit)
    seconds=time.perf_counter()-started
    candidate_models[method]=tuned.bestModel
    scores=tuned.avgMetrics if method=='CV' else tuned.validationMetrics
    save_rows('grid_'+method,[dict(maxDepth=int(g[improved_dt.maxDepth]),minInstancesPerNode=int(g[improved_dt.minInstancesPerNode]),
        validation_PR_AUC=float(v)) for g,v in zip(grid,scores)])
    validation=tuned.bestModel.transform(grouped_valid)
    row=dict(Method=method,Fit_and_tuning_seconds=seconds,Selection_partition='dev_valid within train',
        Best_maxDepth=tuned.bestModel.stages[-1].getMaxDepth(),
        Best_minInstancesPerNode=tuned.bestModel.stages[-1].getMinInstancesPerNode(),**metrics(validation))
    choices.append(row)
    save_rows('improved_validation_comparison',choices)
winner=max(choices,key=lambda r:(r['PR_AUC'], -r['Fit_and_tuning_seconds']))
improved_model=candidate_models[winner['Method']]
validation_pred=improved_model.transform(grouped_valid)
threshold_rows=threshold_grid(validation_pred)
save_rows('threshold_validation',threshold_rows)
chosen=max(threshold_rows,key=lambda r:(r['F2_class1'],r['Precision_class1'],r['Threshold']))
chosen_threshold=chosen['Threshold']
print('Threshold objective: highest validation F2 (recall has greater weight). Selected:',chosen_threshold,flush=True)
final_rows=[]
for threshold in sorted(set([0.5,chosen_threshold])):
    final_rows.append(dict(Experiment='weighted + top200 + expanded grid',Method=winner['Method'],
        Test_partition='original untouched ID hash test',Best_maxDepth=winner['Best_maxDepth'],
        Best_minInstancesPerNode=winner['Best_minInstancesPerNode'],**metrics(improved_model.transform(grouped_test),threshold)))
save_rows('improved_test_results',final_rows)
# No refit after threshold selection: the identical frozen model produces validation and test probabilities.
```

Expected result: both tuning methods choose `maxDepth = 12` and `minInstancesPerNode = 20`; TrainValidationSplit takes about 501 s and CrossValidator about 1,275 s. The selected cutoff is 0.7 (the largest value in the grid). On the test set the weighted tree flags 260,100 complaints (6.6%) and reaches 90.86% recall at 8.07% precision, with ROC AUC 0.952 and PR AUC 0.300.

### 5.4 Train on older years and test on 2025 and later

```python
# Fixed-hyperparameter temporal stress test. Never choose its parameters from later years.
older=data.filter(F.year('date_received')<=2023).drop('split_bucket')
year2024=data.filter(F.year('date_received')==2024).drop('split_bucket')
future=data.filter(F.year('date_received')>=2025).drop('split_bucket')
temporal_counts=dict(fit_through_2023=older.count(),validation_2024=year2024.count(),test_2025_onward=future.count(),
    missing_date=data.filter(F.col('date_received').isNull()).count())
print('TEMPORAL COUNTS',temporal_counts,flush=True)
if all(temporal_counts[k]>0 for k in ['fit_through_2023','validation_2024','test_2025_onward']):
    (ot,ov,of),_ = group_companies(older,year2024,future)
    ow,_=with_weights(ot)
    op,_=make_pipeline(ow,weighted=True,depth=6,leaf=20)
    tm=op.fit(ow)
    temporal_thresholds=threshold_grid(tm.transform(ov))
    save_rows('temporal_threshold_validation',temporal_thresholds)
    tt=max(temporal_thresholds,key=lambda r:(r['F2_class1'],r['Precision_class1'],r['Threshold']))['Threshold']
    all_old=data.filter(F.year('date_received')<=2024).drop('split_bucket')
    (at,af),_ = group_companies(all_old,future)
    aw,_=with_weights(at)
    ap,_=make_pipeline(aw,weighted=True,depth=6,leaf=20)
    started=time.perf_counter(); temporal_model=ap.fit(aw); temporal_seconds=time.perf_counter()-started
    save_rows('temporal_test',[dict(Train_period='through 2024',Test_period='2025 onward',
        Depth=6,Leaf=20,Fit_seconds=temporal_seconds,**metrics(temporal_model.transform(af),tt),**temporal_counts)])
else:
    print('Temporal test skipped: at least one required period is empty.',flush=True)
```

Expected result: on the 12,447,002 complaints from 2025 onward, ROC AUC stays at about 0.949, but recall falls to about 69.5% and PR AUC to about 0.092. Part of the PR AUC drop happens because late responses are rarer from 2025 on (0.42% vs. 0.87% before), so the result suggests, but does not prove, that the patterns shift over time.

### 5.5 Scalability test

This cell times the same tree on 25%, 50%, and 100% of the development training data, three times each.

```python
# End-to-end fits on equal-protocol, seeded fractions; one warm-up is excluded.
# Counts are materialized first; encoding + fitting are in the measured interval.
scale_rows=[]
warm=weighted_fit.sample(False,0.02,42)
warm_pipe,_=make_pipeline(weighted_fit,True,6,20)
warm_pipe.fit(warm)
for fraction in [0.25,0.5,1.0]:
    sub=weighted_fit if fraction==1.0 else weighted_fit.sample(False,fraction,42)
    n=sub.count()
    for repeat in range(3):
        sp,_=make_pipeline(weighted_fit,True,6,20)
        started=time.perf_counter(); fitted=sp.fit(sub); seconds=time.perf_counter()-started
        scale_rows.append(dict(Fraction=fraction,Rows=n,Repeat=repeat+1,Fit_seconds=seconds,Depth=6,Leaf=20,
            Timing_scope='encoding and fit; category-count setup excluded',Source='dev_fit, weighted, top200 grouping'))
        save_rows('scalability',scale_rows)
```

Expected result: median training times of about 10.6 s (3,150,009 rows), 17.4 s (6,301,743 rows), and 30.5 s (12,599,614 rows), so four times as much data takes only about 2.9 times as long.

### 5.6 Permutation feature importance

This cell shuffles one feature at a time in a fixed test sample of about 100,000 rows (99,656 rows with 571 late complaints in our run) and measures how much the PR AUC drops. A bigger drop means the feature matters more.

```python
# Seeded marginal permutation importance, scored by PR AUC on a fixed test sample.
# This is a self-contained implementation, not a claim to have executed an unavailable lab module.
sample_fraction=min(1.0,100000/max(test_n,1))
sample_pdf=grouped_test.select('complaint_id',*categories,'label').sample(False,sample_fraction,42).toPandas()
assert sample_pdf['label'].nunique()==2, 'Permutation sample needs both labels.'
base_pr=float(pr_eval.evaluate(improved_model.transform(spark.createDataFrame(sample_pdf))))
perm_rows=[]
for c in categories:
    for repeat in range(3):
        altered=sample_pdf.copy()
        rng=np.random.default_rng(42+repeat)
        altered[c]=rng.permutation(altered[c].to_numpy())
        score=float(pr_eval.evaluate(improved_model.transform(spark.createDataFrame(altered))))
        perm_rows.append(dict(Feature=c,Repeat=repeat+1,Baseline_PR_AUC=base_pr,Permuted_PR_AUC=score,
            PR_AUC_drop=base_pr-score,Sample_rows=len(sample_pdf),Sample_positives=int(sample_pdf.label.sum()),
            Model='validation-selected improved tree',Method='marginal feature permutation; seeds 42,43,44'))
    save_rows('permutation_importance',perm_rows)
summary=pd.DataFrame(perm_rows).groupby('Feature').PR_AUC_drop.agg(['mean','std']).sort_values('mean',ascending=False)
summary.to_csv(outdir+'permutation_importance_summary.csv')
display(summary)
print('FINISHED ALL EXPERIMENTS. Outputs:',outdir,flush=True)
```

Expected result: the weighted tree scores a PR AUC of about 0.283 on the sample. Shuffling company drops it by about 0.274 (to about 0.009), followed by sub-product (0.045), product (0.044), issue (0.023), and sub-issue (0.018); state and submission channel barely matter.

## Step 6: Visualization

This step charts the saved results: permutation importance with error bars, and how precision, recall, and F2 change with the cutoff on the validation data. Run it in a new cell at the end of `04_decision_tree_experiments` (it uses the `folder` variable from `01_data_prep`). The chart is also saved to the volume as `decision_tree_charts.png`.

```python
import pandas as pd
import matplotlib.pyplot as plt

outdir = folder + 'decision_tree_revision/'
imp = pd.read_csv(outdir + 'permutation_importance_summary.csv').sort_values('mean')
thr = pd.read_csv(outdir + 'threshold_validation.csv')

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].barh(imp['Feature'], imp['mean'], xerr=imp['std'], color='#1b64be', capsize=3)
axes[0].set_title('Permutation importance (mean drop in PR AUC)', loc='left', fontweight='bold')
axes[0].set_xlabel('Drop in PR AUC when the feature is shuffled')
for name, color in [('Recall_class1', '#1b64be'), ('Precision_class1', '#0aa68a'), ('F2_class1', '#e8a817')]:
    axes[1].plot(thr['Threshold'], thr[name], marker='o', color=color, label=name.replace('_class1', ''))
axes[1].set_title('Validation precision, recall, and F2 by cutoff', loc='left', fontweight='bold')
axes[1].set_xlabel('Probability cutoff for "late"')
axes[1].set_ylim(0, 1.05)
axes[1].legend(frameon=False)
for ax in axes:
    ax.spines[['top', 'right']].set_visible(False)
plt.tight_layout()
plt.savefig(outdir + 'decision_tree_charts.png', dpi=200)
plt.show()
```

Expected result: company has by far the longest bar, and as the cutoff rises from 0.1 to 0.7, precision rises from about 4% to 8%, recall falls from about 96% to 91%, and F2 rises from about 0.17 to 0.30.

## Results Summary

Decision tree results on the 3,935,132-row test set (late rate 0.59%):

| Model | Tuning | Cutoff | Precision | Recall | ROC AUC | PR AUC | Fit time (s) |
|---|---|---|---|---|---|---|---|
| Baseline Decision Tree (depth 6) | CrossValidator | 0.5 | 99.56% | 7.90% | 0.887 | 0.319 | 221.8 |
| Baseline Decision Tree (depth 6) | TrainValidationSplit | 0.5 | 99.56% | 7.90% | 0.887 | 0.319 | 91.9 |
| Weighted Decision Tree (depth 12, top 200 companies) | TrainValidationSplit (CV chose the same settings) | 0.5 | 6.07% | 94.22% | 0.952 | 0.300 | 501.4 (CV: 1,274.6) |
| Weighted Decision Tree (depth 12, top 200 companies) | same model | 0.7 | 8.07% | 90.86% | 0.952 | 0.300 | |
| Weighted tree trained through 2024, tested on 2025+ | fixed depth 6 | 0.7 | 7.15% | 69.54% | 0.949 | 0.092 | 19.6 |

Baseline accuracy is 99.46%, barely above the 99.41% from always predicting "timely," which is why the tutorial uses precision, recall, and PR AUC. The 2025+ test set has a 0.42% late rate, so its no-skill PR AUC is 0.0042.

## References

1. Consumer Financial Protection Bureau, Consumer Complaint Database: https://www.consumerfinance.gov/data-research/consumer-complaints/
2. Data download: https://files.consumerfinance.gov/ccdb/complaints.csv.zip
3. Decision tree GitHub repository: https://github.com/Daniel-051/CIS5560-CFPB-Decision-Tree
4. Team GitHub repository: https://github.com/kejiewang415-coder/kejie
5. Apache Spark 4.2.0 MLlib, Classification and regression: https://spark.apache.org/docs/4.2.0/ml-classification-regression.html
6. Apache Spark 4.2.0 MLlib, ML tuning: https://spark.apache.org/docs/4.2.0/ml-tuning.html
