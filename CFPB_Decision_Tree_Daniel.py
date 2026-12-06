# CFPB Decision Tree - Daniel Zhu

import os, zipfile, shutil, time
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.classification import DecisionTreeClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.tuning import CrossValidator, TrainValidationSplit, ParamGridBuilder
folder = "/Volumes/workspace/default/cfpb_project/"
zip_path = folder + "complaints.csv.zip"
csv_path = folder + "complaints.csv"
assert os.path.isfile(zip_path), "Upload complaints.csv.zip first."
if not os.path.isfile(csv_path):
    with zipfile.ZipFile(zip_path) as archive:
        with archive.open("complaints.csv") as source, open(csv_path, "wb") as target:
            shutil.copyfileobj(source, target, length=8 * 1024 * 1024)
print("CSV bytes:", os.path.getsize(csv_path))
raw = spark.read.options(header=True, inferSchema=False, multiLine=True, quote=chr(34), escape=chr(34), mode="FAILFAST").csv(csv_path)
print(raw.columns)
raw.groupBy("Timely response?").count().show()


# Labels and features, using complaint-time information only
rename = {"Complaint ID": "complaint_id", "Product": "product", "Sub-product": "sub_product", "Issue": "issue", "Sub-issue": "sub_issue", "Company": "company", "State": "state", "Submitted via": "submitted_via"}
categories = ["product", "sub_product", "issue", "sub_issue", "company", "state", "submitted_via"]
start = time.perf_counter()
data = raw.select(*[F.col(old).alias(new) for old, new in rename.items()], F.lower(F.trim(F.col("Timely response?"))).alias("response"))
data = data.filter(F.col("response").isin("yes", "no")).filter(F.col("complaint_id").isNotNull()).dropDuplicates(["complaint_id"])
data = data.withColumn("label", F.when(F.col("response") == "no", 1.0).otherwise(0.0)).drop("response")
data = data.fillna("Unknown", subset=categories)
for c in categories:
    data = data.withColumn(c, F.when(F.trim(F.col(c)) == "", "Unknown").otherwise(F.col(c)))
data = data.withColumn("split_bucket", F.pmod(F.xxhash64("complaint_id", F.lit(42)), F.lit(10)))
# Materialize cleaned data once for repeated training; never overwrite an existing table.
table_name = "workspace.default.cfpb_decision_tree_daniel_v1"
if not spark.catalog.tableExists(table_name):
    data.write.format("delta").mode("append").saveAsTable(table_name)
data = spark.table(table_name)
train = data.filter("split_bucket < 8").drop("split_bucket")
test = data.filter("split_bucket >= 8").drop("split_bucket")
print("0=timely, 1=not timely; all source rows considered, no training sample")
data.groupBy("label").count().show()
print("TRAIN")
train.groupBy("label").count().show()
print("TEST")
test.groupBy("label").count().show()
print("Preparation seconds:", round(time.perf_counter()-start, 2))
print("For fair team comparison, use the same source snapshot, features, split and positive class.")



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

