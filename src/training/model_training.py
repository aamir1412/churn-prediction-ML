# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %pip install -q optuna

# COMMAND ----------

# MAGIC %pip install plotly

# COMMAND ----------

# MAGIC %pip install databricks-feature-engineering

# COMMAND ----------

from datetime import datetime, timezone
import os
import sys

import mlflow
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
import optuna
from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier, RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.sql.functions import col
import random

# Add repo root to sys.path so `util` modules can be imported in notebooks/jobs
root_dir = os.path.abspath(os.path.join(os.getcwd(), ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from util.feat_store_io import get_training_df
from util.features_prep import (
    add_churn_label,
    drop_sparse_rows,
    prep_cv,
    prune_feature_cols,
    stratified_split,
)
from util.helper import churn_ratios
from util.transformations import add_contract_ordinal

# COMMAND ----------

# dbutils.widgets.text("catalog", "telco_dev")
# dbutils.widgets.text("model_family", "rf")
# dbutils.widgets.text("is_hpo", "True")

# COMMAND ----------

# Notebook-wide parameters and UC/MLflow constants (single source of truth)
catalog = dbutils.widgets.get("catalog").strip()
model_family = dbutils.widgets.get("model_family").strip().lower()
assert model_family in {"rf", "gbt"}, f"Unsupported model_family: {model_family}"

is_hpo = dbutils.widgets.get("is_hpo").strip().lower() == "true"

SRC_TABLE = f"{catalog}.churn_slv.customer_slv"
FEATURE_TABLE = f"{catalog}.churn_gld.customer_features"

# Family-suffixed namespaces to eliminate RF vs. GBT collisions
UC_MODEL_NAME = f"{catalog}.churn_ml.churn_predictor_{model_family}"
HPO_EXP_NAME = f"/Shared/churn_model/hpo_{model_family}_exp"
HPO_DIR = f"/Workspace/Shared/churn_model/hpo_runs_{model_family}"
TRAIN_EXP_NAME = f"/Shared/churn_model/train_{model_family}_exp"
DFS_TMP = f"/Volumes/{catalog}/churn_ml/ml_temp_{model_family}"

os.makedirs(HPO_DIR, exist_ok=True)

SEED = 42
HPO_SEED = random.randint(1, 100)
N_HPO_TRIALS = 9
N_FOLDS = 3
TOP_N_HPO = 2
LATEST_N_MODEL_VERSIONS = 2

# COMMAND ----------

# Load training dataset with Unity Catalog feature-store lineage
train_df, training_set = get_training_df(
    spark,
    src_table=SRC_TABLE,
    feature_table=FEATURE_TABLE,
    pk_col="customer_id",
    label_col="churn",
)
train_df.limit(3).display()

# COMMAND ----------

# Stratified train/test split (80/20 per class)
train_split, test_split = stratified_split(
    df=train_df,
    label_col="churn",
    id_col="customer_id",
    fractions={"Yes": 0.8, "No": 0.8},
)

# Optional split-balance check (kept commented out for reference)
# train_ratio = churn_ratios(train_split, "train", target_col="Churn")
# test_ratio = churn_ratios(test_split, "test", target_col="Churn")
# split_ratio = train_ratio.unionByName(test_ratio)
# split_ratio.display()

# COMMAND ----------

# Prune high-missing columns and drop sparse rows from training set only
cols_to_drop = ["total_charges"]

train_pruned = prune_feature_cols(train_split, cols_to_drop)
train_prep = drop_sparse_rows(train_pruned, thresh=16)

test_prep = prune_feature_cols(test_split, cols_to_drop)

# COMMAND ----------

# Encode contract tenure ordinally to preserve commitment hierarchy
train_ord = add_contract_ordinal(train_prep)
test_ord = add_contract_ordinal(test_prep)

# COMMAND ----------

# Numeric and categorical feature groups for tree-based models (no OHE/scaling)
num_cols = ["senior_citizen", "tenure", "monthly_charges", "contract_ord"]
cat_cols = [
    "gender",
    "partner",
    "dependents",
    "phone_service",
    "multiple_lines",
    "internet_service",
    "online_security",
    "online_backup",
    "device_protection",
    "tech_support",
    "streaming_tv",
    "streaming_movies",
    "paperless_billing",
    "payment_method",
]
idx_cols = [f"{c}_idx" for c in cat_cols]
vec_input_col = idx_cols + num_cols

# Fit StringIndexer and VectorAssembler on training split only
tree_pipeline = Pipeline(
    stages=[
        StringIndexer(inputCols=cat_cols, outputCols=idx_cols, handleInvalid="keep"),
        VectorAssembler(inputCols=vec_input_col, outputCol="features", handleInvalid="keep"),
    ]
)
tree_model = tree_pipeline.fit(train_ord)

# Transform both splits using fitted pipeline
train_feat = tree_model.transform(train_ord)
test_feat = tree_model.transform(test_ord)

# COMMAND ----------

# Sanity-check engineered feature outputs
train_feat.limit(1).display()
train_feat.select("customer_id", "features", "churn").show(1)
test_feat.select("customer_id", "features", "churn").show(1)

# COMMAND ----------

# Prepare labeled feature sets and stratified k-fold CV splits
train_labeled = add_churn_label(train_feat).select("features", "label")
test_labeled = add_churn_label(test_feat).select("features", "label")

train_cv = prep_cv(train_labeled, label_col="label", folds=N_FOLDS, seed=SEED)
train_cv.limit(3).display()

# COMMAND ----------

# Family-suffixed namespaces to eliminate RF vs. GBT collisions  
print("model_family: ",model_family)
print("is_hpo: ", is_hpo)
print("\nHPO_EXP_NAME:", HPO_EXP_NAME) 
print("HPO_DIR:", HPO_DIR) 
print("HPO_SEED:", HPO_SEED) 
print("Number of HPO trials:", N_HPO_TRIALS) 
print("\nTop N HPO Studies range: ", TOP_N_HPO)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Hyperparameter Optimization via Optuna

# COMMAND ----------

# Optuna HPO (controlled by is_hpo and model_family widgets)
ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
trials_path = f"{HPO_DIR}/trials_{model_family}_{ts}.csv"

mlflow.set_experiment(HPO_EXP_NAME)
evaluator = BinaryClassificationEvaluator(
    labelCol="label",
    rawPredictionCol="rawPrediction",
    metricName="areaUnderPR",
)


def run_trial(df, build_model, evaluator, n_folds=3, n_trials=3, seed=SEED):
    def objective(trial):
        model = build_model(trial)

        scores = []
        for f in range(n_folds):
            train_fold = df.filter(col("fold") != f)
            val_fold = df.filter(col("fold") == f)

            fitted_model = model.fit(train_fold)
            preds = fitted_model.transform(val_fold)
            scores.append(evaluator.evaluate(preds))

        return sum(scores) / len(scores)

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(objective, n_trials=n_trials)
    return study


def rfc_builder(trial):
    return RandomForestClassifier(
        featuresCol="features",
        labelCol="label",
        numTrees=trial.suggest_int("numTrees", 75, 120),
        maxDepth=trial.suggest_int("maxDepth", 6, 12),
        minInstancesPerNode=trial.suggest_int("minInstancesPerNode", 1, 10),
        maxBins=64,
        seed=SEED,
    )


def gbt_builder(trial):
    return GBTClassifier(
        featuresCol="features",
        labelCol="label",
        maxIter=trial.suggest_int("maxIter", 20, 100),
        maxDepth=trial.suggest_int("maxDepth", 3, 8),
        stepSize=trial.suggest_float("stepSize", 0.01, 0.3, log=True),
        maxBins=64,
        seed=HPO_SEED,
    )

builders = {
    "rf": rfc_builder,
    "gbt": gbt_builder,
}

if is_hpo:
    study = run_trial(
        df=train_cv,
        build_model=builders[model_family],
        evaluator=evaluator,
        n_folds=N_FOLDS,
        n_trials=N_HPO_TRIALS,
        seed=SEED,
    )

    with mlflow.start_run(run_name=f"hpo_{model_family}_{ts}"):
        mlflow.set_tag("model_family", model_family)
        mlflow.log_params(study.best_params)
        mlflow.log_metric("pr_auc", study.best_value)
        study.trials_dataframe().to_csv(trials_path, index=False)
        mlflow.log_artifact(trials_path)

# COMMAND ----------

# Fetch best hyperparameters from recent finished HPO runs for this family
client = MlflowClient()
exp = client.get_experiment_by_name(HPO_EXP_NAME)
assert exp is not None, f"HPO experiment not found: {HPO_EXP_NAME}"

runs = client.search_runs(
    [exp.experiment_id],
    filter_string="attributes.status = 'FINISHED'",
    order_by=["attributes.start_time DESC"],
    max_results=TOP_N_HPO,
)
assert runs, f"No FINISHED runs found in {HPO_EXP_NAME}"

res = runs[0]
for run in runs:
    if run.data.metrics["pr_auc"] >= res.data.metrics["pr_auc"]:
        res = run

INT_PARAMS = {"numTrees", "maxDepth", "minInstancesPerNode", "maxIter"}
FLOAT_PARAMS = {"stepSize", "regParam", "elasticNetParam"}

best_params = {}
for k, v in res.data.params.items():
    if k in INT_PARAMS:
        best_params[k] = int(v)
    elif k in FLOAT_PARAMS:
        best_params[k] = float(v)
print(f"[{model_family}] best_params:", best_params)

# COMMAND ----------

print("UC_MODEL_NAME:", UC_MODEL_NAME)  
print("TRAIN_EXP_NAME:", TRAIN_EXP_NAME) 
print("Best model versions range:", LATEST_N_MODEL_VERSIONS)

# COMMAND ----------

# Fit final model, evaluate PR-AUC, and log dual artifacts to MLflow + UC
ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
run_dfs_tmp = f"{DFS_TMP}/run_{model_family}_{ts}"

if model_family == "rf": 
    final_model = RandomForestClassifier(
        featuresCol="features",
        labelCol="label",
        maxBins=64,
        seed=SEED,
        **best_params,
    )
    fitted_model = final_model.fit(train_labeled)
else:
    final_model = GBTClassifier(
        featuresCol="features",
        labelCol="label",
        maxBins=64,
        seed=SEED,
        **best_params,
    )
    fitted_model = final_model.fit(train_labeled)

train_pred = fitted_model.transform(train_labeled)
test_pred = fitted_model.transform(test_labeled)

train_pr_auc = evaluator.evaluate(train_pred)
test_pr_auc = evaluator.evaluate(test_pred)

# COMMAND ----------

# Feature Vectorization Pipeline and ML model logging and register
signature = infer_signature(
    test_labeled.select("features"),
    test_pred.select("rawPrediction", "probability", "prediction"),
)
fe_signature = infer_signature(
    train_ord.select(*cat_cols, *num_cols),
    train_feat.select(*idx_cols, "features"),
)

mlflow.set_experiment(TRAIN_EXP_NAME)
with mlflow.start_run(run_name=f"train_{model_family}_{ts}") as active_run:
    mlflow.set_tag("model_family", model_family)
    mlflow.log_params(best_params)
    mlflow.log_metrics({"train_pr_auc": train_pr_auc, "test_pr_auc": test_pr_auc})

    mlflow.spark.log_model(
        tree_model,
        artifact_path="fe_prep_pipeline",
        dfs_tmpdir=run_dfs_tmp,
        signature=fe_signature,
    )

    mlflow.spark.log_model(
        fitted_model,
        artifact_path="spark_model",
        dfs_tmpdir=run_dfs_tmp,
        signature=signature,
        registered_model_name=UC_MODEL_NAME,
    )

train_run_id = active_run.info.run_id

# COMMAND ----------

# Promote top-scoring recent model version within this family to @champion
model_versions = client.search_model_versions(f"name='{UC_MODEL_NAME}'")
recent_versions = sorted(model_versions, key=lambda mv: int(mv.version), reverse=True)[:LATEST_N_MODEL_VERSIONS]

best_mv = recent_versions[0]
best_score = client.get_run(best_mv.run_id).data.metrics.get("test_pr_auc", float("-inf"))

for mv in recent_versions:
    score = client.get_run(mv.run_id).data.metrics.get("test_pr_auc", float("-inf"))
    if score >= best_score:
        best_score = score
        best_mv = mv

client.set_registered_model_alias(
    name=UC_MODEL_NAME,
    alias="champion",
    version=best_mv.version,
)

# COMMAND ----------

best_run_data = client.get_run(best_mv.run_id).data
print(best_run_data.params, best_run_data.metrics)
print(best_mv.version)
