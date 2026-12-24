# 🎯 End-to-End Customer Churn Prediction (MLOps on Databricks)

**Spark ML · MLflow · Optuna · Feature Store · Medallion Architecture · Unity Catalog · Auto Loader · Structured Streaming · Databricks AI/BI Dashboard**

An end-to-end **Telco Customer Churn** system on **Databricks** that flags at-risk customers before they cancel. It combines incremental data pipelines (`Bronze → Silver → Gold`), a shared **Unity Catalog Feature Store**, leakage-free model training (`RF` / `GBT`) with on-demand **Optuna** tuning, automatic `@champion` promotion, repeatable batch scoring, and an **AI/BI Dashboard**.

---

## 💡 Business Value

* **Proactive retention:** Ranks active accounts into risk bands (`50–60%`, `60–70%`, `70–80%`) for targeted outreach.
* **Single source of truth:** Training and scoring share the same feature backbone, cutting drift and duplicate code.
* **Latest snapshot:** `1,568` scored customers (`77.81%` retained, `22.19%` churned).

---

## ⚙️ How It Works

1. **Bronze (Ingest):** Auto Loader incrementally and idempotently reads new training and scoring files from UC Volumes with schemas and audit columns.
2. **Silver (Clean):** Spark Structured Streaming (`availableNow=True`) incrementally and idempotently reads and standardizes columns, deduplicates on `customer_id`, and adds metadata.
3. **Gold (Features):** Saves `customer_features` into the UC Feature Store (`churn` excluded to prevent leakage).
4. **Train, Promote & Score:**
   * **Train:** Fits `rf` or `gbt` (optional Optuna HPO), logs the feature pipeline + model to MLflow, compares the last `3` runs on **PR-AUC (`areaUnderPR`)**, and promotes the winner to `@champion`.
   * **Score:** Loads `@champion` and its matching features engineering pipeline, scores unlabelled customers, and writes predictions to Delta with lineage (`_model_version`, `_model_run_id`, `_score_ts`, `_churn_probability`, `prediction`).

---

## 🧰 Tech Stack

* **Platform:** Databricks
* **Governance & Storage:** Unity Catalog (Delta tables, Volumes, Feature Store, Model Registry)
* **Data Pipelines:** PySpark, SQL, Python, Auto Loader, Spark Structured Streaming
* **ML & Tuning:** `Spark ML` (*Random Forest, GBT, Logistic Regression*), Optuna (`TPESampler`), `MLflow` (Models/Optuna-HPO/Features Engineering tracking and logging)
* **Jobs & BI Report:** Serverless Databricks Workflows/Jobs, Databricks AI/BI Dashboards

---

## 📁 Project Structure


```text
churn-prediction-ML/
├── _Churn_Prediction_AI_BI_dbx_dashboard.png   # AI/BI Dashboard snapshot
├── _gbt_confusion_matrix.png                   # Confusion Matrix GBT
├── _rf_confusion_matrix.png                    # Confusion Matrix RF
├── Project_Documentation.ipynb                 # Project notes & roadmap
├── exploration/
│   ├── 01_dataset_prep.ipynb                   # Stratified split & batch simulation
│   ├── 02_eda_distributions_outliers.ipynb     # Stats/Summary, nulls/blanks, histograms, guardrails
│   └── 03_models_exploration.ipynb             # LR weights/Coeff, SHAP, correlation matrix
├── jobs/
│   ├── all_jobs.png                            # All scheduled Databricks Workflows/Jobs
│   ├── churn_prediction_job.png                # Weekday batch scoring job
│   ├── elt_customers_job.png                   # Feature ELT DAG
│   ├── jobs_snapshot.ipynb                     # Job config & run snapshots
│   └── model_training_job.png                  # Weekend training & @champion promotion
├── report_n_snapshot/
│   ├── features_correlation_matrix.png         # Feature correlation heatmap (EDA)
│   ├── gbt_model_artifact.png                  # Logged GBT pipeline + model tree
│   ├── gbt_model_versions.png                  # GBT UC registry versions & aliases
│   ├── gbt_training_metrics.png                # GBT train/test PR-AUC runs
│   ├── optuna_hpo_gbt_trials.png               # Optuna GBT tuning trials
│   ├── optuna_hpo_rf_trials.png                # Optuna RF tuning trials
│   ├── prediction_review.ipynb                 # Scored customer & risk-band review
│   ├── rf_model_artifact.png                   # Logged RF pipeline + model tree
│   ├── rf_model_versions.png                   # RF UC registry versions & aliases
│   ├── rf_training_metrics.png                 # RF train/test PR-AUC runs
│   └── SHAP_features_importance.png            # SHAP feature importance plot
├── src/
│   ├── feature_elt/
│   │   ├── 01a_ingest_training_customer_brz.ipynb
│   │   ├── 01b_ingest_scoring_customer_brz.ipynb
│   │   ├── 02_refine_customer_slv.ipynb
│   │   └── 03_load_customer_feat_gld.ipynb
│   ├── scoring/
│   │   └── churn_prediction.ipynb              # @champion load, scoring & Delta output
│   └── training/
│       └── model_training.ipynb                # Parameterized rf/gbt, is_hpo, dual log, @champion
└── util/
    ├── __init__.py
    ├── add_metadata.py                         # Audit columns & batch UUIDs
    ├── feat_store_io.py                        # UC FeatureLookup helpers
    ├── features_prep.py                        # Pruning, sparse-row drop & stratified split/CV
    ├── helper.py                               # Class-ratio & shared helpers
    ├── schemas.py                              # Explicit StructTypes
    └── transformations.py                      # Normalization, encoding & vectorization

```

---

## 🛡️ Engineering Highlights

* **Leakage-free parity:** Saves and reuses the exact fitted `fe_prep_pipeline` across training and scoring.
* **Champion gate:** Auto-promotes `@champion` over the last `n=3` MLflow runs using `areaUnderPR`.
* **Safe retries:** Isolated streaming checkpoints and idempotent Delta read/writes prevent duplicates.
* **Runtime flexibility:** Parameterized via `model_family` (`rf`/`gbt`) and `is_hpo` (`true`/`false`).
* **Full lineage:** Tracks data, features, runs, models, and predictions in Unity Catalog.

---

## 🗓️ Schedules & Roadmap

* **Feature ELT:** `1_cust_churn_feat_elt` (incremental ingestion & feature updates)
* **Model Training:** `2_cust_churn_model_training` (weekends)
* **Batch Scoring:** `3_customer_churn_prediction` (weekdays)
* **v2 Roadmap:** Move jobs to **Databricks Asset Bundles (DABs)** and infrastructure to **Terraform**.
