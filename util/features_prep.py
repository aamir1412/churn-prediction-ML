from pyspark.sql import DataFrame
from pyspark.sql.functions import col, rand, row_number, when
from pyspark.sql.window import Window


def prune_feature_cols(
    df: DataFrame,
    cols_to_drop: list[str] | None = None,
) -> DataFrame:
    """Drop specified columns (e.g., redundant/collinear columns, mostly-empty, leakage columns) if present."""
    if not cols_to_drop:
        return df
    
    df_cols = set(df.columns)
    present = [col for col in cols_to_drop if col in df_cols]
    return df.drop(*present) 


def drop_sparse_rows(df: DataFrame, thresh: int = 16) -> DataFrame:
    return df.na.drop(thresh=thresh)
 

def stratified_split(
    df: DataFrame,
    fractions: dict[str, float] | None = None,
    label_col: str = "churn",
    id_col: str = "customer_id",
    seed: int = 42,
) -> tuple[DataFrame, DataFrame]:
    
    fractions = fractions or {"Yes": 0.8, "No": 0.8}

    train_df = df.sampleBy(label_col, fractions=fractions, seed=seed)
    test_df = df.join(train_df.select(id_col).distinct(), on=id_col, how="left_anti")
    return train_df, test_df

def add_churn_label(df: DataFrame, label_col: str = "churn", out_col: str = "label") -> DataFrame:
    """Map Yes/No churn labels to 1.0/0.0."""
    return df.withColumn(out_col, when(col(label_col) == "Yes", 1.0).otherwise(0.0))


def prep_cv(df: DataFrame, label_col: str = "label", folds: int = 3, seed: int = 42) -> DataFrame:
    """Assign deterministic stratified fold IDs (0..folds-1) and cache once."""
    w = Window.partitionBy(label_col).orderBy(rand(seed))
    cv_df = df.withColumn("fold", (row_number().over(w) - 1) % folds).cache()
    cv_df.count()
    return cv_df

