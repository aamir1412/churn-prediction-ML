from databricks.feature_engineering import FeatureEngineeringClient, FeatureLookup
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import col


def get_training_df(
    spark: SparkSession,
    src_table: str,
    feature_table: str = "telco_dev.churn_gld.customer_features",
    pk_col: str = "customer_id",
    label_col: str = "churn",
    feature_names: list[str] | None = None,
    fe_client: FeatureEngineeringClient | None = None,
) -> tuple[DataFrame, object]:
    """Assemble a Unity Catalog Feature Engineering training DataFrame while keeping PK.

    Args:
        spark: Active SparkSession used to read the source label spine.
        src_table: Source label spine table (e.g., "telco_dev.churn_slv.customer_slv").
        feature_table: Unity Catalog feature table to join against.
        pk_col: Primary key / lookup column kept for downstream group-aware or stratified splits.
        label_col: Target column name; rows with NULL labels are filtered out.
        feature_names: Optional explicit list of feature columns to pull (avoids collisions).
        fe_client: Optional pre-initialized FeatureEngineeringClient instance.

    Returns:
        Tuple of (train_df, training_set) so you can pass training_set into
        fe.log_model(..., training_set=training_set) for UC lineage.
    """
    fe = fe_client or FeatureEngineeringClient()

    # 1. Read label spine (PK + non-null target-> is training data) so downstream group/stratified splits stay intact
    spine_df = (
        spark.read.table(src_table)
        .select(pk_col, label_col)
        .filter(col(label_col).isNotNull())
    )

    # 2. Define FeatureLookup against the UC feature table (optionally scoped to feature_names)
    lookup = FeatureLookup(
        table_name=feature_table,
        lookup_key=pk_col,
        feature_names=feature_names,
    )

    # 3. Create TrainingSet without excluding pk_col so it remains available for split logic
    training_set = fe.create_training_set(
        df=spine_df,
        feature_lookups=[lookup],
        label=label_col,
    )

    # 4. Materialize the joined training DataFrame
    train_df = training_set.load_df()
    return train_df, training_set