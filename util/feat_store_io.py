"""Unity Catalog Feature Engineering data-assembly helpers for churn training and batch scoring."""

from databricks.feature_engineering import FeatureEngineeringClient, FeatureLookup
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import col

DEFAULT_FEATURE_TABLE = "telco_dev.churn_gld.customer_features"
DEFAULT_SOURCE_TABLE = "telco_dev.churn_slv.customer_slv"


def get_training_df(
    spark: SparkSession,
    src_table: str = DEFAULT_SOURCE_TABLE,
    feature_table: str = DEFAULT_FEATURE_TABLE,
    pk_col: str = "customer_id",
    label_col: str = "churn",
    feature_names: list[str] | None = None,
    fe_client: FeatureEngineeringClient | None = None,
) -> tuple[DataFrame, object]:
    """Assemble a Unity Catalog Feature Engineering training DataFrame while keeping PK.

    Args:
        spark: Active SparkSession used to read the source label spine.
        src_table: Source label spine table containing primary keys and labels.
        feature_table: Unity Catalog feature table to join against.
        pk_col: Primary key / lookup column kept for downstream group or stratified splits.
        label_col: Target column name; rows with NULL labels are excluded.
        feature_names: Optional explicit list of feature columns to pull from the feature table.
        fe_client: Optional pre-initialized FeatureEngineeringClient instance.

    Returns:
        Tuple of (train_df, training_set) so training_set can be passed to
        fe.log_model(..., training_set=training_set) for UC lineage.
    """
    fe = fe_client or FeatureEngineeringClient()

    # Keep only labeled entities so training splits and evaluation metrics stay grounded.
    spine_df = (
        spark.read.table(src_table)
        .select(pk_col, label_col)
        .filter(col(pk_col).isNotNull() & col(label_col).isNotNull())
        .dropDuplicates([pk_col])
    )

    lookup = FeatureLookup(
        table_name=feature_table,
        lookup_key=pk_col,
        feature_names=feature_names,
    )

    # Preserve pk_col in the training set for downstream stratified/group splitting.
    training_set = fe.create_training_set(
        df=spine_df,
        feature_lookups=[lookup],
        label=label_col,
    )

    return training_set.load_df(), training_set


def get_scoring_df(
    spark: SparkSession,
    src_table: str = DEFAULT_SOURCE_TABLE,
    feature_table: str = DEFAULT_FEATURE_TABLE,
    pk_col: str = "customer_id",
    label_col: str = "churn",
    feature_names: list[str] | None = None,
    fe_client: FeatureEngineeringClient | None = None,
) -> DataFrame:
    """Assemble a Unity Catalog Feature Engineering DataFrame for unlabeled batch scoring.

    Args:
        spark: Active SparkSession used to read the source entity spine.
        src_table: Source spine table where rows with NULL labels require prediction.
        feature_table: Unity Catalog feature table to join against.
        pk_col: Primary key / lookup column preserved for output joins and traceability.
        label_col: Target column name used to filter for unlabeled scoring cohorts.
        feature_names: Optional explicit list of feature columns to pull from the feature table.
        fe_client: Optional pre-initialized FeatureEngineeringClient instance.

    Returns:
        Joined scoring DataFrame containing pk_col and the requested feature columns.
    """
    fe = fe_client or FeatureEngineeringClient()

    # Select unlabeled entities with valid, unique keys to prevent fan-out during lookup.
    spine_df = (
        spark.read.table(src_table)
        .filter(col(label_col).isNull() & col(pk_col).isNotNull())
        .select(pk_col)
        .dropDuplicates([pk_col])
    )

    lookup = FeatureLookup(
        table_name=feature_table,
        lookup_key=pk_col,
        feature_names=feature_names,
    )

    # Pass label=None for batch feature assembly without attaching a training target.
    scoring_set = fe.create_training_set(
        df=spine_df,
        feature_lookups=[lookup],
        label=None,
    )

    return scoring_set.load_df()