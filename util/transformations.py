
from pyspark.sql import DataFrame
from pyspark.sql.functions import col, trim, when

# Column Rename Function
def rename_cols(df: DataFrame, mapping: dict[str, str]) -> DataFrame:
    active = {k: v for k, v in mapping.items() if k in df.columns}
    return df.withColumnsRenamed(active) if active else df


# 1. Deterministic ordinal encoding for contract (snake_case)
def add_contract_ordinal(df):
    return df.withColumn(
        "contract_ord",
        when(trim(col("contract")) == "Month-to-month", 0.0)
        .when(trim(col("contract")) == "One year", 1.0)
        .when(trim(col("contract")) == "Two year", 2.0)
        .otherwise(-1.0),
    )