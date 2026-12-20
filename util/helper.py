# Check if infer dataset has same ratio as original dataset - Stratified sampling for imbalanced label class
from pyspark.sql.functions import col, count, lit, sum as spark_sum, when, round, first

# Method to get churn label ratios for a DataFrame
def churn_ratios(data_df, df_name: str, target_col: str = "Churn"):
    """Return total, Yes/No counts, Yes/No ratios, and Yes:No ratio for a DataFrame."""
    yes_cnt = spark_sum(when(col(target_col) == "Yes", 1).otherwise(0))
    no_cnt = spark_sum(when(col(target_col) == "No", 1).otherwise(0))
    total_cnt = count("*")

    return data_df.withColumn("dataset", lit(df_name)).agg(
        first("dataset").alias("dataset"),
        total_cnt.alias("total"),
        yes_cnt.alias("yes_count"),
        no_cnt.alias("no_count"),
        round((yes_cnt / total_cnt), 2).alias("yes_total_ratio"),
        round((no_cnt / total_cnt), 2).alias("no_total_ratio"),
        round((yes_cnt / when(no_cnt != 0, no_cnt)), 2).alias("yes_no_ratio"),
    )