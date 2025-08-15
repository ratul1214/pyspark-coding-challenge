"""
Main PySpark pipeline to prepare training data for the transformer model.
"""

import argparse
from pyspark.sql import SparkSession
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src.utils import pad_sequence, get_most_recent_actions


def load_data(spark: SparkSession, input_path: str) -> dict:
    """
    Load raw data files from given path into Spark DataFrames.
    Returns a dictionary with all raw DataFrames.
    """
    data = {}
    data['impressions'] = spark.read.json(f"{input_path}/impressions.json")
    data['clicks'] = spark.read.csv(f"{input_path}/clicks.csv", header=True, inferSchema=True)
    data['addcarts'] = spark.read.csv(f"{input_path}/addcarts.csv", header=True, inferSchema=True)
    data['orders'] = spark.read.csv(f"{input_path}/orders.csv", header=True, inferSchema=True)
    return data


def unify_actions(clicks_df: DataFrame, addcarts_df: DataFrame, orders_df: DataFrame) -> DataFrame:
    """
    Combine clicks, add-to-cart, and previous orders into a single DataFrame
    with standardized columns: customer_id, item_id, action_type, timestamp
    """
    clicks = clicks_df.select(
        F.col("customer_id"),
        F.col("item_id"),
        F.lit(1).alias("action_type"),
        F.col("click_time").alias("timestamp")
    )

    addcarts = addcarts_df.select(
        F.col("customer_id"),
        F.col("config_id").alias("item_id"),
        F.lit(2).alias("action_type"),
        F.col("occurred_at").alias("timestamp")
    )

    orders = orders_df.select(
        F.col("customer_id"),
        F.col("config_id").alias("item_id"),
        F.lit(3).alias("action_type"),
        F.col("occurred_at").alias("timestamp")
    )

    unified_df = clicks.unionByName(addcarts).unionByName(orders)
    return unified_df


def build_training_inputs(data: dict, max_actions: int = 1000) -> DataFrame:
    """
    Build the final training input DataFrame.
    Returns DataFrame with columns: impressions (item_id), actions (array), action_types (array)
    """
    # Flatten impressions
    impressions_df = data['impressions'].withColumn("impression_item", F.explode("impressions")) \
        .select(
        "dt",
        "customer_id",
        F.col("impression_item.item_id").alias("item_id"),
        F.col("impression_item.is_order").alias("is_order")
    )

    # Prepare unified action table
    actions_df = unify_actions(data['clicks'], data['addcarts'], data['orders'])

    # Build customer action sequences
    sequences_df = get_most_recent_actions(actions_df, max_actions)

    # Join impressions with sequences
    training_df = impressions_df.join(
        sequences_df,
        on="customer_id",
        how="left"
    )

    # Pad sequences to max_actions
    training_df = pad_sequence(training_df, "actions", max_actions)
    training_df = pad_sequence(training_df, "action_types", max_actions)

    return training_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", required=True, help="Path to raw input data")
    parser.add_argument("--output_path", required=True, help="Path to save training data")
    args = parser.parse_args()

    spark = SparkSession.builder.appName("TransformerTrainingPipeline").getOrCreate()

    data = load_data(spark, args.input_path)
    training_df = build_training_inputs(data)
    training_df.write.parquet(args.output_path, mode="overwrite")

    spark.stop()


if __name__ == "__main__":
    main()
