"""
Main PySpark pipeline to prepare training data for the transformer model.
"""
from pyspark.sql.functions import split, explode, col
import argparse
from pyspark.sql import SparkSession
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from utils import pad_sequence, get_most_recent_actions


def load_data(spark: SparkSession, input_path: str) -> dict:
    print('input_path...............................')
    print(input_path)
    """
    Load raw data files from given path into Spark DataFrames.
    Returns a dictionary with all raw DataFrames.
    """

    data = {}
    data['impressions'] = spark.read.csv(f"{input_path}impressions.csv", header=True, inferSchema=True)
    data['clicks'] = spark.read.csv(f"{input_path}clicks.csv", header=True, inferSchema=True)
    data['addcarts'] = spark.read.csv(f"{input_path}addcarts.csv", header=True, inferSchema=True)
    data['orders'] = spark.read.csv(f"{input_path}orders.csv", header=True, inferSchema=True)
    return data

from pyspark.sql import functions as F, types as T, Window
def build_training_input1(data, output_path):
    # 1) Schema for parsing after we normalize quotes to valid JSON
    item_schema_int = T.ArrayType(T.StructType([
        T.StructField("item_id", T.IntegerType(), True),
        T.StructField("is_order", T.IntegerType(), True)  # parse as int first (0/1)
    ]))

    imp = data['impressions']  # your CSV-loaded DF: dt, ranking_id, customer_id, impressions (STRING)

    # 2) Normalize single quotes → double quotes to make valid JSON
    #    (safe here because values are numeric, keys are quoted with single quotes)
    imp_json = imp.withColumn(
        "impressions_json",
        F.regexp_replace(F.col("impressions"), r"'", r'"')
    )

    # 3) Parse to array<struct<item_id:int,is_order:int>>
    imp_parsed = imp_json.withColumn(
        "impressions_array",
        F.from_json(F.col("impressions_json"), item_schema_int)
    )

    # Optional: quick sanity check
    # imp_parsed.select("impressions", "impressions_json", "impressions_array").show(truncate=False)

    # 4) Explode and cast label to boolean
    impressions_exploded = (
        imp_parsed
        .withColumn("imp", F.explode_outer("impressions_array"))
        .select(
            F.col("dt").cast("string"),
            F.col("ranking_id").cast("string"),
            F.col("customer_id").cast("long"),
            F.col("imp.item_id").cast("int").alias("impression_item"),
            (F.col("imp.is_order") == F.lit(1)).alias("impression_is_order")  # boolean label
        )
    )

    # 2. Normalize action logs
    clicks = (data['clicks']
              .select("customer_id", "item_id", F.col("click_time").alias("ts"))
              .withColumn("action_type", F.lit(1)))

    addcarts = (data['addcarts']
                .select("customer_id", F.col("config_id").alias("item_id"), F.col("occurred_at").alias("ts"))
                .withColumn("action_type", F.lit(2)))

    orders = (data['orders']
              .select("customer_id", F.col("config_id").alias("item_id"), F.to_timestamp("order_date").alias("ts"))
              .withColumn("action_type", F.lit(3)))

    actions = clicks.unionByName(addcarts).unionByName(orders)

    # 3. Build 1000-action histories per (customer, dt)
    # Join each impression's dt so we only consider actions before dt
    actions_with_dt = (actions
                       .join(impressions_exploded.select("customer_id", "dt").distinct(), "customer_id"))

    # Filter out leakage: only actions strictly before dt
    actions_with_dt = actions_with_dt.filter(F.col("ts") < F.col("dt"))

    # Window: order by ts descending within (customer_id, dt)
    w = Window.partitionBy("customer_id", "dt").orderBy(F.col("ts").desc())

    actions_ranked = (actions_with_dt
                      .withColumn("rn", F.row_number().over(w))
                      .where(F.col("rn") <= 1000))

    # Aggregate into arrays
    history = (actions_ranked
    .groupBy("customer_id", "dt")
    .agg(
        F.sort_array(F.collect_list(F.struct("rn", "item_id")), asc=True).alias("items"),
        F.sort_array(F.collect_list(F.struct("rn", "action_type")), asc=True).alias("types")
    )
    .select(
        "customer_id", "dt",
        F.expr("transform(items, x -> x.item_id)").alias("actions_1000"),
        F.expr("transform(types, x -> x.action_type)").alias("action_types_1000"),
        F.size("items").alias("actions_len")
    ))

    history_len = 1000  # or your variable

    final = (impressions_exploded
    .join(history, ["customer_id", "dt"], "left")
    # default empty history -> zeros (arrays)
    .withColumn(
        "actions_1000",
        F.coalesce(F.col("actions_1000"), F.array_repeat(F.lit(0), history_len))
    )
    .withColumn(
        "action_types_1000",
        F.coalesce(F.col("action_types_1000"), F.array_repeat(F.lit(0), history_len))
    )
    # default scalar columns can still use fillna or coalesce
    .withColumn("actions_len", F.coalesce(F.col("actions_len"), F.lit(0)))
    .select(
        "dt", "ranking_id", "customer_id",
        "impression_item", "impression_is_order",
        "actions_1000", "action_types_1000", "actions_len"
    )
    )

    # 5. Write out
    (final
     .repartition("dt", "customer_id")
     .write.mode("overwrite")
     .partitionBy("dt")
     .option("compression", "snappy")
     .parquet(output_path))

    return final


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
    # Convert comma-separated string into an array
    impressions_df = data['impressions'].withColumn(
        "impressions_array",
        split(col("impressions"), ",")  # split string into array by comma
    )

    # Explode the array
    exploded_df = impressions_df.withColumn("impression_item", explode(col("impressions_array")))

    # Prepare unified action table
    actions_df = unify_actions(data['clicks'], data['addcarts'], data['orders'])

    # Build customer action sequences
    sequences_df = get_most_recent_actions(actions_df, max_actions)

    # Join impressions with sequences
    training_df = exploded_df.join(
        sequences_df,
        on="customer_id",
        how="left"
    )

    # Pad sequences to max_actions
    training_df = pad_sequence(training_df, "actions", max_actions)
    training_df = pad_sequence(training_df, "action_types", max_actions)

    return training_df

def save_final_csv(final_df, output_path: str, write_mode: str = "overwrite"):
    """
    Save final training dataset to CSV.
    Arrays are stringified for CSV output.
    """
    final_out = (final_df
        .withColumn("actions_1000_str", F.concat_ws(",", F.col("actions_1000")))
        .withColumn("action_types_1000_str", F.concat_ws(",", F.col("action_types_1000")))
        .drop("actions_1000", "action_types_1000")
    )

    (final_out
     .repartition(1)  # single CSV file per partition; remove if you want many files
     .write
     .mode(write_mode)
     .option("header", "true")
     .csv(output_path))

    return final_out

def main():
    import shutil
    import os
    from pyspark.sql import functions as F
    from pyspark.sql.types import IntegerType
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", required=True, help="Path to raw input data")
    parser.add_argument("--output_path", required=True, help="Path to save training data")
    args = parser.parse_args()
    csv_path_tmp = os.path.join(args.output_path, "csv_tmp")
    csv_path_final = os.path.join(args.output_path, "training_data.csv")
    spark = SparkSession.builder.appName("TransformerTrainingPipeline").getOrCreate()

    data = load_data(spark, args.input_path)
    training_df = build_training_input1(data,args.output_path)
    training_df.write.parquet(args.output_path, mode="overwrite")
    save_final_csv(training_df ,args.output_path, write_mode="overwrite" )

    spark.stop()



    # spark = SparkSession.builder.appName("TransformerTrainingPipeline").getOrCreate()
    # data = load_data(spark, '')
    # training_df = build_training_inputs(data)
    # training_df.write.parquet('output/', mode="overwrite")
    # spark.stop()


if __name__ == "__main__":
    main()
