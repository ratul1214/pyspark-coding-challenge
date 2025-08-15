"""
Utility functions for Transformer Training Pipeline.
Includes helper functions for sequence padding, merging actions, etc.
"""

from pyspark.sql import DataFrame, functions as F
from pyspark.sql.window import Window


def pad_sequence(df: DataFrame, seq_col: str, max_len: int, pad_value: int = 0) -> DataFrame:
    """
    Pads the sequence column in a DataFrame to a fixed length.

    Parameters:
        df (DataFrame): Input PySpark DataFrame
        seq_col (str): Name of the column containing the sequence (array)
        max_len (int): Maximum sequence length
        pad_value (int): Value to use for padding

    Returns:
        DataFrame: DataFrame with padded sequences
    """
    return df.withColumn(
        seq_col,
        F.expr(f"""
        array_repeat({pad_value}, {max_len} - size({seq_col})) 
        || slice({seq_col}, 1, {max_len})
        """)
    )


def get_most_recent_actions(actions_df: DataFrame, max_actions: int = 1000) -> DataFrame:
    """
    Build the most recent action sequence per customer, ordered descending by timestamp.

    Parameters:
        actions_df (DataFrame): Unified actions DataFrame with columns: customer_id, item_id, action_type, timestamp
        max_actions (int): Maximum length of sequence

    Returns:
        DataFrame: customer_id, actions array, action_types array
    """
    window = Window.partitionBy("customer_id").orderBy(F.col("timestamp").desc())

    df_with_rownum = actions_df.withColumn("row_num", F.row_number().over(window))

    df_filtered = df_with_rownum.filter(F.col("row_num") <= max_actions)

    df_grouped = df_filtered.groupBy("customer_id").agg(
        F.collect_list("item_id").alias("actions"),
        F.collect_list("action_type").alias("action_types")
    )

    return df_grouped
