import pytest
from pyspark.sql import SparkSession
from pyspark.sql import Row
from src.pipeline import load_data, unify_actions, build_training_inputs
from src.utils import pad_sequence, get_most_recent_actions
from pyspark.sql.functions import col


@pytest.fixture(scope="session")
def spark():
    spark = SparkSession.builder \
        .master("local[2]") \
        .appName("pytest-spark") \
        .getOrCreate()
    yield spark
    spark.stop()


def test_pad_sequence(spark):
    df = spark.createDataFrame([
        ([1, 2, 3],),
        ([4, 5],),
        ([],)
    ], ["actions"])

    padded_df = pad_sequence(df, "actions", max_len=5, pad_value=0)
    result = [row["actions"] for row in padded_df.collect()]

    assert result == [
        [1, 2, 3, 0, 0],
        [4, 5, 0, 0, 0],
        [0, 0, 0, 0, 0]
    ]


def test_get_most_recent_actions(spark):
    data = [
        Row(customer_id=1, item_id=101, action_type=1, timestamp="2025-08-01 10:00:00"),
        Row(customer_id=1, item_id=102, action_type=2, timestamp="2025-08-01 11:00:00"),
        Row(customer_id=2, item_id=201, action_type=3, timestamp="2025-08-01 09:00:00")
    ]
    df = spark.createDataFrame(data)

    result_df = get_most_recent_actions(df, max_actions=2).collect()

    customer_1 = [r for r in result_df if r["customer_id"] == 1][0]
    assert customer_1["actions"] == [102, 101]
    assert customer_1["action_types"] == [2, 1]


def test_unify_actions(spark):
    clicks_data = [Row(customer_id=1, item_id=101, click_time="2025-08-01 10:00:00")]
    addcarts_data = [Row(customer_id=1, config_id=102, simple_id=1, occurred_at="2025-08-01 11:00:00")]
    orders_data = [Row(customer_id=2, config_id=201, simple_id=1, occurred_at="2025-08-01 09:00:00")]

    clicks_df = spark.createDataFrame(clicks_data)
    addcarts_df = spark.createDataFrame(addcarts_data)
    orders_df = spark.createDataFrame(orders_data)

    unified_df = unify_actions(clicks_df, addcarts_df, orders_df).collect()
    assert len(unified_df) == 3


def test_build_training_inputs(spark):
    # Sample impression
    impressions_data = [
        Row(dt="2025-08-01", customer_id=1,
            impressions=[Row(item_id=101, is_order=True), Row(item_id=102, is_order=False)])
    ]
    impressions_df = spark.createDataFrame(impressions_data)

    # Sample actions
    clicks_df = spark.createDataFrame([Row(customer_id=1, item_id=101, click_time="2025-08-01 10:00:00")])
    addcarts_df = spark.createDataFrame([])
    orders_df = spark.createDataFrame([])

    data = {
        "impressions": impressions_df,
        "clicks": clicks_df,
        "addcarts": addcarts_df,
        "orders": orders_df
    }

    training_df = build_training_inputs(data, max_actions=2).collect()

    row = training_df[0]
    # Should have actions and action_types padded to max_actions
    assert len(row["actions"]) == 2
    assert len(row["action_types"]) == 2
