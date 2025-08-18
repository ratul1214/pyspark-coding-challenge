# Transformer Model Training Pipeline

## Overview
This project implements a data processing pipeline to prepare training data for a recommendation model that powers the "Our choices for you" carousel on the Home page.
The input data comes from four sources:

Impressions: Items shown to each customer per day.

Clicks: Items clicked by the customer.

Add-to-Carts: Items added to cart by the customer.

Orders: Items purchased by the customer.

The pipeline produces a final training dataset suitable for PyTorch model training.

---

## Folder Structure

.
├── src
│ ├── pipeline.py # Main PySpark pipeline functions
│ └── utils.py # Utility functions (padding, recent actions)
├── tests
│ └── test_pipeline.py # Pytest unit tests
├── data # Optional folder for sample CSV/Parquet files
├── create_readme.sh # Script to generate this README
└── README.md


---

## Training Input Structure

The pipeline expands, cleans, and aggregates the raw data into one row per impression item, enriched with user actions.
Final schema:

dt, ranking_id, customer_id, impression_item, impression_is_order,
actions_len, actions_1000_str, action_types_1000_str


dt: Date of impression.

ranking_id: Identifier for the daily carousel ranking.

customer_id: Unique customer ID.

impression_item: Item ID shown to the customer.

impression_is_order: Boolean, whether this item was purchased.

actions_len: Number of actions taken by the user that day.

actions_1000_str: Comma-separated string of item IDs interacted with.

action_types_1000_str: Comma-separated string of action types (1 = click, 2 = add-to-cart, 3 = order).

Example row:

2024-10-07,rank_216,8,166,false,5,"102,47,177,131,146","2,1,1,1,2"

---

## Running the Pipeline

1. Set up PySpark environment:

```bash
pip install pyspark pytest

```

Load your raw data as DataFrames and pass them to the pipeline functions:


from src.pipeline import build_training_inputs

data = {
    "impressions": impressions_df,
    "clicks": clicks_df,
    "addcarts": addcarts_df,
    "orders": orders_df
}

training_df = build_training_inputs(data, max_actions=1000)

Running Tests
To validate the pipeline locally using Pytest:

bash
Copy
pytest tests/test_pipeline.py
Tests cover:

Padding sequences correctly

Generating the most recent 1000 actions

Unifying clicks, add-to-cart, and orders

Producing training data from impressions and actions

Performance Notes
PySpark transformations are lazy and distributed, optimized for large-scale data.

Actions are filtered per customer and per date, minimizing unnecessary joins.

Sequence padding and exploding impressions are vectorized for GPU-ready training inputs.

Notes for Data Scientists
Each impression row corresponds to a single training example.

actions and action_types sequences are aligned with the impression, allowing the model to learn from recent customer behavior.

The training pipeline can be run daily, generating updated sequences for each customer dynamically.

yaml
Copy

---

If you want, I can **also write a more concise, “one-page” version** specifically tailored for your GitHub repo so it looks professional and clean for external viewers.  

Do you want me to do that?







Ask ChatGPT
