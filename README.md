# Transformer Model Training Pipeline

## Overview
This repository contains a PySpark-based pipeline to prepare training input data for a transformer model.  
The base dataset consists of daily impression sequences shown to users in the "Our choices for you" carousel.  
Each impression is exploded into individual training examples with corresponding historical actions, including clicks, add-to-carts, and previous orders.

The pipeline performs the following steps:

1. Loads raw impressions, clicks, add-to-cart, and previous orders data.
2. Unifies all customer actions into a single sequence per customer, sorted by timestamp in descending order.
3. Pads action sequences to a fixed maximum length (e.g., 1000) to ensure uniform input shapes.
4. Explodes impression arrays so that each impression becomes a single row with its associated customer action history.
5. Produces a training dataset compatible with PyTorch transformer models.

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

Each row of the final training data contains:

- **impression_id**: Unique ID for the impression
- **customer_id**: Customer identifier
- **item_id**: Item shown in the impression
- **is_order**: Target label (1 if ordered, 0 otherwise)
- **actions**: Last 1000 customer actions (item IDs), padded with 0s if fewer
- **action_types**: Corresponding types for each action (1=click, 2=add-to-cart, 3=previous order, 0=padding)

> The pipeline ensures no data leakage: only actions **before the impression date** are included.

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
