# 🚀 Transformer Model Training Pipeline

## 📌 Overview
This project implements a **data processing pipeline** to prepare training data for a **recommendation model** that powers the _"Our choices for you"_ carousel on the Home page.

The input data comes from four behavioral sources:
- 👀 **Impressions**: Items shown to each customer per day  
- 🖱️ **Clicks**: Items clicked by the customer  
- 🛒 **Add-to-Carts**: Items added to cart by the customer  
- ✅ **Orders**: Items purchased by the customer  

The pipeline produces a **final training dataset** suitable for **PyTorch model training**.

---

## 📂 Folder Structure

```
.
├── src
│   ├── pipeline.py       # Main PySpark pipeline functions
│   └── utils.py          # Utility functions (padding, recent actions)
├── tests
│   └── test_pipeline.py  # Pytest unit tests
├── data                  # Optional folder for sample CSV/Parquet files
├── create_readme.sh      # Script to generate this README
└── README.md
```

---

## 📑 Training Input Structure

The pipeline **expands, cleans, and aggregates** raw data into **one row per impression item**, enriched with user actions.

**Final schema:**
```
dt, ranking_id, customer_id, impression_item, impression_is_order,
actions_len, actions_1000_str, action_types_1000_str
```

- 📅 `dt`: Date of impression  
- 🏷️ `ranking_id`: Identifier for the daily carousel ranking  
- 👤 `customer_id`: Unique customer ID  
- 📦 `impression_item`: Item ID shown to the customer  
- 🛍️ `impression_is_order`: Boolean, whether this item was purchased  
- 🔢 `actions_len`: Number of actions taken by the user that day  
- 📊 `actions_1000_str`: Comma-separated string of item IDs interacted with  
- 🧩 `action_types_1000_str`: Comma-separated string of action types (`1=click`, `2=add-to-cart`, `3=order`)  

## 📊 Example Final Training Data Format

| dt         | ranking_id | customer_id | impression_item | impression_is_order | actions_len | actions_1000_str      | action_types_1000_str |
|------------|------------|-------------|-----------------|---------------------|-------------|-----------------------|-----------------------|
| 2024-10-07 | rank_216   | 8           | 166             | false               | 5           | 102,47,177,131,146    | 2,1,1,1,2             |


---

## ⚙️ Running the Pipeline

1. **Set up PySpark environment:**
   ```bash
   pip install pyspark pytest
   ```
2. **Run tests (optional):**
   ```bash
   pytest tests/
   ```

---

## 🧠 Model Training

The final dataset is designed for **supervised learning in PyTorch**:

- **Features**: `impression_item`, aggregated past actions  
- **Label**: `impression_is_order`  

This enables the model to learn **purchase likelihood** and generate **personalized carousel recommendations**.

## 🎯 Why This Input Training Data Format?

We choose this format because:  

- **Row = Single Impression** → Each training row corresponds to one item shown in a ranking.  
- **Label = impression_is_order** → Supervised training target.  
- **User Context = action sequences** → Captures behavioral history (`clicks`, `add-to-carts`, `orders`).  
- **Compact Sequence Representation** → Features like `actions_1000_str` allow sequence models to learn from past actions efficiently.  

### ✅ Benefits
- Works well with **deep learning models** in PyTorch.  
- Preserves **user-item temporal context**.  
- Enables **sequence-based models (RNN/Transformer)** to leverage order of interactions.  
- Scales to **large datasets** processed with Spark.  
---

## 📌 Notes
- ✅ Built with **PySpark** for scalable data processing  
- ✅ Outputs **clean, model-ready training data**  
- ✅ Flexible for integration with **deep learning models**  

---
We use a **hybrid GPU strategy** to accelerate both preprocessing and model training:

**Data Preprocessing with Spark + RAPIDS**  
   - Where available, the pipeline can be run with the [NVIDIA RAPIDS Accelerator for Spark](https://nvidia.github.io/spark-rapids/).  
   - This offloads DataFrame operations (e.g., `explode`, joins, aggregations) to the GPU.  
   - Example Spark config:  
     ```bash
     --conf spark.plugins=com.nvidia.spark.SQLPlugin \
     --conf spark.rapids.sql.enabled=true \
     --conf spark.executor.resource.gpu.amount=1 \
     --conf spark.task.resource.gpu.amount=0.1
## ⭐ Contributing
Feel free to submit issues or pull requests if you'd like to improve the pipeline!  

---

## 📜 License
This project is licensed under the **MIT License**.
