# DS-GA 1004 Big Data Capstone Project

Zhuoao Wang (zw4721)

Chuangyu Xu (cx2398)

[https://github.com/nyu-big-data/capstone-bdcs_58](https://github.com/nyu-big-data/capstone-bdcs_58)

---

#### 1. Customer Segmentation: Movie-Twin Users

##### Top 100 Most Similar User Pairs (MinHashLSH)

* **Average Jaccard Distance (Top 100 pairs)**: `0.5717857142857138`
* **Average Jaccard Distance (Random 100 pairs)**: `0.09769841269841269`

*Conclusion*: MinHash algorithm successfully identifies significantly more similar user pairs compared to random selection.

---

#### 2. Data Partition and Pre-processing

##### Data Splitting

* Method: Random split using Spark `randomSplit` (seed = 42)
* Proportion: 80% train / 10% validation / 10% test

##### Additional Pre-processing Steps

* Removed users with fewer than 5 ratings.
* Removed movies with fewer than 3 ratings.

---

#### 3. Popularity Baseline Evaluation

| Metric         | Validation Set Score  |
| -------------- | --------------------- |
| MAP\@100       | `0.03313108698100395` |
| Precision\@100 | `0.02013876680548145` |

---

#### 4. ALS Model Hyperparameter Tuning

##### Hyperparameter Grid

* Ranks tested: `[5, 10, 15, 20]`
* Regularization parameters tested: `[0.01, 0.1, 1.0, 10.0]`

##### Validation RMSE Results

| Rank | RegParam | Validation RMSE      |
| ---- | -------- | -------------------- |
| 5    | 0.01     | `1.0456472257478628` |
| 5    | 0.1      | `0.9210528817245397` |
| 5    | 1.0      | `1.3343259924465753` |
| 10   | 0.01     | `1.1034618719763254` |
| 10   | 0.1      | `0.9223407943835541` |
| 15   | 0.01     | `1.1308962824615387` |
| 15   | 0.1      | `0.9217413060696134` |
| 20   | 0.01     | `1.1479256198181194` |
| 20   | 0.1      | `0.9206251341827478` |

##### Selected Best Hyperparameters

* **Rank**: `20`
* **Regularization Parameter**: `0.1`
* **Validation RMSE**: `0.9206251341827478`

---

#### 5. Final ALS Model Evaluation (RMSE)

| Data Set       | RMSE                 |
| -------------- | -------------------- |
| Validation Set | `0.9206251341827478` |
| Test Set       | `0.9138640787358804` |

---


#### 6. Contributions of Group Members

| Member Name | Contributions                                         |
| ----------- | ----------------------------------------------------- |
| Zhuoao Wang | Implementation, hyperparameter tuning, report writing |
| Chuangyu Xu    | Data preprocessing, MinHash similarity calculation    |


