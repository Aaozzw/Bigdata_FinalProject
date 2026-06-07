#!/usr/bin/env python3
"""
MovieLens − Baseline + Vanilla ALS
=================================
版本 2 ：假设你**已经**预先把 ratings 切成 train/val/test 三份，
并分别存成 Parquet 或 CSV（带 header）文件。

运行示例
----------
```bash
# 情形 A：整个目录下有 train/val/test 三个子目录，都是 parquet
spark-submit baseline_and_als.py \
  --split-dir hdfs:///user/<netID>/movielens_splits

# 情形 B：分别指定文件，并指出格式=csv
spark-submit baseline_and_als.py \
  --train hdfs:///user/<netID>/train.csv \
  --val   hdfs:///user/<netID>/val.csv   \
  --test  hdfs:///user/<netID>/test.csv  \
  --format csv
```
脚本完成两件事：
1. **Popularity Baseline** — Top‑100 最常被评分影片，评估 MAP@100 & Precision@100
2. **默认超参 ALS** (rank = 20, reg = 0.1)，同样评估上述指标
评估结果会打印到 stdout，并可用 `--output` 写 JSON
"""

import argparse, json, time, os
from pathlib import Path
from typing import Tuple
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import col, collect_set, count
from pyspark.ml.recommendation import ALS
from pyspark.mllib.evaluation import RankingMetrics

# ───────────────────────────────────────── spark utils ──

def spark_session() -> SparkSession:
    return (SparkSession.builder
            .appName("MovieLensBaselineALS-V2")
            .config("spark.sql.shuffle.partitions", "200")
            .getOrCreate())

# ───────────────────────────────────────── I/O ──

def read_split(spark: SparkSession, path: str, fmt: str) -> DataFrame:
    if fmt == "parquet":
        return spark.read.parquet(path)
    return (spark.read.option("header", True).csv(path))


def standardize(df: DataFrame) -> DataFrame:
    """Cast/rename到 userId,movieId,rating 三列"""
    rename_map = {"userid": "userId", "user_id": "userId", "movie_id": "movieId"}
    for old, new in rename_map.items():
        if old in df.columns and new not in df.columns:
            df = df.withColumnRenamed(old, new)
    return (df.selectExpr("cast(userId as long)  userId",
                          "cast(movieId as long) movieId",
                          "cast(rating  as double) rating"))


def load_splits(spark: SparkSession, args) -> Tuple[DataFrame, DataFrame, DataFrame]:
    fmt = args.format
    if args.split_dir:
        base = args.split_dir.rstrip("/")
        train = read_split(spark, f"{base}/train", fmt)
        val   = read_split(spark, f"{base}/val",   fmt)
        test  = read_split(spark, f"{base}/test",  fmt)
    else:
        train = read_split(spark, args.train, fmt)
        val   = read_split(spark, args.val,   fmt)
        test  = read_split(spark, args.test,  fmt)
    return map(standardize, (train, val, test))

# ───────────────────────────────────────── metrics ──

def truth(df: DataFrame) -> DataFrame:
    return df.groupBy("userId").agg(collect_set("movieId").alias("labels"))


def eval_rank(pred: DataFrame, truth_df: DataFrame):
    rdd = pred.join(truth_df, "userId", "inner") \
              .rdd.map(lambda r: (r.recommendations, r.labels))
    m = RankingMetrics(rdd)
    return {"MAP@100": m.meanAveragePrecision,
            "Precision@100": m.precisionAt(100)}

# ───────────────────────────────────────── driver ──

def run(args):
    spark = spark_session()
    train, val, test = load_splits(spark, args)

    # 1. Popularity baseline
    top_list = (train.groupBy("movieId").agg(count("*").alias("c"))
                .orderBy(col("c").desc()).limit(100)
                .rdd.map(lambda r: r.movieId).collect())
    bc = spark.sparkContext.broadcast(top_list)
    val_pred_pop = (val.select("userId").distinct()  # recommendations 列需要 list[int]
                    .rdd.map(lambda r: (r.userId, bc.value))
                    .toDF(["userId", "recommendations"]))
    pop_val = eval_rank(val_pred_pop, truth(val))

    # 2. Vanilla ALS
    als = ALS(rank=80, regParam=0.2, userCol="userId", itemCol="movieId",
              ratingCol="rating", coldStartStrategy="drop", seed=42,
              nonnegative=True)
    model = als.fit(train)
    val_pred_als = (model.recommendForAllUsers(100)
                    .selectExpr("userId",
                                "transform(recommendations, x -> x.movieId) as recommendations"))
    als_val = eval_rank(val_pred_als, truth(val))

    result = {"popularity_val": pop_val,
              "als_val":        als_val,
              "timestamp": int(time.time())}
    print(json.dumps(result, indent=2))

    if args.output:
        (spark.createDataFrame([result])
              .repartition(1)
              .write.mode("overwrite").json(args.output))

    spark.stop()

# ───────────────────────────────────────── cli ──
if __name__ == "__main__":
    ap = argparse.ArgumentParser("Baseline + ALS (pre‑split data)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--split-dir", help="dir containing train/ val/ test subdirs")
    g.add_argument("--train", help="train file path (when splits not in one dir)")
    ap.add_argument("--val")
    ap.add_argument("--test")

    ap.add_argument("--format", choices=["parquet", "csv"], default="parquet",
                    help="file format of splits")
    ap.add_argument("--output", help="optional output dir for metric JSON")
    args = ap.parse_args()

    # sanity check when individual paths模式
    if not args.split_dir and not (args.train and args.val and args.test):
        ap.error("Must provide --train/--val/--test when --split-dir is absent")

    run(args)
