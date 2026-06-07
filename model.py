#!/usr/bin/env python3
"""
MovieLens Basic Recommendation Pipeline
--------------------------------------
This script implements the *minimum* viable pipeline required for Part 2 of
your assignment:

1. **Load** the raw `ratings.csv` file.
2. **Split** the data into Train / Validation / Test (80 / 10 / 10) and (optionally)
   save the partitions for future use.
3. **Baseline**: compute a *popularity* recommender (top‑K most‑rated movies)
   and evaluate it with MAP@100 and Precision@100.
4. **ALS**: train a *vanilla* Alternating Least Squares model with default
   hyper‑parameters (rank = 20, regParam = 0.1) and evaluate it on the same
   ranking metrics.
5. **Movie‑Twin Discovery**: find the 100 most‑similar user pairs using a
   MinHashLSH pipeline over the set of movies each user has rated; output the
   pairs sorted by estimated Jaccard similarity.

Feel free to treat this file as a runnable template. You can tune hyper‑
parameters, plug additional evaluation metrics, or extend the twins‑validation
section as needed for your final report.
"""

import argparse
from typing import List, Tuple, Dict

from pyspark.sql import SparkSession, DataFrame, Window
from pyspark.sql.functions import (
    col, collect_set, count, rand, monotonically_increasing_id
)
from pyspark.ml.recommendation import ALS
from pyspark.ml.feature import CountVectorizer, MinHashLSH
from pyspark.mllib.evaluation import RankingMetrics

# -----------------------------------------------------------------------------
# Spark helpers
# -----------------------------------------------------------------------------

def get_spark(app_name: str = "MovieRecBasic") -> SparkSession:
    spark = (
        SparkSession.builder
        .appName(app_name)
        .config("spark.sql.shuffle.partitions", "200")
        .getOrCreate()
    )
    return spark


# -----------------------------------------------------------------------------
# I/O
# -----------------------------------------------------------------------------

def load_ratings(spark: SparkSession, path: str) -> DataFrame:
    """Load `ratings.csv` and cast columns to numeric types."""
    return (
        spark.read.option("header", True).csv(path)
        .selectExpr(
            "cast(userId as long)  as userId",
            "cast(movieId as long) as movieId",
            "cast(rating as double) as rating",
            "cast(timestamp as long) as ts",
        )
    )


def split_data(ratings: DataFrame, seed: int = 42) -> Tuple[DataFrame, DataFrame, DataFrame]:
    """80 / 10 / 10 random split."""
    return ratings.randomSplit([0.8, 0.1, 0.1], seed)


def save_split(splits: Tuple[DataFrame, DataFrame, DataFrame], out_path: str) -> None:
    names = ["train", "val", "test"]
    for df, name in zip(splits, names):
        df.write.mode("overwrite").parquet(f"{out_path}/{name}")


# -----------------------------------------------------------------------------
# Popularity baseline
# -----------------------------------------------------------------------------

def popularity_top_k(train: DataFrame, k: int = 100) -> List[int]:
    """Return the *k* most‑rated `movieId`s, descending."""
    return (
        train.groupBy("movieId").agg(count("*").alias("cnt"))
        .orderBy(col("cnt").desc())
        .limit(k)
        .rdd.map(lambda r: r.movieId)
        .collect()
    )


def make_pop_predictions(users: DataFrame, top_k: List[int]) -> DataFrame:
    """Attach the **same** top‑K list to every userId (broadcast)."""
    bc = users.sparkSession.sparkContext.broadcast(top_k)
    return users.rdd.map(lambda r: (r.userId, bc.value)).toDF(["userId", "recommendations"])


# -----------------------------------------------------------------------------
# ALS model (vanilla)
# -----------------------------------------------------------------------------

def train_basic_als(train: DataFrame, rank: int = 20, reg: float = 0.1) -> ALS:
    als = ALS(
        userCol="userId",
        itemCol="movieId",
        ratingCol="rating",
        rank=rank,
        regParam=reg,
        coldStartStrategy="drop",
        seed=42,
        nonnegative=True,
    )
    return als.fit(train)


# -----------------------------------------------------------------------------
# Evaluation utils
# -----------------------------------------------------------------------------

def truth_per_user(df: DataFrame) -> DataFrame:
    return df.groupBy("userId").agg(collect_set("movieId").alias("labels"))


def evaluate(pred: DataFrame, truth: DataFrame) -> Dict[str, float]:
    joined = pred.join(truth, "userId", "inner")
    rdd = joined.rdd.map(lambda row: (row.recommendations, row.labels))
    metrics = RankingMetrics(rdd)
    return {
        "MAP@100": metrics.meanAveragePrecision,
        "Precision@100": metrics.precisionAt(100),
    }


# -----------------------------------------------------------------------------
# Movie‑twin mining (MinHashLSH on binary presence vectors)
# -----------------------------------------------------------------------------

def minhash_twins(ratings: DataFrame, num_pairs: int = 100) -> DataFrame:
    spark = ratings.sparkSession
    user_movies = ratings.groupBy("userId").agg(collect_set("movieId").alias("movies"))

    cv = CountVectorizer(inputCol="movies", outputCol="features", binary=True)
    cv_model = cv.fit(user_movies)
    featurized = cv_model.transform(user_movies)

    lsh = MinHashLSH(inputCol="features", outputCol="hash", numHashTables=64)
    lsh_model = lsh.fit(featurized)

    pairs = (
        lsh_model.approxSimilarityJoin(featurized, featurized, 1.0, distCol="jaccardDist")
        .filter(col("datasetA.userId") < col("datasetB.userId"))
        .selectExpr(
            "datasetA.userId as userA",
            "datasetB.userId as userB",
            "1 - jaccardDist as similarity",
        )
        .orderBy(col("similarity").desc())
        .limit(num_pairs)
    )
    return pairs


# -----------------------------------------------------------------------------
# CLI driver
# -----------------------------------------------------------------------------

def main(args):
    spark = get_spark()

    # 1 – Load –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
    ratings = load_ratings(spark, args.input)

    # 2 – Split & (optionally) save –––––––––––––––––––––––––––––––––––––––––––
    train, val, test = split_data(ratings)
    if args.output:
        save_split((train, val, test), args.output)

    # 3 – Baseline –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
    top_movies = popularity_top_k(train)
    val_users = val.select("userId").distinct()
    val_truth = truth_per_user(val)
    val_pred_pop = make_pop_predictions(val_users, top_movies)
    print("Baseline (validation):", evaluate(val_pred_pop, val_truth))

    # 4 – ALS –––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––––
    als_model = train_basic_als(train)
    val_pred_als = (
        als_model.recommendForAllUsers(100)
        .selectExpr("userId", "transform(recommendations, x -> x.movieId) as recommendations")
    )
    print("ALS (validation):", evaluate(val_pred_als, val_truth))

    # 5 – Top‑100 movie‑twins –––––––––––––––––––––––––––––––––––––––––––––––
    twins = minhash_twins(ratings)
    print("Top 10 / 100 Movie‑Twins:")
    twins.show(10, truncate=False)

    spark.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Basic MovieLens recommendation pipeline")
    parser.add_argument("--input", required=True, help="Path to ratings.csv (or HDFS URI)")
    parser.add_argument("--output", help="Optional dir to write data splits as parquet")
    args = parser.parse_args()
    main(args)
