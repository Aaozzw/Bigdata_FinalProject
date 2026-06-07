#!/usr/bin/env python3
# split_ratings_safe.py


"""
spark-submit --deploy-mode cluster split_ratings_safe.py \
  --input  hdfs:///home/cx2398_nyu_edu/ml-latest-small/ratings.csv\
  --output hdfs:///home/cx2398_nyu_edu/part-small/movielens_splits\
  --format parquet

"""


import argparse
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, LongType, DoubleType, IntegerType

def spark_session():
    return (SparkSession.builder
            .appName("MovieLensSplitSafe")
            .getOrCreate())

def main(inp, out, fmt):
    spark = spark_session()

    schema = (StructType()
              .add("userId",  LongType(),  False)
              .add("movieId", LongType(),  False)
              .add("rating",  DoubleType(), False)
              .add("timestamp", LongType(), False))
    ratings = spark.read.csv(inp, header=True, schema=schema)

    train, val, test = ratings.randomSplit([0.8, 0.1, 0.1], seed=42)

    writer = (lambda df, path:
              df.write.mode("overwrite").csv(path, header=True)
              if fmt == "csv"
              else df.write.mode("overwrite").parquet(path))

    writer(train, f"{out}/train")
    writer(val,   f"{out}/val")
    writer(test,  f"{out}/test")

    spark.stop()

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input",  required=True, help="ratings.csv HDFS path")
    p.add_argument("--output", required=True, help="dir to save splits")
    p.add_argument("--format", choices=["parquet", "csv"], default="parquet")
    args = p.parse_args()
    main(args.input, args.output, args.format)
