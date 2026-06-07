#!/usr/bin/env python3

import argparse
from pyspark.sql import SparkSession, Window
from pyspark.sql.functions import collect_set, col, expr
from pyspark.ml.feature import CountVectorizer, MinHashLSH

parser = argparse.ArgumentParser()
parser.add_argument("--input",  required=True, help="ratings.csv in HDFS")
parser.add_argument("--output", required=True, help="HDFS dir for result")
parser.add_argument("--topK",   type=int, default=100, help="pairs to keep")
parser.add_argument("--numHashTables", type=int, default=64, help="LSH tables")
args = parser.parse_args()

spark = SparkSession.builder.appName("MovieTwinMinHash").getOrCreate()
spark.conf.set("spark.sql.shuffle.partitions", "200")   

ratings = spark.read.option("header", True).csv(args.input) \
    .selectExpr("cast(userId as long) userId",
                "cast(movieId as string) movieId")    
user_movies = ratings.groupBy("userId") \
    .agg(collect_set("movieId").alias("movies"))

cv = CountVectorizer(inputCol="movies", outputCol="features",
                     minDF=1.0)          
cv_model = cv.fit(user_movies)
user_vecs = cv_model.transform(user_movies)

mh = MinHashLSH(inputCol="features", outputCol="hashes",
                numHashTables=args.numHashTables)
mh_model = mh.fit(user_vecs)

candidates = mh_model.approxSimilarityJoin(
    user_vecs.alias("left"), user_vecs.alias("right"),
    threshold=1.0, distCol="jaccardDist"
).where(col("left.userId") < col("right.userId")) 

topk = candidates \
    .withColumn("similarity", expr("1.0 - jaccardDist")) \
    .orderBy(col("similarity").desc()) \
    .limit(args.topK) \
    .select(
        col("left.userId").alias("userId_A"),
        col("right.userId").alias("userId_B"),
        col("similarity")
    )

topk.write.mode("overwrite").csv(args.output, header=True)
spark.stop()
