from pyspark.sql import SparkSession
from pyspark.sql.functions import col
from pyspark.sql.types import DoubleType
from pyspark.ml.stat import Correlation
import random

spark = SparkSession.builder.appName("SimilarityValidation").getOrCreate()

ratings = spark.read.parquet("hdfs:///user/zw4721/movielens_splits/train")

minhash_pairs = spark.read.csv("hdfs:///user/zw4721/minhash_top100", header=True)\
                        .selectExpr("cast(userId_A as long)", "cast(userId_B as long)")

user_ids = [row.userId for row in ratings.select("userId").distinct().collect()]
random_pairs = [(random.choice(user_ids), random.choice(user_ids)) for _ in range(100)]
random_pairs_df = spark.createDataFrame(random_pairs, ["userId_A", "userId_B"])

def pairwise_correlation(user_a, user_b, ratings_df):
    ratings_a = ratings_df.filter(col("userId") == user_a).select("movieId", "rating").withColumnRenamed("rating", "rating_a")
    ratings_b = ratings_df.filter(col("userId") == user_b).select("movieId", "rating").withColumnRenamed("rating", "rating_b")

    common_ratings = ratings_a.join(ratings_b, "movieId")
    
    if common_ratings.count() >= 3:
        corr_value = common_ratings.stat.corr("rating_a", "rating_b")
        return float(corr_value) if corr_value is not None else 0.0
    else:
        return 0.0

minhash_corrs = [pairwise_correlation(row.userId_A, row.userId_B, ratings) 
                 for row in minhash_pairs.collect()]

avg_minhash_corr = sum(minhash_corrs) / len(minhash_corrs)

random_corrs = [pairwise_correlation(row.userId_A, row.userId_B, ratings) 
                for row in random_pairs_df.collect()]

avg_random_corr = sum(random_corrs) / len(random_corrs)

print(f"Average correlation (MinHash Top 100 pairs): {avg_minhash_corr:.4f}")
print(f"Average correlation (Random 100 pairs): {avg_random_corr:.4f}")

spark.stop()
