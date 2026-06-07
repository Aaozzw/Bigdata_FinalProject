from pyspark.sql import SparkSession
from pyspark.ml.recommendation import ALS
from pyspark.mllib.evaluation import RankingMetrics
from pyspark.sql.functions import collect_set

spark = SparkSession.builder.appName("ALSHyperParamTuning").getOrCreate()

train = spark.read.parquet("hdfs:///user/zw4721/movielens_splits/train")
val = spark.read.parquet("hdfs:///user/z4721/movielens_splits/val")

val_truth = val.groupBy("userId").agg(collect_set("movieId").alias("labels"))

ranks = [10, 20, 40, 80]
regParams = [0.01, 0.05, 0.1, 0.2]

best_MAP = 0
best_rank = None
best_reg = None

for rank in ranks:
    for reg in regParams:
        als = ALS(rank=rank, regParam=reg, userCol="userId", itemCol="movieId",
                  ratingCol="rating", coldStartStrategy="drop", seed=42, nonnegative=True)
        model = als.fit(train)

        val_pred = model.recommendForAllUsers(100)\
                         .selectExpr("userId", "transform(recommendations, x -> x.movieId) as recommendations")

        predictions_and_labels = val_pred.join(val_truth, "userId")\
                                         .rdd.map(lambda r: (r.recommendations, r.labels))
        
        metrics = RankingMetrics(predictions_and_labels)
        MAP = metrics.meanAveragePrecision

        print(f"rank={rank}, regParam={reg}: MAP@100 = {MAP:.4f}")

        if MAP > best_MAP:
            best_MAP = MAP
            best_rank = rank
            best_reg = reg

print(f"\nBest Model: rank={best_rank}, regParam={best_reg}, MAP@100={best_MAP:.4f}")

spark.stop()
