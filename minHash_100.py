from pyspark.sql import SparkSession
from pyspark.sql.functions import collect_set
from pyspark.ml.feature import HashingTF, MinHashLSH

def main():
    spark = SparkSession.builder \
        .appName("MovieLens MinHashLSH Demo") \
        .getOrCreate()

    ratings = spark.read.csv(
        "hdfs:///user/zw4721_nyu_edu/ml-latest-small/ratings.csv",
        header=True, inferSchema=True
    )

    userMovies = ratings.groupBy("userId") \
        .agg(collect_set("movieId").alias("movieIds"))

    hashingTF = HashingTF(
        inputCol="movieIds",
        outputCol="features",
        numFeatures=1 << 14  
    )
    featurized = hashingTF.transform(userMovies)

    mh = MinHashLSH(
        inputCol="features",
        outputCol="hashes",
        numHashTables=5
    )
    model = mh.fit(featurized)


    sim = model.approxSimilarityJoin(
        featurized, featurized,
        1.0,  
        distCol="JaccardDistance"
    ) \
    .filter("datasetA.userId < datasetB.userId") \
    .selectExpr(
        "datasetA.userId as userA",
        "datasetB.userId as userB",
        "1.0 - JaccardDistance as estJaccard"  
    ) \
    .orderBy("JaccardDistance") \
    .limit(100)

    sim.show(100, truncate=False)
    sim.write.csv(
        "hdfs:///user/zw4721_nyu_edu/top100_minhash_pairs",
        header=True, mode="overwrite"
    )

    spark.stop()


if __name__ == "__main__":
    main()
