from pyspark.sql import SparkSession
spark = SparkSession.builder.appName("hello").getOrCreate()
print("Hello Spark", spark.version)
spark.stop()
