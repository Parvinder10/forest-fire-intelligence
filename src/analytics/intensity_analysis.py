from src.config import get_dataset_path, MODELS_DIR, OUTPUTS_DIR, VISUALIZATIONS_DIR, ensure_output_dirs
ensure_output_dirs()

from pyspark.sql import SparkSession
from pyspark.sql.functions import avg, min, max, count

spark = SparkSession.builder \
    .appName("FireIntensityAnalysis") \
    .master("local[2]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

df = spark.read.csv(
    str(get_dataset_path()),
    header=True,
    inferSchema=True
)

print("\n===== INTENSITY-WISE ANALYSIS =====")

df.groupBy("fire_intensity").agg(
    count("*").alias("Total_Records"),
    avg("brightness_k").alias("Average_Brightness"),
    avg("frp_mw").alias("Average_FRP"),
    min("frp_mw").alias("Minimum_FRP"),
    max("frp_mw").alias("Maximum_FRP")
).orderBy("fire_intensity").show(truncate=False)

spark.stop()