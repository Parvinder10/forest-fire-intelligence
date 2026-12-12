from src.config import get_dataset_path, MODELS_DIR, OUTPUTS_DIR, VISUALIZATIONS_DIR, ensure_output_dirs
ensure_output_dirs()

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, when

spark = SparkSession.builder \
    .appName("ForestFireDataQuality") \
    .master("local[2]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

df = spark.read.csv(
    str(get_dataset_path()),
    header=True,
    inferSchema=True
)

print("\n========== MISSING VALUES ==========")

df.select([
    count(when(col(c).isNull(), c)).alias(c)
    for c in df.columns
]).show(truncate=False)

print("\n========== DUPLICATE RECORDS ==========")

total_rows = df.count()
unique_rows = df.dropDuplicates().count()

print("Total rows:", total_rows)
print("Unique rows:", unique_rows)
print("Duplicate rows:", total_rows - unique_rows)

print("\n========== FIRE INTENSITY DISTRIBUTION ==========")

df.groupBy("fire_intensity") \
    .count() \
    .orderBy("fire_intensity") \
    .show()

print("\n========== NUMERICAL SUMMARY ==========")

df.describe(
    "brightness_k",
    "frp_mw",
    "temp_max_c",
    "wind_max_kmh",
    "precip_mm",
    "humidity_pct"
).show()

spark.stop()