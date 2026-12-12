from src.config import get_dataset_path, MODELS_DIR, OUTPUTS_DIR, VISUALIZATIONS_DIR, ensure_output_dirs
ensure_output_dirs()

from pyspark.sql import SparkSession

spark = SparkSession.builder \
    .appName("ForestFireDataPreparation") \
    .master("local[2]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

df = spark.read.csv(
    str(get_dataset_path()),
    header=True,
    inferSchema=True
)

# Select useful columns
selected_columns = [
    "latitude",
    "longitude",
    "year",
    "month",
    "season",
    "daynight",
    "region",
    "country",
    "fire_type",
    "satellite",
    "instrument",
    "temp_max_c",
    "wind_max_kmh",
    "precip_mm",
    "humidity_pct",
    "fire_intensity"
]

prepared_df = df.select(selected_columns)

print("\n===== PREPARED DATASET =====")

print("Total rows:", prepared_df.count())
print("Total columns:", len(prepared_df.columns))

print("\nSelected columns:")
print(prepared_df.columns)

print("\nFirst 5 records:")
prepared_df.show(5, truncate=False)

spark.stop()