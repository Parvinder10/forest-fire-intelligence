from src.config import get_dataset_path, MODELS_DIR, OUTPUTS_DIR, VISUALIZATIONS_DIR, ensure_output_dirs
ensure_output_dirs()


from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, when, avg

# 1. Start Spark Session
spark = SparkSession.builder \
    .appName("ForestFireWeatherDataCleaning") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# 2. Load the original dataset
file_path = str(get_dataset_path())

df = spark.read.csv(
    file_path,
    header=True,
    inferSchema=True
)

print("\n========== ORIGINAL DATASET ==========")
print("Total Records:", df.count())
print("Total Columns:", len(df.columns))

# 3. Select weather columns
weather_columns = [
    "temp_max_c",
    "humidity_pct",
    "wind_max_kmh",
    "precip_mm"
]

print("\n========== MISSING VALUES BEFORE CLEANING ==========")

for column_name in weather_columns:
    missing_count = df.filter(
        col(column_name).isNull()
    ).count()

    print(column_name, ":", missing_count)

# 4. Calculate mean values for weather columns
mean_values = df.select([
    avg(col(c)).alias(c) for c in weather_columns
]).first()

# 5. Fill missing weather values if present
for column_name in weather_columns:
    mean_value = mean_values[column_name]

    if mean_value is not None:
        df = df.fillna({
            column_name: mean_value
        })

# 6. Verify missing values after cleaning
print("\n========== MISSING VALUES AFTER CLEANING ==========")

for column_name in weather_columns:
    missing_count = df.filter(
        col(column_name).isNull()
    ).count()

    print(column_name, ":", missing_count)

# 7. Display cleaned weather data
print("\n========== CLEANED WEATHER DATA ==========")

df.select(weather_columns).show(10, truncate=False)

# 8. Summary statistics
print("\n========== WEATHER SUMMARY ==========")

df.select(weather_columns).describe().show()

print("\nWeather data cleaning completed successfully!")

spark.stop()
