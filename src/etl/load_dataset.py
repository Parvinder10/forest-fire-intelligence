from src.config import get_dataset_path, MODELS_DIR, OUTPUTS_DIR, VISUALIZATIONS_DIR, ensure_output_dirs
ensure_output_dirs()

from pyspark.sql import SparkSession

# Create Spark session
spark = SparkSession.builder \
    .appName("ForestFireIntensityClassification") \
    .master("local[2]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# Load CSV dataset
df = spark.read.csv(
    str(get_dataset_path()),
    header=True,
    inferSchema=True
)

# Display dataset information
print("TOTAL ROWS:", df.count())
print("TOTAL COLUMNS:", len(df.columns))

print("\nCOLUMN NAMES:")
print(df.columns)

print("\nDATA TYPES:")
df.printSchema()

print("\nFIRST 5 RECORDS:")
df.show(5, truncate=False)

spark.stop()