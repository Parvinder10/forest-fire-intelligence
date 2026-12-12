from src.config import get_dataset_path, MODELS_DIR, OUTPUTS_DIR, VISUALIZATIONS_DIR, ensure_output_dirs
ensure_output_dirs()

from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder

spark = SparkSession.builder \
    .appName("ForestFireEncoding") \
    .master("local[2]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

df = spark.read.csv(
    str(get_dataset_path()),
    header=True,
    inferSchema=True
)

# Select features and target
selected_columns = [
    "latitude", "longitude", "year", "month",
    "season", "daynight", "region", "country",
    "fire_type", "satellite", "instrument",
    "temp_max_c", "wind_max_kmh",
    "precip_mm", "humidity_pct", "fire_intensity"
]

df = df.select(selected_columns)

# Categorical input columns
categorical_cols = [
    "season",
    "daynight",
    "region",
    "country",
    "fire_type",
    "satellite",
    "instrument"
]

# Convert text categories into numerical indexes
indexers = [
    StringIndexer(
        inputCol=col,
        outputCol=col + "_index",
        handleInvalid="keep"
    )
    for col in categorical_cols
]

# Convert indexed categories into one-hot vectors
encoders = [
    OneHotEncoder(
        inputCol=col + "_index",
        outputCol=col + "_encoded"
    )
    for col in categorical_cols
]

# Encode target labels
label_indexer = StringIndexer(
    inputCol="fire_intensity",
    outputCol="label",
    handleInvalid="error"
)

# Create pipeline
pipeline = Pipeline(
    stages=indexers + encoders + [label_indexer]
)

# Fit and transform data
model = pipeline.fit(df)
encoded_df = model.transform(df)

print("\n===== ENCODING COMPLETED =====")

print("Total records:", encoded_df.count())

print("\nEncoded columns:")

encoded_df.select(
    "season_index",
    "daynight_index",
    "region_index",
    "fire_type_index",
    "label"
).show(10, truncate=False)

print("\nTarget label distribution:")

encoded_df.groupBy("label").count().orderBy("label").show()

spark.stop()