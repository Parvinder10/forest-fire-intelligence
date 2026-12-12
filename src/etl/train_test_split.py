from src.config import get_dataset_path, MODELS_DIR, OUTPUTS_DIR, VISUALIZATIONS_DIR, ensure_output_dirs
ensure_output_dirs()

from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler

spark = SparkSession.builder \
    .appName("ForestFireFeatureAssembly") \
    .master("local[2]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# Load dataset
df = spark.read.csv(
    str(get_dataset_path()),
    header=True,
    inferSchema=True
)

# Categorical columns
categorical_cols = [
    "season",
    "daynight",
    "region",
    "country",
    "fire_type",
    "satellite",
    "instrument"
]

# Convert categories into indexes
indexers = [
    StringIndexer(
        inputCol=c,
        outputCol=c + "_index",
        handleInvalid="keep"
    )
    for c in categorical_cols
]

# One-hot encoding
encoders = [
    OneHotEncoder(
        inputCol=c + "_index",
        outputCol=c + "_encoded"
    )
    for c in categorical_cols
]

# Convert target into numerical labels
label_indexer = StringIndexer(
    inputCol="fire_intensity",
    outputCol="label"
)

# Numerical features
numeric_cols = [
    "latitude",
    "longitude",
    "year",
    "month",
    "temp_max_c",
    "wind_max_kmh",
    "precip_mm",
    "humidity_pct"
]

# Combine all features
encoded_cols = [c + "_encoded" for c in categorical_cols]

assembler = VectorAssembler(
    inputCols=numeric_cols + encoded_cols,
    outputCol="features"
)

# Create pipeline
pipeline = Pipeline(
    stages=indexers + encoders + [
        label_indexer,
        assembler
    ]
)

# Transform dataset
model = pipeline.fit(df)
final_df = model.transform(df)

# Keep only required columns
final_df = final_df.select("features", "label")

print("\n===== FINAL DATASET =====")

final_df.show(5, truncate=False)

print("Total records:", final_df.count())

# Split dataset: 80% training, 20% testing
training_data, testing_data = final_df.randomSplit(
    [0.8, 0.2],
    seed=42
)

print("\n===== TRAIN TEST SPLIT =====")

print("Training records:", training_data.count())
print("Testing records:", testing_data.count())

spark.stop()