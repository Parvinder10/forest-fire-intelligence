from src.config import get_dataset_path, MODELS_DIR, OUTPUTS_DIR, VISUALIZATIONS_DIR, ensure_output_dirs
ensure_output_dirs()

from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

spark = SparkSession.builder \
    .appName("ForestFireRandomForest") \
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

# Index categorical columns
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

# Encode target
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

encoded_cols = [c + "_encoded" for c in categorical_cols]

# Assemble features
assembler = VectorAssembler(
    inputCols=numeric_cols + encoded_cols,
    outputCol="features"
)

# Random Forest model
rf = RandomForestClassifier(
    labelCol="label",
    featuresCol="features",
    numTrees=100,
    maxDepth=10,
    seed=42
)

# Create pipeline
pipeline = Pipeline(
    stages=indexers + encoders + [
        label_indexer,
        assembler,
        rf
    ]
)

# Split dataset
training_data, testing_data = df.randomSplit(
    [0.8, 0.2],
    seed=42
)

print("Training records:", training_data.count())
print("Testing records:", testing_data.count())

# Train model
print("\nTraining Random Forest Model...")

model = pipeline.fit(training_data)

print("Model training completed!")

# Make predictions
predictions = model.transform(testing_data)

print("\n===== PREDICTIONS =====")

predictions.select(
    "label",
    "prediction",
    "probability"
).show(10, truncate=False)

# Evaluate accuracy
evaluator = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="accuracy"
)

accuracy = evaluator.evaluate(predictions)

print("\n===== MODEL PERFORMANCE =====")
print("Random Forest Accuracy:", round(accuracy * 100, 2), "%")

spark.stop()