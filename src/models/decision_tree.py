from src.config import get_dataset_path, MODELS_DIR, OUTPUTS_DIR, VISUALIZATIONS_DIR, ensure_output_dirs
ensure_output_dirs()

from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.classification import DecisionTreeClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

spark = SparkSession.builder \
    .appName("ForestFireDecisionTree") \
    .master("local[2]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# Load dataset
df = spark.read.csv(
    str(get_dataset_path()),
    header=True,
    inferSchema=True
)

# Categorical features
categorical_cols = [
    "season", "daynight", "region", "country",
    "fire_type", "satellite", "instrument"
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

# Numerical columns
numeric_cols = [
    "latitude", "longitude", "year", "month",
    "temp_max_c", "wind_max_kmh",
    "precip_mm", "humidity_pct"
]

encoded_cols = [c + "_encoded" for c in categorical_cols]

# Assemble features
assembler = VectorAssembler(
    inputCols=numeric_cols + encoded_cols,
    outputCol="features"
)

# Decision Tree classifier
dt = DecisionTreeClassifier(
    labelCol="label",
    featuresCol="features",
    maxDepth=10,
    seed=42
)

# Pipeline
pipeline = Pipeline(
    stages=indexers + encoders + [
        label_indexer, assembler, dt
    ]
)

# Split dataset
training_data, testing_data = df.randomSplit(
    [0.8, 0.2],
    seed=42
)

# Train model
print("\nTraining Decision Tree Model...")

model = pipeline.fit(training_data)

print("Training completed!")

# Predictions
predictions = model.transform(testing_data)

# Evaluate accuracy
evaluator = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="accuracy"
)

accuracy = evaluator.evaluate(predictions)

print("\n===== DECISION TREE RESULTS =====")

print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nSample Predictions:")

predictions.select(
    "label", "prediction"
).show(10)

# Save model
model.write().overwrite().save(
    str(MODELS_DIR / "decision_tree_model")
)

print("Decision Tree model saved!")

spark.stop()