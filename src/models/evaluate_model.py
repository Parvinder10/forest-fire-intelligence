from src.config import get_dataset_path, MODELS_DIR, OUTPUTS_DIR, VISUALIZATIONS_DIR, ensure_output_dirs
ensure_output_dirs()

from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

spark = SparkSession.builder \
    .appName("ForestFireModelEvaluation") \
    .master("local[2]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# Load dataset
df = spark.read.csv(
    str(get_dataset_path()),
    header=True,
    inferSchema=True
)

categorical_cols = [
    "season", "daynight", "region", "country",
    "fire_type", "satellite", "instrument"
]

# Preprocessing
indexers = [
    StringIndexer(
        inputCol=c,
        outputCol=c + "_index",
        handleInvalid="keep"
    )
    for c in categorical_cols
]

encoders = [
    OneHotEncoder(
        inputCol=c + "_index",
        outputCol=c + "_encoded"
    )
    for c in categorical_cols
]

label_indexer = StringIndexer(
    inputCol="fire_intensity",
    outputCol="label"
)

numeric_cols = [
    "latitude", "longitude", "year", "month",
    "temp_max_c", "wind_max_kmh",
    "precip_mm", "humidity_pct"
]

encoded_cols = [c + "_encoded" for c in categorical_cols]

assembler = VectorAssembler(
    inputCols=numeric_cols + encoded_cols,
    outputCol="features"
)

rf = RandomForestClassifier(
    labelCol="label",
    featuresCol="features",
    numTrees=100,
    maxDepth=10,
    seed=42
)

pipeline = Pipeline(
    stages=indexers + encoders + [
        label_indexer, assembler, rf
    ]
)

# Split data
training_data, testing_data = df.randomSplit(
    [0.8, 0.2],
    seed=42
)

# Train model
model = pipeline.fit(training_data)

# Predict
predictions = model.transform(testing_data)

# Evaluators
metrics = ["accuracy", "weightedPrecision",
           "weightedRecall", "f1"]

print("\n===== MODEL EVALUATION =====")

for metric in metrics:

    evaluator = MulticlassClassificationEvaluator(
        labelCol="label",
        predictionCol="prediction",
        metricName=metric
    )

    score = evaluator.evaluate(predictions)

    print(metric, ":", round(score, 4))

# Confusion matrix
print("\n===== CONFUSION MATRIX =====")

predictions.groupBy(
    "label", "prediction"
).count().orderBy(
    "label", "prediction"
).show()

# Save trained model
model.write().overwrite().save(
    str(MODELS_DIR / "random_forest_model")
)

print("\nModel saved successfully!")

spark.stop()