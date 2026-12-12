from src.config import get_dataset_path, MODELS_DIR, OUTPUTS_DIR, VISUALIZATIONS_DIR, ensure_output_dirs
ensure_output_dirs()

from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.classification import RandomForestClassifier, DecisionTreeClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

spark = SparkSession.builder \
    .appName("ForestFireModelComparison") \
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
    "season", "daynight", "region", "country",
    "fire_type", "satellite", "instrument"
]

# Numerical columns
numeric_cols = [
    "latitude", "longitude", "year", "month",
    "temp_max_c", "wind_max_kmh",
    "precip_mm", "humidity_pct"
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

encoded_cols = [c + "_encoded" for c in categorical_cols]

assembler = VectorAssembler(
    inputCols=numeric_cols + encoded_cols,
    outputCol="features"
)

# Define models
rf = RandomForestClassifier(
    labelCol="label",
    featuresCol="features",
    numTrees=100,
    maxDepth=10,
    seed=42
)

dt = DecisionTreeClassifier(
    labelCol="label",
    featuresCol="features",
    maxDepth=10,
    seed=42
)

# Split data
training_data, testing_data = df.randomSplit(
    [0.8, 0.2],
    seed=42
)

models = {
    "Random Forest": rf,
    "Decision Tree": dt
}

metrics = [
    "accuracy",
    "weightedPrecision",
    "weightedRecall",
    "f1"
]

results = []

for name, classifier in models.items():

    print("\nTraining:", name)

    pipeline = Pipeline(
        stages=indexers + encoders + [
            label_indexer,
            assembler,
            classifier
        ]
    )

    model = pipeline.fit(training_data)

    predictions = model.transform(testing_data)

    scores = {}

    for metric in metrics:

        evaluator = MulticlassClassificationEvaluator(
            labelCol="label",
            predictionCol="prediction",
            metricName=metric
        )

        scores[metric] = evaluator.evaluate(predictions)

    results.append((name, scores))

# Display comparison
print("\n===== MODEL COMPARISON =====")

for name, scores in results:

    print("\nModel:", name)

    for metric, score in scores.items():

        print(metric, ":", round(score, 4))

spark.stop()