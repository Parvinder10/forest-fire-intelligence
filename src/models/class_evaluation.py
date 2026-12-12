from src.config import get_dataset_path, MODELS_DIR, OUTPUTS_DIR, VISUALIZATIONS_DIR, ensure_output_dirs
ensure_output_dirs()


from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.classification import RandomForestClassifier

from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Start Spark
spark = SparkSession.builder \
    .appName("ForestFireClassEvaluation") \
    .master("local[2]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# Load dataset
df = spark.read.csv(
    str(get_dataset_path()),
    header=True,
    inferSchema=True
)

# Features
categorical_columns = [
    "season", "daynight", "region", "country",
    "fire_type", "satellite", "instrument"
]

numeric_columns = [
    "latitude", "longitude", "year", "month",
    "temp_max_c", "wind_max_kmh", "precip_mm", "humidity_pct"
]

# Split data
training_data, testing_data = df.randomSplit(
    [0.8, 0.2], seed=42
)

# Preprocessing
indexers = [
    StringIndexer(
        inputCol=col,
        outputCol=col + "_index",
        handleInvalid="keep"
    )
    for col in categorical_columns
]

encoder = OneHotEncoder(
    inputCols=[col + "_index" for col in categorical_columns],
    outputCols=[col + "_encoded" for col in categorical_columns]
)

label_indexer = StringIndexer(
    inputCol="fire_intensity",
    outputCol="label",
    handleInvalid="keep"
)

assembler = VectorAssembler(
    inputCols=numeric_columns +
    [col + "_encoded" for col in categorical_columns],
    outputCol="features"
)

classifier = RandomForestClassifier(
    featuresCol="features",
    labelCol="label",
    numTrees=100,
    maxDepth=10,
    seed=42
)

# Build and train pipeline
pipeline = Pipeline(stages=
    indexers + [encoder, label_indexer, assembler, classifier]
)

model = pipeline.fit(training_data)

# Predict test data
predictions = model.transform(testing_data)

# Get actual and predicted labels
results = predictions.select("label", "prediction").collect()

actual = [int(row["label"]) for row in results]
predicted = [int(row["prediction"]) for row in results]

# Get original class names
class_names = model.stages[len(indexers) + 1].labels

print("\nCLASS-WISE PERFORMANCE:\n")

print(classification_report(
    actual,
    predicted,
    labels=list(range(len(class_names))),
    target_names=class_names,
    zero_division=0
))

# Create confusion matrix
cm = confusion_matrix(
    actual,
    predicted,
    labels=list(range(len(class_names)))
)

# Create visualization folder
os.makedirs("visualizations", exist_ok=True)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("Random Forest - Confusion Matrix")
plt.xlabel("Predicted Intensity")
plt.ylabel("Actual Intensity")
plt.tight_layout()

plt.savefig(
    "visualizations/random_forest_confusion_matrix.png",
    dpi=300
)

plt.show()

print("\nConfusion matrix saved successfully!")

spark.stop()
