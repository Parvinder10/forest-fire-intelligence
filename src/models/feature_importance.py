from src.config import get_dataset_path, MODELS_DIR, OUTPUTS_DIR, VISUALIZATIONS_DIR, ensure_output_dirs
ensure_output_dirs()


from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.classification import RandomForestClassifier

import matplotlib.pyplot as plt
import pandas as pd
import os

# 1. Start Spark
spark = SparkSession.builder \
    .appName("ForestFireFeatureImportance") \
    .master("local[2]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# 2. Load dataset
df = spark.read.csv(
    str(get_dataset_path()),
    header=True,
    inferSchema=True
)

# 3. Define features
categorical_columns = [
    "season", "daynight", "region", "country",
    "fire_type", "satellite", "instrument"
]

numeric_columns = [
    "latitude", "longitude", "year", "month",
    "temp_max_c", "wind_max_kmh", "precip_mm", "humidity_pct"
]

# 4. Split data
training_data, testing_data = df.randomSplit(
    [0.8, 0.2], seed=42
)

# 5. Preprocessing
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

# 6. Random Forest model
classifier = RandomForestClassifier(
    featuresCol="features",
    labelCol="label",
    numTrees=100,
    maxDepth=10,
    seed=42
)

pipeline = Pipeline(stages=
    indexers + [encoder, label_indexer, assembler, classifier]
)

# 7. Train model
print("Training Random Forest model...")

model = pipeline.fit(training_data)

# 8. Extract feature importance
rf_model = model.stages[-1]

importances = rf_model.featureImportances.toArray()

# Get feature names from Spark metadata
feature_metadata = model.transform(testing_data.limit(1)) \
    .schema["features"].metadata["ml_attr"]["attrs"]

feature_names = [None] * len(importances)

for attribute_group in feature_metadata.values():
    for attribute in attribute_group:
        feature_names[attribute["idx"]] = attribute["name"]

# Handle any missing names
for i in range(len(feature_names)):
    if feature_names[i] is None:
        feature_names[i] = "Feature_" + str(i)

# 9. Create importance table
importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nTOP 15 IMPORTANT FEATURES:")
print(importance_df.head(15).to_string(index=False))

# 10. Create visualization
top_features = importance_df.head(15).sort_values(
    by="Importance",
    ascending=True
)

os.makedirs("visualizations", exist_ok=True)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.title("Random Forest - Top 15 Feature Importances")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.tight_layout()

plt.savefig(
    "visualizations/feature_importance.png",
    dpi=300
)

plt.show()

print("\nFeature importance chart saved successfully!")

spark.stop()
