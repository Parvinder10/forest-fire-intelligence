"""Shared PySpark MLlib feature-pipeline helpers."""

from pyspark.ml import Pipeline
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler

from src.config import CATEGORICAL_COLS, NUMERIC_COLS, TARGET_COL


def build_feature_stages(handle_invalid: str = "keep"):
    """Build leakage-free indexing, one-hot encoding, and vector assembly stages."""
    indexers = [
        StringIndexer(
            inputCol=col_name,
            outputCol=f"{col_name}_index",
            handleInvalid=handle_invalid,
        )
        for col_name in CATEGORICAL_COLS
    ]
    encoder = OneHotEncoder(
        inputCols=[f"{col_name}_index" for col_name in CATEGORICAL_COLS],
        outputCols=[f"{col_name}_encoded" for col_name in CATEGORICAL_COLS],
    )
    label_indexer = StringIndexer(
        inputCol=TARGET_COL,
        outputCol="label",
        handleInvalid=handle_invalid,
    )
    assembler = VectorAssembler(
        inputCols=NUMERIC_COLS + [f"{col_name}_encoded" for col_name in CATEGORICAL_COLS],
        outputCol="features",
    )
    return indexers + [encoder, label_indexer, assembler]


def build_classification_pipeline(classifier, handle_invalid: str = "keep") -> Pipeline:
    """Wrap preprocessing stages and classifier into a single Spark Pipeline."""
    return Pipeline(stages=build_feature_stages(handle_invalid=handle_invalid) + [classifier])
