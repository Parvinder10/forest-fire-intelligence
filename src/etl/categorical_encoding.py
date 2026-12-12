from src.config import get_dataset_path, MODELS_DIR, OUTPUTS_DIR, VISUALIZATIONS_DIR, ensure_output_dirs
ensure_output_dirs()


import pandas as pd
import os

# 1. Load original dataset
file_path = str(get_dataset_path())

df = pd.read_csv(file_path)

print("========== ORIGINAL DATASET ==========")
print("Rows:", len(df))
print("Columns:", len(df.columns))

# 2. Extract day from acquisition date
df["day_of_month"] = pd.to_datetime(
    df["acq_date"]
).dt.day

# 3. Prepare categorical columns
categorical_columns = [
    "month",
    "day_of_month",
    "season",
    "daynight",
    "region",
    "country",
    "fire_type",
    "satellite",
    "instrument",
    "confidence"
]

# 4. Encode categorical columns
print("\n========== CATEGORICAL ENCODING ==========")

for column in categorical_columns:

    df[column + "_index"], categories = pd.factorize(
        df[column].astype(str),
        sort=True
    )

    print(
        column,
        "->",
        column + "_index",
        "| Unique categories:",
        len(categories)
    )

# 5. Display encoded records
print("\n========== ENCODED DATA ==========")

print(
    df[
        [
            "month", "month_index",
            "season", "season_index",
            "daynight", "daynight_index"
        ]
    ].head(10).to_string(index=False)
)

# 6. Save encoded dataset
output_folder = str(OUTPUTS_DIR)

output_file = os.path.join(
    output_folder,
    "encoded_categorical_data.csv"
)

df.to_csv(output_file, index=False)

# 7. Final verification
print("\n========== FINAL RESULTS ==========")
print("Total records:", len(df))
print("Total columns:", len(df.columns))
print("Encoded columns:", len(categorical_columns))
print("Saved file:", output_file)

print("\nCategorical encoding completed successfully!")
