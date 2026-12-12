from src.config import get_dataset_path, MODELS_DIR, OUTPUTS_DIR, VISUALIZATIONS_DIR, ensure_output_dirs
ensure_output_dirs()


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

df = pd.read_csv(str(get_dataset_path()))

if not os.path.exists("visualizations"):
    os.makedirs("visualizations")

# 1. Fire Intensity Distribution - Bar Chart

plt.figure(figsize=(8, 5))

df["fire_intensity"].value_counts().reindex(
    ["Low", "Moderate", "High", "Extreme"]
).plot(kind="bar")

plt.title("Forest Fire Intensity Distribution")
plt.xlabel("Fire Intensity")
plt.ylabel("Number of Fires")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("visualizations/fire_intensity_distribution.png")
plt.show()
plt.close()


# 2. Geographic Distribution - Scatter Plot

plt.figure(figsize=(10, 6))

plt.scatter(df["longitude"], df["latitude"],
            c=df["fire_intensity"].map({
                "Low": 1, "Moderate": 2,
                "High": 3, "Extreme": 4
            }), cmap="YlOrRd", alpha=0.6)

plt.title("Geographic Distribution of Forest Fires")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.colorbar(label="Fire Intensity")
plt.tight_layout()
plt.savefig("visualizations/geographic_fire_distribution.png")
plt.show()
plt.close()


# 3. Temperature Analysis - Histogram

plt.figure(figsize=(8, 5))

plt.hist(df["temp_max_c"], bins=25, edgecolor="black")

plt.title("Distribution of Maximum Temperature")
plt.xlabel("Maximum Temperature (C)")
plt.ylabel("Number of Fire Events")

plt.tight_layout()
plt.savefig("visualizations/temperature_analysis.png")
plt.show()
plt.close()

# 4. Wind Speed Analysis - Histogram

plt.figure(figsize=(8, 5))

plt.hist(df["wind_max_kmh"], bins=25, edgecolor="black")

plt.title("Distribution of Wind Speed")
plt.xlabel("Wind Speed (km/h)")
plt.ylabel("Number of Fire Events")
plt.tight_layout()
plt.savefig("visualizations/wind_analysis.png")
plt.show()
plt.close()


# 5. Humidity Analysis - Line Chart

humidity = df.groupby("fire_intensity")["humidity_pct"].mean()
humidity = humidity.reindex(["Low", "Moderate", "High", "Extreme"])

plt.figure(figsize=(8, 5))

plt.plot(humidity.index, humidity.values, marker="o")

plt.title("Average Humidity Across Fire Intensity")
plt.xlabel("Fire Intensity")
plt.ylabel("Average Humidity (%)")
plt.tight_layout()
plt.savefig("visualizations/humidity_analysis.png")
plt.show()
plt.close()


# 6. Rainfall Analysis - Bar Chart

rainfall = df.groupby("fire_intensity")["precip_mm"].mean()
rainfall = rainfall.reindex(["Low", "Moderate", "High", "Extreme"])

plt.figure(figsize=(8, 5))

plt.bar(rainfall.index, rainfall.values)

plt.title("Average Rainfall Across Fire Intensity")
plt.xlabel("Fire Intensity")
plt.ylabel("Average Precipitation (mm)")
plt.tight_layout()
plt.savefig("visualizations/rainfall_analysis.png")
plt.show()
plt.close()


print("All six visualizations completed!")
