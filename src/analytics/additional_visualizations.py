from src.config import get_dataset_path, MODELS_DIR, OUTPUTS_DIR, VISUALIZATIONS_DIR, ensure_output_dirs
ensure_output_dirs()


import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

df = pd.read_csv(str(get_dataset_path()))

if not os.path.exists("visualizations"):
    os.makedirs("visualizations")


# 1. Monthly Fire Intensity - Stacked Area Chart

monthly_data = pd.crosstab(df["month"], df["fire_intensity"])

monthly_data = monthly_data.reindex(
    columns=["Low", "Moderate", "High", "Extreme"],
    fill_value=0
)

monthly_data = monthly_data.reindex(range(1, 13), fill_value=0)

plt.figure(figsize=(10, 5))

plt.stackplot(
    monthly_data.index,
    monthly_data["Low"],
    monthly_data["Moderate"],
    monthly_data["High"],
    monthly_data["Extreme"],
    labels=["Low", "Moderate", "High", "Extreme"]
)

plt.title("Monthly Fire Intensity Trends")
plt.xlabel("Month")
plt.ylabel("Number of Fire Events")
plt.xticks(range(1, 13))
plt.legend(loc="upper left")
plt.tight_layout()
plt.savefig("visualizations/monthly_intensity_area.png")
plt.show()
plt.close()


# 2. Seasonal Fire Patterns - Polar Bar Chart

season_data = df["season"].value_counts()

angles = np.linspace(0, 2 * np.pi, len(season_data), endpoint=False)

plt.figure(figsize=(7, 7))
ax = plt.subplot(111, polar=True)

ax.bar(angles, season_data.values, width=0.8)

ax.set_xticks(angles)
ax.set_xticklabels(season_data.index)

plt.title("Seasonal Fire Patterns")
plt.savefig("visualizations/seasonal_polar_chart.png")
plt.show()
plt.close()


# 3. Regional Environmental Comparison - Bubble Chart

region_data = df.groupby("region").agg(
    temperature=("temp_max_c", "mean"),
    humidity=("humidity_pct", "mean"),
    wind=("wind_max_kmh", "mean"),
    total_fires=("fire_intensity", "count")
).reset_index()

plt.figure(figsize=(9, 6))

plt.scatter(
    region_data["temperature"],
    region_data["humidity"],
    s=region_data["total_fires"] * 0.8,
    c=region_data["wind"],
    cmap="viridis",
    alpha=0.7
)

for i in range(len(region_data)):
    plt.text(
        region_data["temperature"][i],
        region_data["humidity"][i],
        region_data["region"][i]
    )

plt.colorbar(label="Average Wind Speed")
plt.title("Regional Environmental Comparison")
plt.xlabel("Average Temperature (C)")
plt.ylabel("Average Humidity (%)")
plt.tight_layout()
plt.savefig("visualizations/regional_bubble_chart.png")
plt.show()
plt.close()


# 4. Top Countries - Lollipop Chart

country_data = df["country"].value_counts().head(10)
country_data = country_data.sort_values()

plt.figure(figsize=(9, 6))

plt.hlines(
    y=country_data.index,
    xmin=0,
    xmax=country_data.values
)

plt.plot(country_data.values, country_data.index, "o")

plt.title("Top 10 Countries by Recorded Fire Events")
plt.xlabel("Number of Fire Events")
plt.ylabel("Country")
plt.tight_layout()
plt.savefig("visualizations/top_countries_lollipop.png")
plt.show()
plt.close()


# 5. Environmental Intensity Profile - Radar Chart

environment_columns = [
    "temp_max_c",
    "wind_max_kmh",
    "humidity_pct",
    "precip_mm"
]

average_data = df.groupby("fire_intensity")[
    environment_columns
].mean()

average_data = average_data.reindex(
    ["Low", "Moderate", "High", "Extreme"]
)

# Normalize the values for comparison

minimum = average_data.min()
maximum = average_data.max()

normalized_data = (
    (average_data - minimum) / (maximum - minimum)
)

categories = [
    "Temperature",
    "Wind",
    "Humidity",
    "Rainfall"
]

angles = np.linspace(
    0, 2 * np.pi, len(categories), endpoint=False
).tolist()

angles += angles[:1]

plt.figure(figsize=(8, 7))
ax = plt.subplot(111, polar=True)

for intensity in normalized_data.index:

    values = normalized_data.loc[intensity].tolist()
    values += values[:1]

    ax.plot(angles, values, marker="o", label=intensity)
    ax.fill(angles, values, alpha=0.05)

ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories)

plt.title("Environmental Profile Across Fire Intensity")
plt.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))

plt.tight_layout()
plt.savefig("visualizations/environmental_radar_chart.png")
plt.show()
plt.close()


print("All five additional visualizations completed!")
