from src.config import get_dataset_path, MODELS_DIR, OUTPUTS_DIR, VISUALIZATIONS_DIR, ensure_output_dirs
ensure_output_dirs()


import pandas as pd
import plotly.express as px

# ---------------------------------------
# 1. Load the existing forest fire dataset
# ---------------------------------------

file_path = str(get_dataset_path())
df = pd.read_csv(file_path)

print("\nFOREST FIRE GEOGRAPHICAL ANALYSIS")
print("=" * 45)

# ---------------------------------------
# 2. Prepare geographical information
# ---------------------------------------

df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")

df = df.dropna(subset=["latitude", "longitude"])

# Remove invalid geographical coordinates
df = df[
    df["latitude"].between(-90, 90) &
    df["longitude"].between(-180, 180)
].copy()

print("Valid fire locations:", len(df))
print("Regions covered:", df["region"].nunique())
print("Countries covered:", df["country"].nunique())

# ---------------------------------------
# 3. Analyse fire intensity by region
# ---------------------------------------

region_analysis = (
    df.groupby("region")
    .agg(
        total_fires=("fire_intensity", "count"),
        average_temperature=("temp_max_c", "mean"),
        average_humidity=("humidity_pct", "mean"),
        average_wind=("wind_max_kmh", "mean")
    )
    .reset_index()
    .sort_values("total_fires", ascending=False)
)

print("\nREGIONAL FIRE HOTSPOT SUMMARY")
print(region_analysis.to_string(index=False))

# ---------------------------------------
# 4. Create geographical hotspot map
# ---------------------------------------

fig = px.scatter_geo(
    df,
    lat="latitude",
    lon="longitude",
    color="fire_intensity",
    hover_name="region",
    hover_data={
        "country": True,
        "temp_max_c": ":.1f",
        "humidity_pct": ":.1f",
        "wind_max_kmh": ":.1f",
        "precip_mm": ":.2f",
        "latitude": ":.3f",
        "longitude": ":.3f"
    },
    color_discrete_map={
        "Low": "#2ecc71",
        "Moderate": "#f1c40f",
        "High": "#e67e22",
        "Extreme": "#e74c3c"
    },
    projection="natural earth",
    title="Global Forest Fire Hotspots by Observed Fire Intensity"
)

fig.update_traces(
    marker=dict(size=6, opacity=0.75)
)

fig.update_layout(
    title_x=0.5,
    template="plotly_dark",
    height=700,
    geo=dict(
        showland=True,
        landcolor="#263238",
        showocean=True,
        oceancolor="#101820",
        showcountries=True,
        countrycolor="#607d8b",
        showcoastlines=True
    ),
    legend_title_text="Observed Fire Intensity"
)

# ---------------------------------------
# 5. Save geographical map
# ---------------------------------------

output_file = str(VISUALIZATIONS_DIR / "forest_fire_hotspot_map.html")

fig.write_html(output_file)

print("\nMap saved successfully!")
print(output_file)

# ---------------------------------------
# 6. Display the map
# ---------------------------------------

fig.show()
