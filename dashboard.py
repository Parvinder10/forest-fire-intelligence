
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os

# PAGE CONFIGURATION
st.set_page_config(
    page_title="Forest Fire Intelligence",
    page_icon="🌲",
    layout="wide"
)

# CUSTOM DESIGN
st.markdown("""
<style>
.stApp {background-color:#101C19; color:#E8F1ED;}
[data-testid="stSidebar"] {background-color:#192D25;}
div[data-testid="stMetric"] {
    background:#203B30;
    padding:15px;
    border-radius:12px;
}
h1,h2,h3 {color:#A9D6B5;}
</style>
""", unsafe_allow_html=True)

# HEADER
st.title("🌲 Forest Fire Intelligence Dashboard")
st.caption("Interactive Wildfire Analytics | Data Exploration and Pattern Analysis")

from src.config import REQUIRED_DASHBOARD_COLS, get_dataset_path

# LOAD DATA
DATA_PATH = get_dataset_path()

@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)
    data["acq_date"] = pd.to_datetime(data["acq_date"], errors="coerce")
    return data

if not DATA_PATH.exists():
    st.error("Dataset not found. Place wildfire_multi_region_dataset.csv inside data/ or set WILDFIRE_DATA_PATH.")
    st.stop()

df = load_data()

# CHECK REQUIRED COLUMNS
missing = [c for c in REQUIRED_DASHBOARD_COLS if c not in df.columns]
if missing:
    st.error(f"Missing columns: {missing}")
    st.stop()

# SIDEBAR FILTERS
st.sidebar.title("🎛️ Explore Fire Data")

region = st.sidebar.selectbox(
    "Region", ["All"] + sorted(df["region"].dropna().unique())
)
country = st.sidebar.selectbox(
    "Country", ["All"] + sorted(df["country"].dropna().unique())
)
year = st.sidebar.selectbox(
    "Year", ["All"] + sorted(df["year"].dropna().unique())
)
season = st.sidebar.selectbox(
    "Season", ["All"] + sorted(df["season"].dropna().unique())
)
intensity = st.sidebar.selectbox(
    "Intensity", ["All"] + sorted(df["fire_intensity"].dropna().unique())
)
period = st.sidebar.selectbox(
    "Day / Night", ["All"] + sorted(df["daynight"].dropna().unique())
)

data = df.copy()

for column, value in [
    ("region", region), ("country", country),
    ("year", year), ("season", season),
    ("fire_intensity", intensity), ("daynight", period)
]:
    if value != "All":
        data = data[data[column] == value]

if data.empty:
    st.warning("No records match your selected filters.")
    st.stop()

# KPI CARDS
st.subheader("📊 Key Performance Indicators")

a, b, c, d = st.columns(4)
a.metric("Fire Events", f"{len(data):,}")
b.metric("Countries", data["country"].nunique())
c.metric("Regions", data["region"].nunique())
d.metric("Average Temperature", f"{data['temp_max_c'].mean():.1f} °C")

st.divider()

# TABS
tab1, tab2, tab3, tab4 = st.tabs([
    "🔥 Fire Intelligence",
    "🌍 Geographic Exploration",
    "🌡️ Environment Analytics",
    "🛰️ Detection & Insights"
])

# TAB 1: FIRE INTELLIGENCE
with tab1:

    st.subheader("Fire Intensity Composition")

    counts = data["fire_intensity"].value_counts().reset_index()
    counts.columns = ["Intensity", "Events"]

    fig = px.pie(
        counts, names="Intensity", values="Events",
        hole=0.6, color="Intensity",
        title="Intensity Composition",
        color_discrete_sequence=px.colors.sequential.Teal
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Intensity Comparison Across Seasons")

    seasonal = pd.crosstab(data["season"], data["fire_intensity"])
    fig = px.imshow(
        seasonal, text_auto=True, aspect="auto",
        color_continuous_scale="Greens",
        title="Season vs Fire Intensity"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Fire Event Calendar")

    calendar = data.dropna(subset=["acq_date"]).copy()
    calendar["date"] = calendar["acq_date"].dt.date

    daily = calendar.groupby("date").size().reset_index(name="Events")
    daily["date"] = pd.to_datetime(daily["date"])
    daily["day"] = daily["date"].dt.day
    daily["month"] = daily["date"].dt.strftime("%b")
    daily["weekday"] = daily["date"].dt.day_name()

    fig = px.density_heatmap(
        daily, x="day", y="month", z="Events",
        histfunc="sum", nbinsx=31,
        color_continuous_scale="Teal",
        title="Daily Fire Event Activity by Month"
    )
    st.plotly_chart(fig, use_container_width=True)

# TAB 2: GEOGRAPHIC EXPLORATION
with tab2:
    st.subheader("Global Wildfire Geographic Hotspots")
    locations = data.dropna(subset=["latitude", "longitude"]).copy()
    locations["latitude"] = pd.to_numeric(locations["latitude"], errors="coerce")
    locations["longitude"] = pd.to_numeric(locations["longitude"], errors="coerce")
    locations = locations.dropna(subset=["latitude", "longitude"])
    fig = px.scatter_geo(
        locations,
        lat="latitude",
        lon="longitude",
        color="fire_intensity",
        hover_name="country",
        hover_data=["region", "season", "fire_type", "confidence"],
        title="Individual Wildfire Events",
        projection="natural earth"
    )
    st.plotly_chart(fig, use_container_width=True)

# TAB 3: ENVIRONMENT ANALYTICS
with tab3:

    st.subheader("Environmental Correlation")

    environment = [
        "temp_max_c", "wind_max_kmh",
        "precip_mm", "humidity_pct"
    ]

    correlation = data[environment].corr()

    fig = px.imshow(
        correlation, text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1,
        title="Environmental Variable Relationships"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Temperature Distribution by Intensity")

    fig = px.violin(
        data, x="fire_intensity", y="temp_max_c",
        color="fire_intensity", box=True,
        points="outliers",
        title="Temperature Spread Across Intensity Classes"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Environmental Conditions Explorer")

    variable = st.selectbox(
        "Select environmental variable",
        environment
    )

    fig = px.box(
        data, x="season", y=variable,
        color="season",
        title=f"{variable} Across Seasons"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Environmental Statistics")

    stats = data.groupby("fire_intensity")[environment].agg(
        ["mean", "median", "std"]
    ).round(2)

    st.dataframe(stats, use_container_width=True)

# TAB 4: DETECTION AND INSIGHTS
with tab4:

    st.subheader("Satellite Detection Comparison")

    satellite = data["satellite"].value_counts().reset_index()
    satellite.columns = ["Satellite", "Events"]

    fig = px.bar(
        satellite, x="Satellite", y="Events",
        color="Events", title="Detection Events by Satellite"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Day and Night Intensity Comparison")

    day_matrix = pd.crosstab(
        data["daynight"], data["fire_intensity"]
    )

    fig = px.bar(
        day_matrix, barmode="group",
        title="Fire Intensity During Day and Night"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Fire Radiative Power Analysis")

    fig = px.histogram(
        data, x="frp_mw",
        color="fire_intensity",
        nbins=40,
        title="Fire Radiative Power Distribution"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "FRP is used only for descriptive analysis. Its ranges closely "
        "align with the intensity labels, so it was excluded from model inputs."
    )

    st.subheader("Detection Confidence")

    fig = px.histogram(
        data, x="confidence",
        color="fire_intensity",
        nbins=30,
        title="Confidence Score Distribution"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Automatic Data Insights")

    insights = [
        ("Most common intensity", data["fire_intensity"].mode().iloc[0]),
        ("Most active country", data["country"].value_counts().idxmax()),
        ("Most active region", data["region"].value_counts().idxmax()),
        ("Most common season", data["season"].value_counts().idxmax())
    ]

    for label, value in insights:
        st.info(f"{label}: {value}")

    st.subheader("Download Filtered Dataset")

    csv = data.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇️ Download CSV",
        csv,
        "filtered_forest_fire_data.csv",
        "text/csv"
    )

# FOOTER
st.divider()
st.caption(
    "Forest Fire Intelligence | Python | Streamlit | Plotly | PySpark"
)
st.caption(
    "Analysis of recorded wildfire events, not prediction of fire occurrence."
)
