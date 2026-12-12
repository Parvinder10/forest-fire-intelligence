# Forest Fire Intelligence — Distributed PySpark ML & Wildfire Analytics

[![CI](https://github.com/Parvinder10/forest-fire-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/Parvinder10/forest-fire-intelligence/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Apache Spark](https://img.shields.io/badge/Apache_Spark-PySpark_MLlib-E25A1C.svg?logo=apachespark&logoColor=white)](https://spark.apache.org/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Plotly](https://img.shields.io/badge/Visuals-Plotly-3F4F75.svg?logo=plotly&logoColor=white)](https://plotly.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Author:** Parvinder Kaur ([`Parvinder10`](https://github.com/Parvinder10)) · **Repository:** [`Parvinder10/forest-fire-intelligence`](https://github.com/Parvinder10/forest-fire-intelligence)  
> **Distributed Wildfire Severity Modeling & Interactive Exploration Platform** built with **Apache Spark (PySpark MLlib)**, **Scikit-learn**, **Plotly**, and **Streamlit** across `15,500` multi-region wildfire telemetry records.

---

## 1. Overview & Leakage-Free Design

Satellite wildfire feeds expose post-ignition radiative measurements (`frp_mw`, `brightness_k`) that directly define intensity labels. Using them as predictors artificially inflates accuracy via **target leakage**.

This platform separates **descriptive telemetry** from **predictive meteorological modeling**:
- **Predictive Modeling Track (`src/models/`):** Trains distributed **PySpark MLlib** pipelines (`StringIndexer` -> `OneHotEncoder` -> `VectorAssembler` -> `RandomForestClassifier` / `DecisionTreeClassifier`) strictly on pre-intensity geospatial, temporal, and weather signals (`latitude`, `longitude`, `year`, `month`, `season`, `daynight`, `region`, `country`, `fire_type`, `satellite`, `instrument`, `temp_max_c`, `wind_max_kmh`, `precip_mm`, `humidity_pct`).
- **Interactive Analytics Track (`dashboard.py` & `src/analytics/`):** Delivers a 4-tab dark-themed **Streamlit + Plotly** command center alongside `14` static exploratory plots and an interactive global hotspot scatter map.

---

## 2. Pipeline Architecture

```mermaid
flowchart LR
    A[data/wildfire_multi_region_dataset.csv<br/>15,500 events · 21 columns] --> B[src/etl/<br/>Quality Audits & Weather Cleaning]
    B --> C[PySpark MLlib Pipeline<br/>StringIndexer + OneHotEncoder + VectorAssembler]
    C --> D[RandomForestClassifier<br/>100 trees, depth 10]
    C --> E[DecisionTreeClassifier<br/>depth 10]
    D --> F[src/models/<br/>Accuracy, Precision, Recall, F1 & Confusion Matrix]
    E --> F
    A --> G[dashboard.py & src/analytics/<br/>Streamlit 4-Tab Explorer + Geo Hotspots]
```

---

## 3. Model Comparison & Visual Insights

| Model (PySpark MLlib) | Accuracy | Weighted Precision | Weighted Recall | F1 Score |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest Classifier** (`numTrees=100, maxDepth=10`) | **0.4421** | **0.4003** | **0.4421** | 0.3397 |
| **Decision Tree Classifier** (`maxDepth=10`) | 0.4063 | 0.3512 | 0.4063 | **0.3634** |

*(Leakage-free benchmark predicting 4 intensity classes — `Low`, `Moderate`, `High`, `Extreme` — from weather, temporal, and regional features only.)*

### Sample Exploratory & Evaluation Charts

| Model Benchmark | Random Forest Feature Importance |
| :---: | :---: |
| ![Model Comparison](visualizations/model_comparison.png) | ![Feature Importance](visualizations/feature_importance.png) |

| Confusion Matrix | Geographic Fire Distribution |
| :---: | :---: |
| ![Confusion Matrix](visualizations/random_forest_confusion_matrix.png) | ![Geographic Distribution](visualizations/geographic_fire_distribution.png) |

---

## 4. Repository Structure

```text
ForestFireProject/
├── .github/workflows/ci.yml      # Compile checks & pytest verification
├── data/
│   ├── wildfire_multi_region_dataset.csv   # 15,500-row multi-region telemetry dataset
│   └── forestfires.csv                     # Reference meteorological burn dataset
├── src/
│   ├── config.py                 # Central path resolution, feature schemas & leakage guards
│   ├── etl/                      # Spark ingestion, data quality, weather cleaning & split scripts
│   ├── models/                   # Shared Spark pipeline builder, RF/DT training & evaluation
│   └── analytics/                # Plotly hotspot map, radar/polar plots & summary charts
├── tests/
│   └── test_pipeline.py          # Dataset schema, coordinate bounds & leakage-guard unit tests
├── visualizations/               # 14 publication-ready PNG figures
├── dashboard.py                  # Interactive 4-tab Streamlit + Plotly application
├── pytest.ini
├── requirements.txt
└── README.md
```

---

## 5. Quick Start

### 1. Clone & Install Dependencies
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Launch the Interactive Dashboard
```bash
streamlit run dashboard.py
```
The dashboard resolves `data/wildfire_multi_region_dataset.csv` automatically (or set `WILDFIRE_DATA_PATH` to override).

### 3. Run Spark ML Training & Evaluation Modules
```bash
python -m src.models.model_comparison
python -m src.models.evaluate_model
python -m src.models.feature_importance
python -m src.analytics.risk_map
```

### 4. Run Automated Tests
```bash
pytest -v
```
