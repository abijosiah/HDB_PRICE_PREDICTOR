# 🇸🇬 HDB Resale Price Predictor 

A production-ready Machine Learning application designed to estimate HDB resale values using 200,000+ historical transactions and live geospatial data via the OneMap API. 

Utilizes tree-based gradient boosting **LightGBM**. Integrated **SHAP waterfall and beeswarm plots** to provide local and macro interpretability, for explainable AI.

### 🔗 [Live Application Link](https://hdbpricepredictor-ym4ttkeyda99p5wbjmgqjw.streamlit.app)

<p align ="center">
  <img src="screenshots/FRONTPAGE.png" width="45%" />
  <img src="screenshots/VISUALISATIONS.png" width="45%" />
</p>

---

## 🚀 App Features

* **Accurate Predictions:** Achieves an **R² of 0.982** using a LightGBM regressor and an **MAE of $17.7k**.
* **Geospatial Awareness:** Real-time distance calculations to nearby amenities using coordinates from OneMap API and KD-Trees 
* **Dynamic Tableau Visualisations:** Users can select from: Price Per Sqm Heat Map, Average Resale Price by Town, Floor Area vs Resale Price and Historical Price Trajectory.

## 🛠️ Feature Engineering & Geospatial Pipeline

The raw HDB resale dataset provides only 6 fundamental attributes (Town, Flat Type, Flat Model, Storey Range, Floor Area, and Remaining Lease). While essential, these variables alone may fail to capture and explain the complex geospatial premiums that actually drive Singaporean property values.

To bridge this gap, I developed a custom pipeline that enriched the baseline data with 9 additional high-impact predictors:

1. **Geospatial Intelligence**

By geocoding every transaction through the OneMap API, I obtained precise SVY21 coordinates for every block in the dataset. Using the scipy.spatial.cKDTree algorithm for high-speed spatial lookups, I engineered 8 custom geospatial features:

* dist_to_dhoby: Distance to the CBD, acting as the primary location anchor.
* dist_nearest_station: Distance to the closest MRT.
* total_lines_500m: Connectivity density (number of MRT lines within a 500m radius).
* bus_count_400m: Bus stop density (within 400m).
* dist_nearest_elite_school: Proximity to top-tier primary schools (capturing the "Education Premium").
* dist_nearest_mall, dist_nearest_hawker_centre, & dist_nearest_supermarket: Quantitative measures of proximity to essential retail and lifestyle amenities.

2. **Temporal Normalization**

To account for market inflation and non-stationary price trends over the 2017–2026 period, I integrated the index (Resale Price Index). This allows the model to "de-trend" historical data and provide valuations grounded in the current market climate.

Result: This transition from a 6-feature baseline to a 15-feature enriched model is the primary reason the LightGBM regressor achieves its 98% accuracy, significantly outperforming standard regression benchmarks.

## 📈 Statistical Rigor
* **Log Transformation:** Applied to the target variable (`resale_price`) and skewed features to linearize relationships and stabilize variance.
* **Multicollinearity Control:** Validated feature independence using **Centered Variance Inflation Factor**, ensuring all final predictors maintain a VIF < 2.0.
* **Correlation Check:** Identify strong positive or negative relationships, patterns and detect multicollinearity. 

## ⚙️ Installation & Usage
1. Clone the repo: `git clone https://github.com/abijosiah/HDB_PRICE_PREDICTOR.git`
2. Install dependencies: `pip install -r requirements.txt`
3. Run locally: `streamlit run app.py`

## 📊 Data Sources
1. [RESALE PRICES DATASET](https://data.gov.sg/datasets/d_8b84c4ee58e3cfc0ece0d773c8ca6abc/view)
2. [Bus Stop Dataset](https://datamall.lta.gov.sg/content/datamall/en/static-data.html)(Bus Stop Location)
3. [Primary Schools](https://data.gov.sg/datasets/d_688b934f82c1059ed0a6993d2a829089/view) (Filtered top 15)
4. [Mall Dataset](https://github.com/BlueSkyLT/siteselect_sg)(Filtered corrupt data and refined myself)
6. [Supermarket](https://observablehq.com/@cheeaun/sg60-cdc-vouchers)
7. [MRT](https://www.kaggle.com/datasets/lzytim/full-list-of-mrt-and-lrt-stations-in-singapore)
8. [RPI](https://data.gov.sg/datasets?query=resale+price+index&resultId=d_f0c768860912d66940efdac9435dc046)
9. [Hawker](https://www.nea.gov.sg/docs/default-source/hawker-centres-documents/list-of-hcs_-25-july-2025.pdf)

## 📂 Project Structure
```bash
📦 HDB_PRICE_PREDICTOR
├── 🚀 app.py                           # Main Streamlit application
├── 📋 requirements.txt                 # Python dependencies
├── 🤖 HDB_PRICE_PREDICTOR_MODEL.joblib # Trained LightGBM model
├── 📂 DATASETS/                        # Raw & processed data 
├── 📓 DATA_PREPROCESSING.ipynb         # Data cleaning & transformation
├── 📊 EXPLORATORY_DATA_ANALYSIS.ipynb  # EDA & visualizations
├── 🔧 FEATURE_ENGINEERING.ipynb        # Features creation 
└── 🧠 MODEL_TRAINING.ipynb             # Model training & evaluation