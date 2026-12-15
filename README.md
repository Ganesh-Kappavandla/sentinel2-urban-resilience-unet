# Spatio-Temporal Analysis and Predictive Modelling of Urban Resilience using U-Net on Sentinel-2 Data

A deep learning and interactive Web-GIS pipeline for multi-temporal Sentinel-2 Level-2A analysis, spectral index computation (NDVI, NDBI, NDWI, BSI), and spatio-temporal urban resilience forecasting using a lightweight U-Net architecture (`LightweightUrbanUNet`).

## Repository Contents
* `01_Satellite_Data_Preprocessing.ipynb` — Sentinel-2 Level-2A scene preprocessing, SCL cloud/shadow masking, spectral index computation (NDVI, NDBI, NDWI, BSI), and `256×256` patch extraction.
* `02_UNet_Training_and_2030_Forecasting.ipynb` — Architecture definition and CPU-optimized training pipeline for `LightweightUrbanUNet`, validation, and recursive multi-year forecast generation.
* `03_Dashboard_Launcher.ipynb` — Notebook launcher and environment helper for the interactive Web-GIS dashboard.
* `app.py` — Interactive Streamlit and Plotly Web-GIS application for exploring multi-temporal index trajectories and spatial forecast maps.

## Setup & Usage
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Launch the interactive Web-GIS dashboard:
   ```bash
   streamlit run app.py
   ```

## Data Availability
Raw Sentinel-2 Level-2A imagery is publicly accessible via the Copernicus Data Space Ecosystem. Derived patch tensors, trained model weights, and forecast grids are withheld from this public repository while the accompanying manuscript is under peer review.

## Author & Attribution
* **Developer:** Ganesh Kappavandla
* **Academic Guidance:** Supervised at the Department of Computer Science and Engineering, Anurag University.
* **Associated Manuscript:** Ganesh Kappavandla, G. Sucharitha, K. Shailaja, & G. Vishnu Murthy (2026).