# MSC ELSA 3 — AI/ML-Based Detection, Drift Prediction & Priority Mapping of Floating Marine Plastic Debris

An end-to-end remote sensing, AI/ML classification, Lagrangian particle-drift, and coastal cleanup prioritization pipeline developed for the **May 2025 *MSC ELSA 3* shipwreck and plastic resin pellet (nurdle) spill** off the coast of Kerala, India, and designed as a reusable framework for future marine debris incidents.

---

## How the Project Works (Step-by-Step)

1. **Multi-Sensor Data & Spectral/SAR Feature Extraction (`msc-elsa/spectral_indices.py`)**
   - Combines **Sentinel-2 optical** imagery with **Sentinel-1 SAR** radar features.
   - Computes spectral indices — **FDI** (Floating Debris Index), **NDVI** (Normalized Difference Vegetation Index), **NDWI** (Normalized Difference Water Index), and **PI** (Plastic Index) — alongside Sentinel-1 **VV/VH ratio** and **VV damping ratio** (`compute_s1_damping_ratio`).
   - Fuses optical and SAR features (`classify_aggregation_vs_lookalike`) to separate floating debris aggregations and slicks from look-alikes such as **Sargassum**, **sea foam**, **ships**, and **clean marine water**.

2. **AI/ML Classification & Geo-Referenced Patch Extraction (`msc-elsa/model_benchmark.py`)**
   - Benchmarks a **U-Net (Spatial-Spectral)** classifier against **XGBoost (Pixel-Spectral)** and **Random Forest (Baseline)** trained on the **MARIDA** dataset.
   - Because nurdles are millimetre-sized, detection targets **aggregations and slicks** rather than individual pellets.
   - Applies temperature-scaled probability calibration (`calibrate_confidence`) and geo-references detected aggregations (`georeference_debris_patches`) into GeoJSON polygons (`patches_to_geojson`) with **location (`lat`, `lon`)**, **extent (`extent_m2`)**, **concentration (`LOW` / `MEDIUM` / `HIGH`)**, and **calibrated confidence**.

3. **OpenDrift Particle Simulation & Metocean Forcing (`msc-elsa/drift_priority.py`)**
   - Forecasts 2D Lagrangian particle trajectories (`simulate_opendrift_particles`) driven by **ocean currents**, **windage**, and **wave Stokes drift** using metocean presets from **INCOIS**, **CMEMS**, and **ERA5** (`METOCEAN_PRESETS`).
   - Clusters simulated particle endpoints into **forecasted accumulation zones** (`compute_accumulation_zones`).

4. **Weighted Priority Mapping & Actionable Triage (`msc-elsa/drift_priority.py`)**
   - Computes a configurable **weighted priority score** (`compute_weighted_priority_table`) combining:
     - **Calibrated Confidence**
     - **Concentration**
     - **Predicted Accumulation**
     - **Coastal Accessibility**
   - Assigns priority tiers (`HIGH`, `MEDIUM`, `LOW`) and recommends operational actions (**Targeted Clean-up**, **Field Verification**, or **Routine Monitoring**).

5. **Validation & Reusable Incident Dashboard (`msc-elsa/msc_elsa3_dashboard.py`)**
   - Validates simulated arrival dates and hotspots against reported *MSC ELSA 3* beaching events along the Kerala and Kanyakumari coasts (`get_validation_dataframe`, `get_validation_summary`).
   - Provides an interactive **Streamlit + Folium GIS dashboard** with four tabs:
     - **GIS & Weighted Priority Map**: Interactive corridor map with S2 hotspots, coastal priority checkpoints, weighted priority coloring, and geo-referenced aggregation patch overlays.
     - **AI/ML Benchmark (MARIDA)**: Model comparison table, interactive S2 Optical + S1 SAR look-alike explorer, and GeoJSON patch extraction/download.
     - **OpenDrift & Beaching Validation**: Arrival-date error metrics and reported vs. predicted beaching comparison.
     - **Reusable Incident Framework**: Custom spill/wreck coordinates, INCOIS/CMEMS/ERA5 forcing presets, wave Stokes drift sliders, and predicted accumulation zones.

---

## Repository Structure

```text
msc-elsa3-debris-pipeline/
├── README.md
├── requirements.txt
├── .gitignore
├── marida/
│   ├── labels_mapping.txt            # 15-class MARIDA label definitions
│   ├── splits/                       # Train/val/test split definitions
│   └── shapefiles/                   # Reference vector geometries
├── msc-elsa/
│   ├── spectral_indices.py           # S2 optical indices (FDI, NDVI, NDWI, PI) & S1 SAR fusion
│   ├── model_benchmark.py            # MARIDA U-Net/XGBoost/RF benchmark & patch geo-referencing
│   ├── drift_priority.py             # OpenDrift particle sim, wave Stokes drift, accumulation & priority
│   ├── msc_elsa3_dashboard.py        # Interactive Streamlit + Folium GIS dashboard
│   └── outputs/
│       ├── T43PFK_20250611_debris_hotspots.geojson
│       └── msc_elsa3_drift_priority.geojson
└── tests/
    └── test_pipeline.py              # Unit tests for indices, patching, drift, priority & validation
```

---

## How to Run (Terminal Commands)

Run all commands from the repository root (`msc-elsa3-debris-pipeline`):

### 1. Start the Interactive GIS Dashboard
```powershell
.\.venv\Scripts\streamlit.exe run msc-elsa\msc_elsa3_dashboard.py
```

### 2. Run the Unit Tests
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
