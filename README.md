# MSC ELSA 3 — Marine Debris Detection & Coastal Drift Pipeline

An end-to-end remote sensing and geospatial modeling pipeline developed to analyze the **May 25, 2025 *MSC ELSA 3* shipwreck and plastic nurdle spill** off the southwest coast of Kerala, India.

The system pairs a **MARIDA-trained Random Forest classifier** on Sentinel-2 L2A imagery with a **2D Lagrangian particle-drift and coastal cleanup prioritization model**, served through an interactive **Streamlit + Folium GIS dashboard**.

---

## Repository Structure

```text
msc-elsa3-debris-pipeline/
├── README.md
├── requirements.txt
├── .gitignore
├── marida/
│   ├── marida_rf_training.ipynb      # Random Forest baseline training & evaluation on MARIDA
│   ├── labels_mapping.txt            # 15-class MARIDA label definitions
│   ├── splits/                       # Train/val/test split definitions
│   └── shapefiles/                   # Reference vector geometries
└── msc-elsa/
    ├── msc_elsa3_dashboard.py        # Interactive Streamlit + Folium GIS dashboard
    └── outputs/
        ├── T43PFK_20250611_debris_hotspots.geojson
        └── msc_elsa3_drift_priority.geojson
