import json
from pathlib import Path
import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

st.set_page_config(page_title="MSC ELSA 3 — Debris & Drift GIS", layout="wide")

out_dir = Path(r"C:\Users\Rusheeshwar k\msc-elsa\outputs")
hotspots_path = out_dir / "T43PFK_20250611_debris_hotspots.geojson"
priority_path = out_dir / "msc_elsa3_drift_priority.geojson"

st.title("MSC ELSA 3 (May 2025) — Marine Debris Detection & Drift Dashboard")
st.caption(
    "MARIDA Random Forest baseline + Sentinel-2 L2A (T43PFK) cloud/inference"
    " diagnostics + Lagrangian coastal drift & priority scoring"
)

# Sidebar controls
st.sidebar.header("Map Layers & Filters")
show_hotspots = st.sidebar.checkbox("Show S2 Debris Hotspots", value=True)
show_priority = st.sidebar.checkbox(
    "Show Coastal Priority Checkpoints", value=True
)
min_priority = st.sidebar.slider("Minimum Priority Score", 0.0, 1.0, 0.0, 0.05)

# Top KPI row
c1, c2, c3, c4 = st.columns(4)
c1.metric("MARIDA Test Class 1 F1", "0.8067", "Prec 0.74 / Rec 0.89")
c2.metric("T43PFK (2025-06-11) Clear Water", "0.33%", "98,161 / 30.14M px")
c3.metric("T43PFK Max Debris Prob", "0.1400", "0 hotspots >= 0.50")
c4.metric("20-Day Drift Stranded", "2,702 / 3k", "298 still drifting")

# Load GeoJSONs
hotspots_data = (
    json.loads(hotspots_path.read_text())
    if hotspots_path.exists()
    else {"type": "FeatureCollection", "features": []}
)
priority_data = (
    json.loads(priority_path.read_text())
    if priority_path.exists()
    else {"type": "FeatureCollection", "features": []}
)

# Build Folium map centered along SW Kerala -> Kanyakumari -> Gulf of Mannar
m = folium.Map(location=[8.85, 77.25], zoom_start=7, tiles="OpenStreetMap")
corridor_coords = [
    [9.32, 76.11],  # MSC ELSA 3 wreck site
    [9.49, 76.32],  # Alappuzha
    [8.93, 76.54],  # Kollam
    [8.73, 76.70],  # Varkala
    [8.40, 76.97],  # Thiruvananthapuram
    [8.08, 77.55],  # Kanyakumari
    [9.15, 79.44],  # Dhanushkodi
]
folium.PolyLine(
    corridor_coords,
    color="#1f77b4",
    weight=2.5,
    opacity=0.8,
    dash_array="6",
    tooltip="MSC ELSA 3 Coastal Drift Corridor",
).add_to(m)
# Wreck site marker (May 25, 2025)
folium.Marker(
    location=[9.32, 76.11],
    popup=(
        "<b>MSC ELSA 3 Wreck Site</b><br>Sank: May 25, 2025 (~9.32°N,"
        " 76.11°E)"
    ),
    tooltip="MSC ELSA 3 Wreck Site (May 25, 2025)",
    icon=folium.Icon(color="red", icon="ship", prefix="fa"),
).add_to(m)

# Coastal priority checkpoints
tier_colors = {"HIGH": "red", "MEDIUM": "orange", "LOW": "blue"}
priority_rows = []

for feat in priority_data.get("features", []):
  props = feat["properties"]
  score = float(props.get("cleanup_priority_score", 0.0))
  if score < min_priority:
    continue
  lon, lat = feat["geometry"]["coordinates"]
  tier = props.get("priority_tier", "LOW")
  priority_rows.append(props)

  if show_priority:
    folium.CircleMarker(
        location=[lat, lon],
        radius=8 + score * 12,
        color=tier_colors.get(tier, "blue"),
        fill=True,
        fill_opacity=0.75,
        popup=(
            f"<b>{props.get('location')}</b><br>"
            f"Priority Score: <b>{score:.3f}</b> ({tier})<br>"
            f"Nearby Particles: {props.get('simulated_particles_nearby')}<br>"
            f"Sensitivity: {props.get('coastal_sensitivity')}"
        ),
        tooltip=f"{props.get('location')} — Priority {score:.3f}",
    ).add_to(m)

# Sentinel-2 detected debris polygons (if any)
if show_hotspots and hotspots_data.get("features"):
  folium.GeoJson(
      hotspots_data,
      name="Sentinel-2 Debris Hotspots",
      tooltip=folium.GeoJsonTooltip(
          fields=["hotspot_id", "area_m2", "mean_confidence"]
      ),
  ).add_to(m)

st.subheader("Interactive Corridor Map")
st_folium(m, width=1200, height=520)

st.subheader("Coastal Priority Summary")
if priority_rows:
  df_p = pd.DataFrame(priority_rows).sort_values(
      "cleanup_priority_score", ascending=False
  )
  st.dataframe(df_p, use_container_width=True)
else:
  st.info("No coastal checkpoints match the current priority filter.")
