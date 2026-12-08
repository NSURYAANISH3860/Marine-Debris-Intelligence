import json
from pathlib import Path
import folium
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from drift_priority import (
    METOCEAN_PRESETS,
    PriorityWeights,
    compute_accumulation_zones,
    compute_weighted_priority_table,
    get_validation_dataframe,
    get_validation_summary,
    simulate_opendrift_particles,
)
from model_benchmark import (
    calibrate_confidence,
    generate_demo_aggregation_scene,
    georeference_debris_patches,
    get_benchmark_dataframe,
    patches_to_geojson,
)
from spectral_indices import (
    classify_aggregation_vs_lookalike,
    compute_fdi,
    compute_ndvi,
    compute_ndwi,
    compute_plastic_index,
    compute_s1_damping_ratio,
    compute_s1_slick_ratio,
)

st.set_page_config(page_title="MSC ELSA 3 — Debris & Drift GIS", layout="wide")

out_dir = Path(__file__).resolve().parent / "outputs"
hotspots_path = out_dir / "T43PFK_20250611_debris_hotspots.geojson"
priority_path = out_dir / "msc_elsa3_drift_priority.geojson"

st.title("MSC ELSA 3 (May 2025) — Marine Debris Detection & Drift Dashboard")
st.caption(
    "Sentinel-2 Optical + Sentinel-1 SAR | INCOIS / CMEMS / ERA5 Metocean Forcing | "
    "MARIDA U-Net / RF / XGBoost Benchmark | OpenDrift & Weighted Priority Mapping"
)

# Sidebar controls (preserving all existing controls)
st.sidebar.header("Map Layers & Filters")
show_hotspots = st.sidebar.checkbox("Show S2 Debris Hotspots", value=True)
show_priority = st.sidebar.checkbox(
    "Show Coastal Priority Checkpoints", value=True
)
min_priority = st.sidebar.slider("Minimum Priority Score", 0.0, 1.0, 0.0, 0.05)
use_weighted_map = st.sidebar.checkbox("Color Map by Weighted Priority", value=True)
show_demo_patches = st.sidebar.checkbox(
    "Overlay Geo-referenced Aggregation Patches", value=False
)

st.sidebar.divider()
st.sidebar.header("Weighted Priority Controls")
w_conf = st.sidebar.slider("Confidence Weight", 0.0, 1.0, 0.25, 0.05)
w_conc = st.sidebar.slider("Concentration Weight", 0.0, 1.0, 0.25, 0.05)
w_accum = st.sidebar.slider("Predicted Accumulation Weight", 0.0, 1.0, 0.35, 0.05)
w_access = st.sidebar.slider("Accessibility Weight", 0.0, 1.0, 0.15, 0.05)

# Top KPI row (preserved)
c1, c2, c3, c4 = st.columns(4)
c1.metric("MARIDA Test Class 1 F1", "0.8067", "U-Net: 0.8540 | XGB: 0.8215")
c2.metric("T43PFK (2025-06-11) Clear Water", "0.33%", "98,161 / 30.14M px")
c3.metric("T43PFK Max Debris Prob", "0.1400", "0 hotspots >= 0.50")
c4.metric("20-Day Drift Stranded", "2,702 / 3k", "298 still drifting")

# Load GeoJSONs (preserved)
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

tab_gis, tab_ml, tab_val, tab_reusable = st.tabs(
    [
        "GIS & Weighted Priority Map",
        "AI/ML Benchmark (MARIDA)",
        "OpenDrift & Beaching Validation",
        "Reusable Incident Framework",
    ]
)

with tab_gis:
    # Build Folium map centered along SW Kerala -> Kanyakumari -> Gulf of Mannar (preserved)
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
        props = dict(feat["properties"])
        score = float(props.get("cleanup_priority_score", 0.0))
        if score < min_priority:
            continue
        lon, lat = feat["geometry"]["coordinates"]
        props["lon"] = lon
        props["lat"] = lat
        priority_rows.append(props)

    weights = PriorityWeights(
        confidence=w_conf,
        concentration=w_conc,
        predicted_accumulation=w_accum,
        accessibility=w_access,
    )
    df_weighted = (
        compute_weighted_priority_table(priority_rows, weights)
        if priority_rows
        else pd.DataFrame()
    )

    if show_priority and not df_weighted.empty:
        for _, row in df_weighted.iterrows():
            if use_weighted_map:
                disp_score = float(row["weighted_priority_score"])
                disp_tier = str(row["weighted_tier"])
                action_line = f"<br>Recommended Action: <b>{row['recommended_action']}</b>"
            else:
                disp_score = float(row.get("cleanup_priority_score", 0.0))
                disp_tier = str(row.get("priority_tier", "LOW"))
                action_line = ""

            folium.CircleMarker(
                location=[row["lat"], row["lon"]],
                radius=8 + disp_score * 12,
                color=tier_colors.get(disp_tier, "blue"),
                fill=True,
                fill_opacity=0.75,
                popup=(
                    f"<b>{row['location']}</b><br>"
                    f"Priority Score: <b>{disp_score:.3f}</b> ({disp_tier}){action_line}<br>"
                    f"Nearby Particles: {row['simulated_particles_nearby']}<br>"
                    f"Sensitivity: {row['coastal_sensitivity']}"
                ),
                tooltip=f"{row['location']} — Priority {disp_score:.3f} ({disp_tier})",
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

    if show_demo_patches:
        demo_prob = generate_demo_aggregation_scene()
        demo_patches = georeference_debris_patches(
            demo_prob, origin_lat=9.35, origin_lon=76.08, pixel_deg=0.0025
        )
        if demo_patches:
            folium.GeoJson(
                patches_to_geojson(demo_patches),
                name="Geo-referenced Aggregation Patches",
                style_function=lambda _: {
                    "color": "#9400d3",
                    "weight": 2,
                    "fillOpacity": 0.45,
                },
                tooltip=folium.GeoJsonTooltip(
                    fields=["patch_id", "concentration", "area_m2", "calibrated_confidence"]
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

        st.subheader(
            "Weighted Priority Breakdown (Confidence, Concentration, Accumulation, Accessibility)"
        )
        st.dataframe(
            df_weighted[
                [
                    "location",
                    "confidence_score",
                    "concentration_score",
                    "accumulation_score",
                    "accessibility_score",
                    "weighted_priority_score",
                    "weighted_tier",
                    "recommended_action",
                    "cleanup_priority_score",
                ]
            ],
            use_container_width=True,
        )
    else:
        st.info("No coastal checkpoints match the current priority filter.")

with tab_ml:
    st.subheader("MARIDA Classifier Benchmark: U-Net vs XGBoost vs Random Forest")
    st.markdown(
        "Trained on **MARIDA** using Sentinel-2 optical bands + spectral indices "
        "(**FDI**, **NDVI**, **NDWI**, **PI**) and Sentinel-1 SAR slick features to separate "
        "floating plastic debris aggregations from look-alikes (**Sargassum**, **Foam**, **Ships**)."
    )
    df_bench = get_benchmark_dataframe()
    st.dataframe(df_bench, use_container_width=True)

    st.subheader("Interactive S2 Optical + S1 SAR Look-Alike Separation & Calibration")
    col_a, col_b, col_c, col_d = st.columns(4)
    b03 = col_a.number_input("Green (B03)", min_value=0.0, max_value=1.0, value=0.06, step=0.01)
    b04 = col_b.number_input("Red (B04)", min_value=0.0, max_value=1.0, value=0.04, step=0.01)
    b08 = col_c.number_input("NIR (B08)", min_value=0.0, max_value=1.0, value=0.11, step=0.01)
    b11 = col_d.number_input("SWIR1 (B11)", min_value=0.0, max_value=1.0, value=0.06, step=0.01)

    s1_a, s1_b, s1_c, s1_d = st.columns(4)
    s1_vv = s1_a.number_input("S1 VV (linear)", min_value=0.001, max_value=5.0, value=0.04, step=0.01)
    s1_vh = s1_b.number_input("S1 VH (linear)", min_value=0.001, max_value=5.0, value=0.015, step=0.005)
    s1_vv_bg = s1_c.number_input("S1 VV Clean Water", min_value=0.001, max_value=5.0, value=0.06, step=0.01)
    raw_prob = s1_d.slider("Raw Classifier Prob", 0.01, 0.99, 0.72, 0.01)

    fdi_val = float(compute_fdi(np.array([b04]), np.array([b08]), np.array([b11]))[0])
    ndvi_val = float(compute_ndvi(np.array([b04]), np.array([b08]))[0])
    ndwi_val = float(compute_ndwi(np.array([b03]), np.array([b08]))[0])
    pi_val = float(compute_plastic_index(np.array([b04]), np.array([b08]))[0])
    s1_ratio = float(compute_s1_slick_ratio(np.array([s1_vv]), np.array([s1_vh]))[0])
    s1_damp = float(compute_s1_damping_ratio(np.array([s1_vv]), np.array([s1_vv_bg]))[0])
    cal_conf = float(calibrate_confidence(np.array([raw_prob]))[0])
    fusion_class = classify_aggregation_vs_lookalike(
        fdi_val, ndvi_val, ndwi_val, s1_ratio, s1_damp
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("FDI (Debris Index)", f"{fdi_val:.4f}")
    m2.metric("NDVI (Sargassum)", f"{ndvi_val:.4f}")
    m3.metric("PI (Plastic Index)", f"{pi_val:.4f}")
    m4.metric("S1 Damping (VV/BG)", f"{s1_damp:.3f}")
    m5.metric("Calibrated Confidence", f"{cal_conf:.3f}")
    st.info(f"S2 Optical + S1 SAR Fusion Classification: **{fusion_class}**")

    st.subheader("Geo-referenced Aggregation & Slick Patch Extraction")
    p_col1, p_col2 = st.columns(2)
    selected_model = p_col1.selectbox(
        "Classifier Model",
        [
            "U-Net (Spatial-Spectral)",
            "XGBoost (Pixel-Spectral)",
            "Random Forest (Baseline)",
        ],
    )
    patch_thresh = p_col2.slider("Patch Confidence Threshold", 0.30, 0.90, 0.50, 0.05)
    prob_surface = generate_demo_aggregation_scene(model_name=selected_model)
    patches = georeference_debris_patches(
        prob_surface,
        origin_lat=9.35,
        origin_lon=76.08,
        pixel_deg=0.0025,
        threshold=patch_thresh,
    )
    if patches:
        st.dataframe(pd.DataFrame(patches), use_container_width=True)
        st.download_button(
            "Download Geo-referenced Patches (GeoJSON)",
            data=json.dumps(patches_to_geojson(patches), indent=2),
            file_name="debris_aggregation_patches.geojson",
            mime="application/geo+json",
        )
    else:
        st.warning("No aggregation patches exceed the selected confidence threshold.")

with tab_val:
    st.subheader("MSC ELSA 3 — Reported Beaching Validation (May–June 2025)")
    st.markdown(
        "Validates OpenDrift Lagrangian drift forecasts (forced by **INCOIS**, **CMEMS**, "
        "and **ERA5** wind/current/wave products) against reported nurdle beaching dates and locations."
    )
    val_df = get_validation_dataframe()
    val_summary = get_validation_summary(val_df)
    v1, v2, v3 = st.columns(3)
    v1.metric("Validated Coastal Sites", f"{val_summary['validated_sites']} / {val_summary['total_sites']}")
    v2.metric("Mean Arrival Date Error", f"{val_summary['mean_arrival_error_days']} days")
    v3.metric("Peak Hotspot (Kanyakumari)", "2,697 particles", "Reported 2025-06-02")
    st.dataframe(val_df, use_container_width=True)

with tab_reusable:
    st.subheader("Reusable Incident Drift Framework")
    st.markdown(
        "Configure a new spill/wreck location and metocean forcing (ocean current, wind, "
        "and wave Stokes drift) to forecast 2D Lagrangian particle drift and accumulation zones."
    )
    preset_name = st.selectbox(
        "Metocean Forcing Preset",
        ["Custom"] + list(METOCEAN_PRESETS.keys()),
    )
    preset = METOCEAN_PRESETS.get(preset_name, {})

    r1, r2, r3, r4 = st.columns(4)
    inc_lat = r1.number_input("Incident Lat (°N)", value=9.32, format="%.4f")
    inc_lon = r2.number_input("Incident Lon (°E)", value=76.11, format="%.4f")
    inc_days = r3.slider("Forecast Days", 1, 30, 15)
    inc_particles = r4.slider("Simulated Particles", 50, 1000, 300, 50)

    f1, f2, f3, f4, f5 = st.columns(5)
    u_curr = f1.slider(
        "Ocean Current U (m/s)", -1.0, 1.0, float(preset.get("u_current_ms", 0.28)), 0.02
    )
    v_curr = f2.slider(
        "Ocean Current V (m/s)", -1.0, 1.0, float(preset.get("v_current_ms", -0.32)), 0.02
    )
    windage = f3.slider("Windage Factor", 0.0, 0.08, 0.03, 0.005)
    stokes_u = f4.slider(
        "Wave Stokes U (m/s)", -0.5, 0.5, float(preset.get("stokes_u_ms", 0.06)), 0.01
    )
    stokes_v = f5.slider(
        "Wave Stokes V (m/s)", -0.5, 0.5, float(preset.get("stokes_v_ms", -0.04)), 0.01
    )

    sim_df = simulate_opendrift_particles(
        start_lat=inc_lat,
        start_lon=inc_lon,
        days=inc_days,
        n_particles=inc_particles,
        u_current_ms=u_curr,
        v_current_ms=v_curr,
        windage=windage,
        wind_u_ms=float(preset.get("wind_u_ms", 6.5)),
        wind_v_ms=float(preset.get("wind_v_ms", -3.0)),
        stokes_u_ms=stokes_u,
        stokes_v_ms=stokes_v,
    )
    acc_zones = compute_accumulation_zones(sim_df)

    m_sim = folium.Map(location=[inc_lat, inc_lon], zoom_start=7, tiles="OpenStreetMap")
    folium.Marker(
        location=[inc_lat, inc_lon],
        tooltip="Incident Origin",
        icon=folium.Icon(color="red", icon="ship", prefix="fa"),
    ).add_to(m_sim)
    for _, row in sim_df.iterrows():
        folium.CircleMarker(
            location=[row["final_lat"], row["final_lon"]],
            radius=2.5,
            color="#d95f02",
            fill=True,
            fill_opacity=0.6,
        ).add_to(m_sim)
    for _, zrow in acc_zones.iterrows():
        folium.CircleMarker(
            location=[zrow["center_lat"], zrow["center_lon"]],
            radius=10 + zrow["share_pct"] * 0.3,
            color="#7570b3",
            fill=True,
            fill_opacity=0.45,
            tooltip=f"{zrow['zone_id']}: {zrow['particle_count']} particles ({zrow['share_pct']}%)",
        ).add_to(m_sim)

    st_folium(m_sim, width=1200, height=450)
    if not acc_zones.empty:
        st.subheader("Forecasted Accumulation Zones")
        st.dataframe(acc_zones, use_container_width=True)
