import os
import json
import numpy as np
import pandas as pd
import streamlit as st
import folium
from folium.plugins import HeatMap
from streamlit_folium import st_folium
import plotly.express as px
import plotly.graph_objects as go
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(
    page_title="Kolkata Urban Traffic Intelligence & Hotspot Dashboard (v3)",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------
# CLEAN VISUAL STYLING (LIGHT & DARK FRIENDLY)
# ---------------------------------------------------------------------
st.markdown(
    """
    <style>
    .hero-banner {
        padding: 1.05rem 1.35rem;
        border-radius: 12px;
        background: linear-gradient(135deg, rgba(37, 99, 235, 0.13), rgba(220, 38, 38, 0.08));
        border-left: 5px solid #2563eb;
        margin-bottom: 1rem;
    }
    .hero-title {
        font-size: 1.7rem;
        font-weight: 700;
        margin: 0 0 0.2rem 0;
        line-height: 1.25;
    }
    .hero-sub {
        font-size: 0.91rem;
        opacity: 0.85;
        margin: 0;
    }
    div[data-testid="stMetric"] {
        background: rgba(148, 163, 184, 0.10);
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-top: 3px solid #2563eb;
        padding: 0.72rem 0.9rem;
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------
# CACHED DATA LOADERS
# ---------------------------------------------------------------------
@st.cache_data
def load_main_data():
    df = pd.read_csv("kolkata_clustered.csv")
    if "festival_name" not in df.columns:
        df["festival_name"] = "Regular Day"
    if "is_festival" not in df.columns:
        df["is_festival"] = 0
    if "dist_to_arterial_m" not in df.columns:
        df["dist_to_arterial_m"] = 500.0
    if "arterials_within_400m" not in df.columns:
        df["arterials_within_400m"] = 1
    if "hour_sin" not in df.columns:
        df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
        df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)
    return df

@st.cache_data
def load_optional_csv(path):
    return pd.read_csv(path) if os.path.exists(path) else None

@st.cache_data
def load_optional_geojson(path):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

df = load_main_data()
snapped_df = load_optional_csv("kolkata_osm_snapped_hotspots.csv")
stressed_geojson = load_optional_geojson("kolkata_stressed_arterials.geojson")
arterials_geojson = load_optional_geojson("kolkata_osm_arterials.geojson")
road_stress_df = load_optional_csv("kolkata_road_stress_ranking.csv")
bench3_df = load_optional_csv("clustering_3way_benchmark.csv")
st_hotspots_df = load_optional_csv("spatiotemporal_hotspots.csv")
kdist_df = load_optional_csv("dbscan_kdist_curve.csv")
eps_sweep_df = load_optional_csv("dbscan_eps_sensitivity.csv")
scorecard_df = load_optional_csv("kolkata_corridor_scorecard.csv")
ml_bench_df = load_optional_csv("ml_benchmark_results.csv")
ml_fi_df = load_optional_csv("ml_feature_importance.csv")
sig_df = load_optional_csv("webel_signal_cycles.csv")
sig_opt_df = load_optional_csv("webel_signal_optimization.csv")
gps_runs_df = load_optional_csv("webel_gps_summary.csv")
gps_pairs_df = load_optional_csv("webel_gps_pairs_summary.csv")
gps_tracks_df = load_optional_csv("webel_gps_tracks_sampled.csv")

if scorecard_df is not None:
    scorecard_df = scorecard_df.copy()
    scorecard_df["corridor_label"] = scorecard_df.apply(
        lambda r: f"{r['snapped_road']} ({r['areas']})"
        if str(r["snapped_road"]).startswith("Unnamed")
        else str(r["snapped_road"]),
        axis=1,
    )

snapped_lookup = snapped_df.set_index("cluster_id").to_dict(orient="index") if snapped_df is not None else {}

# ---------------------------------------------------------------------
# CACHED ML PREDICTOR (PRE-INCIDENT CONTEXT ONLY — ZERO DATA LEAKAGE)
# ---------------------------------------------------------------------
@st.cache_resource
def train_traffic_predictors(data_df):
    work = data_df.copy()
    work["visibility_str"] = work["visibility"].astype(str).str.strip().str.lower()
    num_cols = [
        "hour", "hour_sin", "hour_cos", "is_peak_hour", "is_weekend", "is_festival",
        "x_m", "y_m", "dist_to_arterial_m", "arterials_within_400m",
    ]
    cat_cols = ["day_of_week", "weather", "road_type", "visibility_str"]
    X_train = work[num_cols + cat_cols]

    def build_pipe():
        prep = ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
        ])
        return Pipeline([
            ("prep", prep),
            ("clf", RandomForestClassifier(n_estimators=140, max_depth=10, class_weight="balanced", random_state=42, n_jobs=-1)),
        ])

    cong_pipe = build_pipe()
    cong_pipe.fit(X_train, (work["congestion_tier"] == "Red").astype(int).values)

    risk_pipe = build_pipe()
    risk_pipe.fit(X_train, (work["risk_tier"] == "Red").astype(int).values)

    return cong_pipe, risk_pipe, num_cols + cat_cols

# ---------------------------------------------------------------------
# SIDEBAR CONTROLS
# ---------------------------------------------------------------------
st.sidebar.title("Dashboard Controls")

view_mode = st.sidebar.radio(
    "Analytical View (Kept Distinct)",
    ["Traffic Congestion (Density Tier)", "Accident Risk (Risk Score Tier)"],
    index=0,
)
is_congestion_view = view_mode.startswith("Traffic Congestion")
tier_col = "congestion_tier" if is_congestion_view else "risk_tier"
cluster_col = "dbscan_congestion_red" if is_congestion_view else "dbscan_risk_red"

basemap_choice = st.sidebar.selectbox(
    "Map Basemap Style (Zero API Key)",
    [
        "OpenStreetMap (Street Detail)",
        "Esri Clean Light Gray (GIS)",
        "Esri High-Contrast Dark Gray",
        "Esri Satellite Imagery",
    ],
    index=1,
)

def make_basemap(location, zoom_start):
    if basemap_choice == "OpenStreetMap (Street Detail)":
        return folium.Map(location=location, zoom_start=zoom_start, tiles="OpenStreetMap")
    if basemap_choice == "Esri Clean Light Gray (GIS)":
        fmap = folium.Map(
            location=location,
            zoom_start=zoom_start,
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
            attr="Tiles &copy; Esri — Esri, HERE, Garmin",
        )
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}",
            attr="Tiles &copy; Esri",
            overlay=True,
            control=False,
        ).add_to(fmap)
        return fmap
    if basemap_choice == "Esri High-Contrast Dark Gray":
        fmap = folium.Map(
            location=location,
            zoom_start=zoom_start,
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
            attr="Tiles &copy; Esri — Esri, HERE, Garmin",
        )
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}",
            attr="Tiles &copy; Esri",
            overlay=True,
            control=False,
        ).add_to(fmap)
        return fmap
    fmap = folium.Map(
        location=location,
        zoom_start=zoom_start,
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri — Maxar, Earthstar Geographics",
    )
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri",
        overlay=True,
        control=False,
    ).add_to(fmap)
    return fmap

named_areas = df.loc[df["area"] != "Kolkata (General)", "area"].value_counts().index.tolist()
locality_options = ["All Kolkata (City-Wide)", "All Named Localities Only"] + named_areas
selected_locality = st.sidebar.selectbox(
    "Locality / Area Search",
    locality_options,
    index=0,
    help="Type any Kolkata locality (e.g., Baghajatin, Behala, Ballygunge, Santoshpur) to zoom in.",
)

time_window = st.sidebar.selectbox("Time Window", ["All Hours", "Peak Hours Only", "Off-Peak Hours Only"], index=0)
day_type = st.sidebar.selectbox("Day Type", ["All Days", "Weekday (Mon-Fri)", "Weekend (Sat-Sun)"], index=0)

festival_choices = sorted([f for f in df["festival_name"].dropna().unique() if f != "Regular Day"])
calendar_filter = st.sidebar.selectbox(
    "Festival / Calendar Filter",
    ["All Days", "Festival / Holiday Only", "Regular Days Only"] + festival_choices,
    index=0,
)

weather_opts = sorted(df["weather"].dropna().unique().tolist())
selected_weather = st.sidebar.multiselect("Weather Condition", weather_opts, default=weather_opts)

road_opts = sorted(df["road_type"].dropna().unique().tolist())
selected_roads = st.sidebar.multiselect("Road Type", road_opts, default=road_opts)

st.sidebar.markdown("---")
st.sidebar.subheader("Map Overlay Controls")
show_dbscan = st.sidebar.checkbox("Show DBSCAN Hotspot Circles", value=True)
show_heatmap = st.sidebar.checkbox("Show Incident Density Heatmap", value=False)
show_snapped = st.sidebar.checkbox("Show Snapped Centerline Connectors", value=False, disabled=(snapped_df is None))

# ---------------------------------------------------------------------
# APPLY SIDEBAR FILTERS
# ---------------------------------------------------------------------
filtered = df.copy()
if selected_locality == "All Named Localities Only":
    filtered = filtered[filtered["area"] != "Kolkata (General)"]
elif selected_locality != "All Kolkata (City-Wide)":
    filtered = filtered[filtered["area"] == selected_locality]

if time_window == "Peak Hours Only":
    filtered = filtered[filtered["is_peak_hour"] == 1]
elif time_window == "Off-Peak Hours Only":
    filtered = filtered[filtered["is_peak_hour"] == 0]

if day_type == "Weekday (Mon-Fri)":
    filtered = filtered[filtered["is_weekend"] == 0]
elif day_type == "Weekend (Sat-Sun)":
    filtered = filtered[filtered["is_weekend"] == 1]

if calendar_filter == "Festival / Holiday Only":
    filtered = filtered[filtered["is_festival"] == 1]
elif calendar_filter == "Regular Days Only":
    filtered = filtered[filtered["is_festival"] == 0]
elif calendar_filter != "All Days":
    filtered = filtered[filtered["festival_name"] == calendar_filter]

if selected_weather:
    filtered = filtered[filtered["weather"].isin(selected_weather)]
if selected_roads:
    filtered = filtered[filtered["road_type"].isin(selected_roads)]

# ---------------------------------------------------------------------
# HERO BANNER & KPI STRIP
# ---------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-title">Kolkata Urban Traffic Intelligence & Hotspot Dashboard</div>
        <p class="hero-sub">
            Road-Segment Traffic Stress Mapping · Spatio-Temporal DBSCAN & HDBSCAN Audit ·
            Explainable ML Risk Simulator · Corridor Priority Scorecard · Webel More Signal Optimizer (v3)
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4, k5 = st.columns(5)
n_filt = len(filtered)
red_share = (filtered[tier_col] == "Red").mean() * 100 if n_filt else 0.0
yel_share = (filtered[tier_col] == "Yellow").mean() * 100 if n_filt else 0.0
avg_risk = filtered["risk_score"].mean() if n_filt else 0.0
active_clusters = int(filtered.loc[filtered[cluster_col] >= 0, cluster_col].nunique()) if n_filt else 0
base_red = (df[tier_col] == "Red").mean() * 100
base_risk = df["risk_score"].mean()

k1.metric("Filtered Records", f"{n_filt:,}", f"{(n_filt / len(df) * 100):.1f}% of city")
k2.metric("Red Tier Share", f"{red_share:.1f}%", f"{red_share - base_red:+.1f} pp vs city", delta_color="inverse")
k3.metric("Yellow Tier Share", f"{yel_share:.1f}%")
k4.metric("Avg Risk Score", f"{avg_risk:.3f}", f"{avg_risk - base_risk:+.3f} vs city", delta_color="inverse")
k5.metric("Active DBSCAN Hotspots", f"{active_clusters}")

# ---------------------------------------------------------------------
# MAP LAYER HELPERS
# ---------------------------------------------------------------------
def add_dbscan_markers(fmap, data_df, c_col):
    valid_c = data_df[data_df[c_col] >= 0]
    if valid_c.empty:
        return
    grp = valid_c.groupby(c_col).agg(
        count=("latitude", "count"),
        lat=("latitude", "mean"),
        lon=("longitude", "mean"),
        avg_risk=("risk_score", "mean"),
        peak_pct=("is_peak_hour", lambda s: s.mean() * 100.0),
        areas=("area", lambda s: ", ".join([a for a in s.unique() if a != "Kolkata (General)"][:3]) or "Kolkata Urban"),
    ).reset_index()

    for _, r in grp.iterrows():
        cid = int(r[c_col])
        risk = float(r["avg_risk"])
        color = "#dc2626" if risk >= 0.55 else ("#f59e0b" if risk >= 0.40 else "#16a34a")
        snap_info = snapped_lookup.get(cid) if c_col == "dbscan_congestion_red" else None
        road_line = ""
        if snap_info:
            road_line = (
                f"<br><b>Snapped Arterial:</b> {snap_info['snapped_road']} "
                f"({snap_info['highway_class']}, {snap_info['snap_dist_m']} m)"
            )
        popup_html = (
            f"<div style='font-family:sans-serif;font-size:13px;min-width:225px;'>"
            f"<b>DBSCAN Hotspot #{cid}</b><br>"
            f"<b>Area:</b> {r['areas']}{road_line}<br>"
            f"<b>Incidents:</b> {int(r['count'])}<br>"
            f"<b>Avg Risk Score:</b> {risk:.3f}<br>"
            f"<b>Peak-Hour Share:</b> {r['peak_pct']:.1f}%"
            f"</div>"
        )
        radius = float(np.clip(7 + r["count"] * 0.42, 7, 20))
        folium.CircleMarker(
            location=[float(r["lat"]), float(r["lon"])],
            radius=radius,
            color="#7f1d1d" if risk >= 0.55 else color,
            weight=2,
            fill=True,
            fill_color=color,
            fill_opacity=0.68,
            popup=folium.Popup(popup_html, max_width=300),
        ).add_to(fmap)

# ---------------------------------------------------------------------
# SIX-TAB ARCHITECTURE (CORE TRAFFIC ENGINEERING EDITION)
# ---------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Arterial Stress & Time-Shift Maps",
    "DBSCAN vs. HDBSCAN Audit",
    "ML Risk Predictor & Simulator",
    "Corridor Priority Scorecard",
    "Temporal, Polar Clock & Festivals",
    "Webel More & Signal Optimizer",
])

# =====================================================================
# TAB 1: ROAD-SEGMENT STRESS MAP, SPATIO-TEMPORAL MIGRATION & SPLIT VIEW
# =====================================================================
with tab1:
    map_mode = st.radio(
        "Geospatial Traffic Analysis Mode",
        [
            "Arterial Road-Segment Traffic Stress Map",
            "Spatio-Temporal Hotspot Migration (4 Time Windows)",
            "DBSCAN vs. K-Means Side-by-Side Comparison",
        ],
        horizontal=True,
    )

    if filtered.empty:
        st.warning("No records match the current sidebar filters. Widen one or more filters.")
    elif map_mode == "Arterial Road-Segment Traffic Stress Map":
        st.subheader("Kolkata OSM Arterial Traffic Stress Map (3,379 Road Segments Scored)")
        stress_filter = st.multiselect(
            "Visible Road Stress Tiers",
            ["Critical Stress", "High Stress", "Moderate Stress", "Low Stress", "No Recorded Incidents"],
            default=["Critical Stress", "High Stress", "Moderate Stress", "Low Stress"],
        )

        if selected_locality not in ("All Kolkata (City-Wide)", "All Named Localities Only"):
            map_center = [float(filtered["latitude"].mean()), float(filtered["longitude"].mean())]
            zoom_start = 13
        else:
            map_center = [22.555, 88.360]
            zoom_start = 11

        m = make_basemap(map_center, zoom_start)

        if stressed_geojson is not None:
            tier_styles = {
                "Critical Stress": ("#b91c1c", 4.0, 0.92),
                "High Stress": ("#ea580c", 3.0, 0.84),
                "Moderate Stress": ("#eab308", 2.2, 0.78),
                "Low Stress": ("#16a34a", 1.5, 0.65),
                "No Recorded Incidents": ("#94a3b8", 1.0, 0.35),
            }
            visible_feats = [
                ft for ft in stressed_geojson["features"]
                if ft["properties"].get("stress_tier") in stress_filter
            ]
            if visible_feats:
                folium.GeoJson(
                    {"type": "FeatureCollection", "features": visible_feats},
                    name="Stressed OSM Arterials",
                    style_function=lambda feat: {
                        "color": tier_styles.get(feat["properties"].get("stress_tier"), ("#94a3b8", 1.0, 0.4))[0],
                        "weight": tier_styles.get(feat["properties"].get("stress_tier"), ("#94a3b8", 1.0, 0.4))[1],
                        "opacity": tier_styles.get(feat["properties"].get("stress_tier"), ("#94a3b8", 1.0, 0.4))[2],
                    },
                    tooltip=folium.GeoJsonTooltip(
                        fields=["road_name", "highway_class", "stress_tier", "stress_score", "nearby_incidents", "red_cong_pct", "avg_risk"],
                        aliases=["Road:", "OSM Class:", "Stress Tier:", "Stress Score:", "Nearby Incidents (<=450m):", "Red Congestion (%):", "Avg Risk:"],
                    ),
                ).add_to(m)

        if show_heatmap:
            heat_pts = filtered[["latitude", "longitude"]].dropna().values.tolist()
            if heat_pts:
                HeatMap(heat_pts, radius=16, blur=20, min_opacity=0.32).add_to(m)
        if show_dbscan:
            add_dbscan_markers(m, filtered, cluster_col)
        if show_snapped and snapped_df is not None and is_congestion_view:
            active_ids = set(filtered.loc[filtered["dbscan_congestion_red"] >= 0, "dbscan_congestion_red"].unique())
            for _, sr in snapped_df[snapped_df["cluster_id"].isin(active_ids)].iterrows():
                folium.PolyLine(
                    locations=[[sr["orig_lat"], sr["orig_lon"]], [sr["snapped_lat"], sr["snapped_lon"]]],
                    color="#0f172a" if "Dark" not in basemap_choice else "#f8fafc",
                    weight=2,
                    dash_array="4, 4",
                    opacity=0.85,
                ).add_to(m)

        st_folium(m, use_container_width=True, height=540, returned_objects=[], key="stress_road_map")
        st.caption(
            "Road stress color key (450 m corridor buffer across all 3,025 Kolkata records): "
            "Crimson = Critical (>=65), Red-Orange = High (45–64), Amber = Moderate (25–44), Green = Low (<25). Hover any road segment for exact metrics."
        )

        if road_stress_df is not None:
            st.markdown("#### Highest-Stress Named Kolkata Arterial Corridors")
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Critical Stress Segments", "226", "6.7% of arterials", delta_color="inverse")
            r2.metric("High Stress Segments", "755", "22.3% of arterials", delta_color="inverse")
            r3.metric("Top Corridor Stress", f"{road_stress_df.iloc[0]['max_stress']:.1f}", road_stress_df.iloc[0]["road_name"])
            r4.metric("Named Arterials Scored", f"{len(road_stress_df):,}")

            st.dataframe(
                road_stress_df.head(20).rename(columns={
                    "road_name": "Arterial Road Name",
                    "highway_class": "OSM Class",
                    "segments": "Scored Segments",
                    "max_stress": "Peak Segment Stress (0–100)",
                    "avg_stress": "Mean Corridor Stress",
                    "peak_incidents_on_seg": "Max Incidents / Segment",
                    "avg_red_cong_pct": "Avg Red Congestion (%)",
                    "avg_risk": "Avg Risk Score",
                }),
                use_container_width=True,
                hide_index=True,
            )

    elif map_mode == "Spatio-Temporal Hotspot Migration (4 Time Windows)":
        st.subheader("Diurnal Hotspot Formation & Migration Across 4 Kolkata Time Windows")
        if st_hotspots_df is None:
            st.info("Upload `spatiotemporal_hotspots.csv` to enable spatio-temporal migration tracking.")
        else:
            w_order = [
                "Morning Rush (07:00-11:59)",
                "Midday Flow (12:00-16:59)",
                "Evening Rush (17:00-21:59)",
                "Late Night (22:00-06:59)",
            ]
            w_colors = {
                "Morning Rush (07:00-11:59)": "#dc2626",
                "Midday Flow (12:00-16:59)": "#16a34a",
                "Evening Rush (17:00-21:59)": "#7c3aed",
                "Late Night (22:00-06:59)": "#0284c7",
            }
            c_st1, c_st2, c_st3, c_st4 = st.columns(4)
            for col_obj, w_name in zip([c_st1, c_st2, c_st3, c_st4], w_order):
                sub_w = st_hotspots_df[st_hotspots_df["time_window"] == w_name]
                col_obj.metric(
                    w_name.split(" (")[0],
                    f"{len(sub_w)} hotspots",
                    f"{int(sub_w['incidents'].sum())} red inc | risk {sub_w['avg_risk'].mean():.3f}" if len(sub_w) else "0 red inc",
                )

            win_pick = st.selectbox(
                "Select Time Window to Map",
                ["All 4 Diurnal Windows (Color-Coded)"] + w_order,
                index=0,
            )
            st_sub = st_hotspots_df if win_pick.startswith("All 4") else st_hotspots_df[st_hotspots_df["time_window"] == win_pick]

            m_st = make_basemap([22.555, 88.360], 11)
            for _, row in st_sub.iterrows():
                col = w_colors.get(row["time_window"], "#2563eb")
                popup_html = (
                    f"<div style='font-family:sans-serif;font-size:13px;min-width:225px;'>"
                    f"<b>{row['time_window']}</b><br>"
                    f"<b>Nearest Arterial:</b> {row['nearest_road']}<br>"
                    f"<b>Area:</b> {row['areas']}<br>"
                    f"<b>Persistence:</b> {row['persistence_type']}<br>"
                    f"<b>Red Incidents:</b> {int(row['incidents'])} | <b>Avg Risk:</b> {row['avg_risk']:.3f}"
                    f"</div>"
                )
                folium.CircleMarker(
                    location=[float(row["lat"]), float(row["lon"])],
                    radius=float(np.clip(7 + row["incidents"] * 0.9, 7, 19)),
                    color=col,
                    weight=2,
                    fill=True,
                    fill_color=col,
                    fill_opacity=0.72,
                    popup=folium.Popup(popup_html, max_width=300),
                ).add_to(m_st)

            st_folium(m_st, use_container_width=True, height=500, returned_objects=[], key="spatiotemporal_map")
            st.caption(
                "Window color key: Red = Morning Rush (07–11), Green = Midday Flow (12–16), "
                "Purple = Evening Rush (17–21), Blue = Late Night (22–06). Notice the 18 → 1 → 18 → 8 hotspot collapse and resurgence."
            )

            st.dataframe(
                st_sub[["time_window", "nearest_road", "areas", "incidents", "avg_risk", "persistence_type"]].rename(columns={
                    "time_window": "Diurnal Window",
                    "nearest_road": "Nearest Arterial Road",
                    "areas": "Local Area Tags",
                    "incidents": "Clustered Red Incidents",
                    "avg_risk": "Avg Risk",
                    "persistence_type": "Corridor Persistence",
                }),
                use_container_width=True,
                hide_index=True,
            )

    else:
        st.subheader("Side-by-Side Comparison: DBSCAN Corridor Hotspots vs. K-Means (k=6)")
        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("**Left: Metric DBSCAN (Corridor-Shaped, Noise Filtered — Silhouette 0.6423)**")
            m_l = make_basemap([22.555, 88.360], 11)
            add_dbscan_markers(m_l, filtered, cluster_col)
            st_folium(m_l, use_container_width=True, height=470, returned_objects=[], key="cmp_dbscan_v3")
        with c_right:
            st.markdown("**Right: K-Means (k=6 Forced Partitions, 0% Noise — Silhouette 0.3869)**")
            m_r = make_basemap([22.555, 88.360], 11)
            palette = ["#2563eb", "#16a34a", "#f59e0b", "#dc2626", "#7c3aed", "#0891b2"]
            sample_km = filtered.sample(min(700, len(filtered)), random_state=42)
            for _, pt in sample_km.iterrows():
                kid = int(pt["kmeans_all"]) % len(palette)
                folium.CircleMarker(
                    location=[float(pt["latitude"]), float(pt["longitude"])],
                    radius=3,
                    color=palette[kid],
                    fill=True,
                    fill_opacity=0.65,
                ).add_to(m_r)
            km_c = filtered.groupby("kmeans_all").agg(lat=("latitude", "mean"), lon=("longitude", "mean"), count=("latitude", "count")).reset_index()
            for _, kr in km_c.iterrows():
                folium.Marker(
                    location=[float(kr["lat"]), float(kr["lon"])],
                    icon=folium.Icon(color="darkblue", icon="flag"),
                    popup=f"K-Means Zone #{int(kr['kmeans_all'])} ({int(kr['count'])} pts)",
                ).add_to(m_r)
            st_folium(m_r, use_container_width=True, height=470, returned_objects=[], key="cmp_kmeans_v3")

# =====================================================================
# TAB 2: 3-WAY CLUSTERING AUDIT (DBSCAN vs. HDBSCAN vs. K-MEANS)
# =====================================================================
with tab2:
    st.subheader("1. 3-Way Geospatial Clustering Benchmark: DBSCAN vs. HDBSCAN vs. K-Means (UTM Zone 45N)")

    if bench3_df is not None:
        st.caption(
            "HDBSCAN captures variable density slightly better across all unstratified incidents (0.4795 Silhouette), "
            "while metric DBSCAN (eps = 900 m) decisively outperforms both HDBSCAN and K-Means on the target "
            "High-Congestion Red Tier (0.6423 vs. 0.4202 vs. 0.3869) and High-Risk Red Tier (0.5663 vs. 0.4546 vs. 0.3834)."
        )
        st.dataframe(bench3_df, use_container_width=True, hide_index=True)

        b1, b2 = st.columns(2)
        with b1:
            fig_sil = px.bar(
                bench3_df, x="Subset", y="Silhouette", color="Algorithm", barmode="group",
                title="Silhouette Score Comparison (Higher is Better)",
            )
            st.plotly_chart(fig_sil, use_container_width=True)
        with b2:
            fig_dbi = px.bar(
                bench3_df, x="Subset", y="Davies_Bouldin", color="Algorithm", barmode="group",
                title="Davies-Bouldin Index Comparison (Lower is Better)",
            )
            st.plotly_chart(fig_dbi, use_container_width=True)

    if eps_sweep_df is not None and kdist_df is not None:
        st.markdown("---")
        st.subheader("2. DBSCAN Parameter Justification: Epsilon Sensitivity Sweep & k-Distance Elbow")
        p1, p2 = st.columns(2)
        with p1:
            fig_sw = go.Figure()
            fig_sw.add_trace(go.Scatter(
                x=eps_sweep_df["eps_m"], y=eps_sweep_df["silhouette"],
                mode="lines+markers", name="Silhouette (Higher Better)",
                line=dict(color="#2563eb", width=3), marker=dict(size=8),
            ))
            fig_sw.add_trace(go.Scatter(
                x=eps_sweep_df["eps_m"], y=eps_sweep_df["davies_bouldin"],
                mode="lines+markers", name="Davies-Bouldin (Lower Better)",
                line=dict(color="#dc2626", width=3), marker=dict(size=8),
            ))
            fig_sw.add_vline(
                x=900, line_dash="dash", line_color="#16a34a", line_width=2,
                annotation_text="Selected eps = 900 m", annotation_position="top right",
            )
            fig_sw.update_layout(
                title="Cluster Separation Metrics Across Epsilon (500 m – 1,500 m)",
                xaxis_title="DBSCAN Epsilon Radius (meters)",
                yaxis_title="Score Value",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_sw, use_container_width=True)

        with p2:
            fig_kd = px.line(
                kdist_df, x="point_rank", y="k7_distance_m",
                labels={"point_rank": "Sorted High-Congestion Points", "k7_distance_m": "7th-Nearest Neighbor Distance (m)"},
                title="DBSCAN k-Distance Elbow Curve (k = 7, UTM Zone 45N)",
            )
            fig_kd.update_traces(line=dict(color="#7c3aed", width=2.5))
            fig_kd.add_hline(
                y=900, line_dash="dash", line_color="#16a34a", line_width=2,
                annotation_text="eps = 900 m threshold", annotation_position="top left",
            )
            st.plotly_chart(fig_kd, use_container_width=True)

        st.dataframe(
            eps_sweep_df.rename(columns={
                "eps_m": "Epsilon (m)", "min_samples": "Min Samples", "clusters_found": "Clusters Found",
                "clustered_points": "Clustered Points", "noise_pct": "Noise (%)",
                "silhouette": "Silhouette Score", "davies_bouldin": "Davies-Bouldin Index", "selected": "Selected Config",
            }),
            use_container_width=True,
            hide_index=True,
        )

# =====================================================================
# TAB 3: EXPLAINABLE ML TRAFFIC & RISK PREDICTOR ("WHAT-IF" SIMULATOR)
# =====================================================================
with tab3:
    st.subheader("Interactive Kolkata Traffic Congestion & Accident Risk Simulator (Random Forest)")
    st.caption(
        "Trained strictly on pre-incident context (time, day, festival, weather, visibility, road type, coordinates, "
        "and distance to Geofabrik OSM arterials) with zero post-incident data leakage."
    )

    cong_model, risk_model, _ = train_traffic_predictors(df)

    loc_list = ["Kolkata (City Average)"] + named_areas
    sim_c1, sim_c2, sim_c3, sim_c4 = st.columns(4)
    sim_loc = sim_c1.selectbox("Target Kolkata Locality", loc_list, index=0)
    sim_hour = sim_c2.slider("Hour of Day (0–23)", min_value=0, max_value=23, value=18)
    sim_day = sim_c3.selectbox("Day of Week", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"], index=4)
    sim_fest = sim_c4.selectbox("Calendar Type", ["Regular Day", "Festival / Holiday"], index=0)

    sim_c5, sim_c6, sim_c7 = st.columns(3)
    sim_weather = sim_c5.selectbox("Weather Condition", sorted(df["weather"].dropna().unique().tolist()), index=0)
    vis_opts = sorted(df["visibility"].dropna().astype(str).str.strip().str.lower().unique().tolist())
    sim_vis = sim_c6.selectbox("Visibility Level", vis_opts, index=0)
    sim_road = sim_c7.selectbox("Road Type", sorted(df["road_type"].dropna().unique().tolist()), index=2 if "urban" in df["road_type"].unique() else 0)

    loc_sub = df if sim_loc == "Kolkata (City Average)" else df[df["area"] == sim_loc]
    loc_x = float(loc_sub["x_m"].median())
    loc_y = float(loc_sub["y_m"].median())
    loc_dist = float(loc_sub["dist_to_arterial_m"].median())
    loc_art400 = float(loc_sub["arterials_within_400m"].median())

    def make_sim_row(h_val):
        return {
            "hour": h_val,
            "hour_sin": np.sin(2 * np.pi * h_val / 24.0),
            "hour_cos": np.cos(2 * np.pi * h_val / 24.0),
            "is_peak_hour": 1 if (8 <= h_val <= 11 or 17 <= h_val <= 20) else 0,
            "is_weekend": 1 if sim_day in ("Saturday", "Sunday") else 0,
            "is_festival": 1 if sim_fest == "Festival / Holiday" else 0,
            "x_m": loc_x,
            "y_m": loc_y,
            "dist_to_arterial_m": loc_dist,
            "arterials_within_400m": loc_art400,
            "day_of_week": sim_day,
            "weather": sim_weather,
            "road_type": sim_road,
            "visibility_str": sim_vis,
        }

    sim_24_df = pd.DataFrame([make_sim_row(h) for h in range(24)])
    probs_cong_24 = cong_model.predict_proba(sim_24_df)[:, 1] * 100.0
    probs_risk_24 = risk_model.predict_proba(sim_24_df)[:, 1] * 100.0

    cur_cong_p = float(probs_cong_24[sim_hour])
    cur_risk_p = float(probs_risk_24[sim_hour])
    cong_tier_pred = "High Congestion Alert" if cur_cong_p >= 55 else ("Moderate Flow" if cur_cong_p >= 35 else "Smooth Flow")
    risk_tier_pred = "Elevated Accident Risk" if cur_risk_p >= 35 else ("Moderate Risk" if cur_risk_p >= 18 else "Low Risk")

    p_k1, p_k2, p_k3, p_k4 = st.columns(4)
    p_k1.metric("Predicted Red-Congestion Prob.", f"{cur_cong_p:.1f}%", cong_tier_pred)
    p_k2.metric("Predicted High-Risk Prob.", f"{cur_risk_p:.1f}%", risk_tier_pred)
    p_k3.metric("Median Dist. to Arterial", f"{loc_dist:.0f} m", f"{loc_art400:.0f} arterials <=400m")
    p_k4.metric("Peak Forecast Hour (Today)", f"{int(np.argmax(probs_cong_24)):02d}:00", f"{probs_cong_24.max():.1f}% max cong.")

    # 24-Hour Forecast Curve for this exact scenario
    fc_df = pd.DataFrame({
        "Hour": list(range(24)),
        "High Congestion Prob (%)": np.round(probs_cong_24, 1),
        "High Accident Risk Prob (%)": np.round(probs_risk_24, 1),
    })
    fig_fc = go.Figure()
    fig_fc.add_trace(go.Scatter(
        x=fc_df["Hour"], y=fc_df["High Congestion Prob (%)"],
        mode="lines+markers", name="High Congestion Prob (%)",
        line=dict(color="#2563eb", width=3),
    ))
    fig_fc.add_trace(go.Scatter(
        x=fc_df["Hour"], y=fc_df["High Accident Risk Prob (%)"],
        mode="lines+markers", name="High Accident Risk Prob (%)",
        line=dict(color="#dc2626", width=3),
    ))
    fig_fc.add_vline(
        x=sim_hour, line_dash="dash", line_color="#16a34a", line_width=2,
        annotation_text=f"Selected {sim_hour:02d}:00", annotation_position="top right",
    )
    fig_fc.update_layout(
        title=f"24-Hour ML Traffic & Risk Forecast — {sim_loc} ({sim_day}, {sim_weather}, {sim_vis} visibility)",
        xaxis_title="Hour of Day (0–23)",
        yaxis_title="Predicted Probability (%)",
        yaxis_range=[0, 100],
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_fc, use_container_width=True)

    st.markdown("---")
    st.subheader("5-Fold Cross-Validation Model Benchmark & Feature Importance")
    if ml_bench_df is not None:
        st.dataframe(ml_bench_df, use_container_width=True, hide_index=True)

    if ml_fi_df is not None:
        fi1, fi2 = st.columns(2)
        with fi1:
            sub_c = ml_fi_df[ml_fi_df["Target"] == "High Congestion (Red Tier)"].head(8).iloc[::-1]
            fig_fic = px.bar(
                sub_c, x="Importance", y="Feature", orientation="h",
                color_discrete_sequence=["#2563eb"],
                title="Top Drivers of High Traffic Congestion (RF)",
            )
            st.plotly_chart(fig_fic, use_container_width=True)
        with fi2:
            sub_r = ml_fi_df[ml_fi_df["Target"] == "High Accident Risk (Red Tier)"].head(8).iloc[::-1]
            fig_fir = px.bar(
                sub_r, x="Importance", y="Feature", orientation="h",
                color_discrete_sequence=["#dc2626"],
                title="Top Drivers of High Accident Risk (RF)",
            )
            st.plotly_chart(fig_fir, use_container_width=True)

# =====================================================================
# TAB 4: CORRIDOR PRIORITY SCORECARD & INTERVENTION PLAN
# =====================================================================
with tab4:
    st.subheader("Kolkata Corridor Priority Scorecard & Traffic Engineering Action Plan")

    if scorecard_df is None:
        st.info("Upload `kolkata_corridor_scorecard.csv` to enable the Corridor Priority Scorecard.")
    else:
        t1_cnt = int((scorecard_df["priority_tier"] == "Tier 1: Critical").sum())
        t2_cnt = int((scorecard_df["priority_tier"] == "Tier 2: Peak Control").sum())
        t3_cnt = int((scorecard_df["priority_tier"] == "Tier 3: Monitor").sum())
        top_row = scorecard_df.iloc[0]

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Tier 1: Critical Corridors", f"{t1_cnt}", "Immediate Intervention")
        s2.metric("Tier 2: Peak Control", f"{t2_cnt}", "Peak-Hour Management")
        s3.metric("Tier 3: Monitor", f"{t3_cnt}", "Routine Audit")
        s4.metric("#1 Ranked Corridor", f"{top_row['snapped_road']}", f"CPI Score: {top_row['priority_score']}")

        tier_colors = {
            "Tier 1: Critical": "#dc2626",
            "Tier 2: Peak Control": "#f59e0b",
            "Tier 3: Monitor": "#2563eb",
        }

        sc1, sc2 = st.columns(2)
        with sc1:
            fig_bub = px.scatter(
                scorecard_df, x="incidents", y="avg_risk", size="peak_pct", color="priority_tier",
                hover_name="corridor_label", hover_data=["priority_score", "snap_dist_m", "recommended_intervention"],
                color_discrete_map=tier_colors,
                labels={"incidents": "High-Congestion Incidents", "avg_risk": "Average Risk Score", "priority_tier": "Priority Tier"},
                title="Hotspot Risk vs. Volume Quadrant (Bubble Size = Peak-Hour %)",
            )
            st.plotly_chart(fig_bub, use_container_width=True)
        with sc2:
            top15 = scorecard_df.head(15).iloc[::-1]
            fig_rank = px.bar(
                top15, x="priority_score", y="corridor_label", color="priority_tier", orientation="h",
                color_discrete_map=tier_colors,
                labels={"priority_score": "Composite Priority Index (0–100)", "corridor_label": "Snapped Arterial Corridor"},
                title="Top 15 Priority Kolkata Corridors (CPI Ranking)",
            )
            fig_rank.update_layout(yaxis_title="")
            st.plotly_chart(fig_rank, use_container_width=True)

        tier_filter = st.multiselect(
            "Filter Intervention Matrix by Priority Tier",
            ["Tier 1: Critical", "Tier 2: Peak Control", "Tier 3: Monitor"],
            default=["Tier 1: Critical", "Tier 2: Peak Control", "Tier 3: Monitor"],
        )
        sc_view = scorecard_df[scorecard_df["priority_tier"].isin(tier_filter)]

        st.dataframe(
            sc_view[[
                "priority_rank", "priority_tier", "priority_score", "corridor_label",
                "highway_class", "incidents", "peak_pct", "avg_risk", "snap_dist_m",
                "recommended_intervention",
            ]].rename(columns={
                "priority_rank": "Rank", "priority_tier": "Priority Tier", "priority_score": "CPI Score",
                "corridor_label": "Corridor / Local Area", "highway_class": "Class", "incidents": "Incidents",
                "peak_pct": "Peak %", "avg_risk": "Avg Risk", "snap_dist_m": "Snap (m)",
                "recommended_intervention": "Recommended Intervention",
            }),
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            label="Download Corridor Priority Scorecard (CSV)",
            data=sc_view.to_csv(index=False).encode("utf-8"),
            file_name="kolkata_corridor_priority_scorecard.csv",
            mime="text/csv",
        )

# =====================================================================
# TAB 5: TEMPORAL, 24-HOUR POLAR CLOCK, WEATHER & FESTIVALS
# =====================================================================
with tab5:
    st.subheader("Hourly Surges, 24-Hour Polar Traffic Clock, Weather & Festival Calendar")

    if filtered.empty:
        st.warning("No filtered records available for temporal analysis.")
    else:
        hourly = filtered.groupby("hour").agg(
            Total_Incidents=("risk_score", "count"),
            Red_Tier_Count=(tier_col, lambda s: (s == "Red").sum()),
            Avg_Risk=("risk_score", "mean"),
        ).reset_index()
        hourly["Hour_Label"] = hourly["hour"].apply(lambda h: f"{int(h):02d}:00")

        t_col1, t_col2 = st.columns([1.25, 1])
        with t_col1:
            hourly_m = hourly.melt(
                id_vars="hour", value_vars=["Total_Incidents", "Red_Tier_Count"],
                var_name="Metric", value_name="Count",
            )
            fig_hr = px.bar(
                hourly_m, x="hour", y="Count", color="Metric", barmode="group",
                color_discrete_map={"Total_Incidents": "#2563eb", "Red_Tier_Count": "#dc2626"},
                labels={"hour": "Hour of Day (0-23)"},
                title=f"Hourly Volume vs. Red Tier Count ({view_mode})",
            )
            st.plotly_chart(fig_hr, use_container_width=True)
        with t_col2:
            fig_pol = px.bar_polar(
                hourly, r="Red_Tier_Count", theta="Hour_Label", color="Avg_Risk",
                color_continuous_scale="YlOrRd", start_angle=90, direction="clockwise",
                title="24-Hour Polar Traffic Clock (Red Tier Intensity)",
            )
            fig_pol.update_layout(polar=dict(radialaxis=dict(showticklabels=True, ticks="")))
            st.plotly_chart(fig_pol, use_container_width=True)

        w_col, h_col = st.columns(2)
        with w_col:
            w_grp = filtered.groupby(["weather", tier_col]).size().reset_index(name="Count")
            fig_w = px.bar(
                w_grp, x="weather", y="Count", color=tier_col, barmode="group",
                color_discrete_map={"Green": "#16a34a", "Yellow": "#eab308", "Red": "#dc2626"},
                title=f"Green / Yellow / Red Distribution by Weather ({tier_col})",
            )
            st.plotly_chart(fig_w, use_container_width=True)
        with h_col:
            day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            piv = filtered.pivot_table(index="day_of_week", columns="hour", values="risk_score", aggfunc="mean")
            piv = piv.reindex([d for d in day_order if d in piv.index])
            fig_hm = px.imshow(
                piv, color_continuous_scale="RdYlGn_r", aspect="auto",
                labels={"x": "Hour", "y": "Day of Week", "color": "Avg Risk"},
                title="Average Risk Score Heatmap (Day vs. Hour)",
            )
            st.plotly_chart(fig_hm, use_container_width=True)

        st.markdown("---")
        st.markdown("#### Kolkata Festival Calendar Impact (2022–2025 City-Wide Reference)")
        fest_only = df[df["is_festival"] == 1]
        if not fest_only.empty:
            f_counts = fest_only.groupby("festival_name").agg(
                Incidents=("risk_score", "count"),
                Avg_Risk=("risk_score", "mean"),
            ).sort_values("Incidents", ascending=False).reset_index()
            fig_f = px.bar(
                f_counts, x="festival_name", y="Incidents", color="Avg_Risk",
                color_continuous_scale="YlOrRd",
                labels={"festival_name": "Festival / Holiday", "Avg_Risk": "Avg Risk"},
                title="Incident Count & Mean Risk Across Major Kolkata Festivals",
            )
            st.plotly_chart(fig_f, use_container_width=True)

        fest_comp = df.groupby("is_festival").agg(
            Incidents=("risk_score", "count"),
            Red_Congestion_Pct=("congestion_tier", lambda s: round((s == "Red").mean() * 100, 1)),
            Red_Risk_Pct=("risk_tier", lambda s: round((s == "Red").mean() * 100, 1)),
            Avg_Risk=("risk_score", lambda s: round(s.mean(), 3)),
        ).reset_index()
        fest_comp["Calendar Type"] = fest_comp["is_festival"].map({0: "Regular Day", 1: "Festival / Holiday"})
        st.dataframe(
            fest_comp[["Calendar Type", "Incidents", "Red_Congestion_Pct", "Red_Risk_Pct", "Avg_Risk"]].rename(
                columns={"Red_Congestion_Pct": "Red Congestion (%)", "Red_Risk_Pct": "Red Risk (%)", "Avg_Risk": "Avg Risk Score"}
            ),
            use_container_width=True,
            hide_index=True,
        )

# =====================================================================
# TAB 6: WEBEL MORE VALIDATION & WEBSTER SIGNAL-RETIMING OPTIMIZER
# =====================================================================
with tab6:
    st.subheader("Micro-Level Ground-Truth Validation & Signal-Retiming Optimizer: Webel More (Zenodo 11191588)")

    if sig_df is None or gps_runs_df is None:
        st.info("Upload Webel More validation CSVs to enable this tab.")
    else:
        v1, v2, v3, v4 = st.columns(4)
        v1.metric("Evening Peak Discharge", "9.06 veh/cycle", "+81.2% vs Midday (5.00)")
        v2.metric("Evening Peak Red Wait", "88.0 s", "+56.6% vs Midday (56.2 s)", delta_color="inverse")
        v3.metric("Evening Peak GPS Speed", "15.86 km/h", "-8.9% vs Midday (17.40 km/h)", delta_color="inverse")
        v4.metric("Max Single GPS Stall", "111.0 s", "+59.0 s vs Midday (52.0 s)", delta_color="inverse")

        # Interactive Webster Signal-Retiming Simulator
        st.markdown("---")
        st.markdown("#### 1. Interactive Evening-Peak Signal-Retiming Optimizer (Webster Delay Model)")
        st.caption(
            "Calibrated to observed Webel More evening peak cycles (125.8 s total cycle: 37.8 s green, 88.0 s red, "
            "9.06 vehicles/cycle discharge). Slide below to test reallocating red phase to peak green time."
        )

        delta_g = st.slider("Proposed Evening Peak Green-Phase Extension (seconds)", min_value=0, max_value=20, value=10, step=1)
        C_obs, g_obs = 125.8, 37.8
        q_obs = 9.06 / C_obs
        s_sat = 9.06 / (g_obs * 0.85)

        def webster_delay(dg):
            gn = g_obs + dg
            lam = gn / C_obs
            x_val = min(0.96, q_obs / (s_sat * lam))
            d_u = (0.5 * C_obs * (1 - lam) ** 2) / (1 - min(1.0, x_val) * lam)
            d_o = (x_val ** 2) / (2 * q_obs * max(0.04, 1 - x_val))
            return gn, C_obs - gn, lam, x_val, round(0.9 * (d_u + d_o), 1)

        _, _, _, _, base_delay = webster_delay(0)
        g_new, r_new, lam_new, x_new, d_new = webster_delay(delta_g)
        pct_saved = (base_delay - d_new) / base_delay * 100.0

        o1, o2, o3, o4 = st.columns(4)
        o1.metric("Adjusted Signal Split", f"{g_new:.1f}s G / {r_new:.1f}s R", f"+{delta_g}s peak green")
        o2.metric("Degree of Saturation (X)", f"{x_new:.3f}", f"{x_new - 0.850:+.3f} vs baseline", delta_color="inverse")
        o3.metric("Est. Avg Vehicle Delay", f"{d_new:.1f} s/veh", f"{d_new - base_delay:+.1f} s vs {base_delay:.1f} s", delta_color="inverse")
        o4.metric("Queue Delay Reduction", f"{pct_saved:.1f}%", "Webster Model")

        if sig_opt_df is not None:
            fig_opt = px.line(
                sig_opt_df, x="Green_s", y="Est_Avg_Delay_s", markers=True, text="Delay_Reduction_Pct",
                labels={"Green_s": "Evening Peak Green Phase Duration (s)", "Est_Avg_Delay_s": "Estimated Avg Vehicle Delay (s/veh)"},
                title="Webel More Evening Peak Delay Curve Under Green-Split Reallocation",
            )
            fig_opt.update_traces(line=dict(color="#2563eb", width=3), texttemplate="-%{text}%", textposition="top right")
            fig_opt.add_vline(x=g_new, line_dash="dash", line_color="#16a34a", annotation_text=f"Selected: {g_new:.1f}s")
            st.plotly_chart(fig_opt, use_container_width=True)
            st.dataframe(sig_opt_df, use_container_width=True, hide_index=True)

        st.markdown("---")
        st.markdown("#### 2. Observed Intersection Signal Cycles (11 CSVs, 123 Green & 123 Red Phases)")
        sig_agg = sig_df.groupby(["period", "phase"]).agg(
            Cycles=("duration_sec", "count"),
            Avg_Duration_s=("duration_sec", lambda s: round(s.mean(), 1)),
            Max_Duration_s=("duration_sec", lambda s: round(s.max(), 1)),
            Avg_Vehicles=("veh_count", lambda s: round(s.mean(), 2)),
            Avg_Headway_s=("headway_sec", lambda s: round(s.mean(), 2)),
        ).reset_index()
        sig_agg["Phase"] = sig_agg["phase"].map({"g": "Green (g)", "r": "Red (r)"})

        fig_sig = px.bar(
            sig_agg, x="period", y="Avg_Duration_s", color="Phase", barmode="group",
            color_discrete_map={"Green (g)": "#16a34a", "Red (r)": "#dc2626"},
            labels={"period": "Observed Period", "Avg_Duration_s": "Avg Phase Duration (s)"},
            title="Webel More Observed Green vs. Red Phase Duration",
        )
        st.plotly_chart(fig_sig, use_container_width=True)
        st.dataframe(
            sig_agg[["period", "Phase", "Cycles", "Avg_Duration_s", "Max_Duration_s", "Avg_Vehicles", "Avg_Headway_s"]].rename(
                columns={"period": "Observed Period", "Avg_Duration_s": "Avg Duration (s)", "Max_Duration_s": "Max Duration (s)",
                         "Avg_Vehicles": "Avg Vehicles / Cycle", "Avg_Headway_s": "Avg Headway Delay (s)"}
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("---")
        st.markdown("#### 3. Leader–Follower GPS Trajectories & Speed-Colored Map (12 Logs, 18,317 Points)")
        gps_plot = gps_runs_df.copy()
        gps_plot["Track"] = "ds" + gps_plot["ds_id"].astype(str) + "-" + gps_plot["role"]
        fig_crawl = px.bar(
            gps_plot, x="Track", y=["stop_pct", "crawl_pct"], barmode="group",
            labels={"value": "Share of Trip Time (%)", "variable": "Congestion Metric"},
            title="Stop (<3.6 km/h) vs. Crawl (<10 km/h) Time Share Across All 12 GPS Runs",
        )
        st.plotly_chart(fig_crawl, use_container_width=True)

        if gps_pairs_df is not None:
            st.dataframe(
                gps_pairs_df.rename(columns={
                    "ds_id": "Pair", "period": "Observed Period", "sync_secs": "Synced Seconds",
                    "median_sep_m": "Median Gap (m)", "queued_median_sep_m": "Queued Gap (m)",
                    "free_median_sep_m": "Free-Flow Gap (m)", "avg_pair_speed_kmh": "Avg Pair Speed (km/h)",
                }),
                use_container_width=True,
                hide_index=True,
            )

        if gps_tracks_df is not None:
            ds_select = st.selectbox(
                "Select Leader–Follower Experiment Pair to Plot",
                ["All 6 Paired Runs (ds 1 to ds 6)"] + [f"Pair ds {i}" for i in sorted(gps_tracks_df["ds_id"].unique())],
                index=0,
            )
            tr_sub = gps_tracks_df[gps_tracks_df["ds_id"] == int(ds_select.split()[-1])] if ds_select.startswith("Pair ds ") else gps_tracks_df
            wm_map = make_basemap([22.5718, 88.4266], 14)
            folium.Marker(
                location=[22.5718, 88.4266],
                popup="Webel More Intersection (Salt Lake Sector V)",
                icon=folium.Icon(color="red", icon="flag"),
            ).add_to(wm_map)

            stride = max(1, len(tr_sub) // 900)
            for _, pt in tr_sub.iloc[::stride].iterrows():
                spd = float(pt["speed_kmh"])
                c = "#dc2626" if spd < 10.0 else ("#f59e0b" if spd < 25.0 else "#16a34a")
                folium.CircleMarker(
                    location=[float(pt["lat"]), float(pt["lon"])],
                    radius=3, color=c, fill=True, fill_color=c, fill_opacity=0.8,
                    popup=f"ds {int(pt['ds_id'])} {pt['role']} | {spd:.1f} km/h | {pt['period']}",
                ).add_to(wm_map)

            st_folium(wm_map, use_container_width=True, height=450, returned_objects=[], key="webel_gps_map_v3")
            st.caption(
                "GPS speed color key: Red (< 10 km/h stop-and-go crawl), Amber (10–25 km/h moderate flow), "
                "Green (> 25 km/h free flow). All timestamps converted from UTC to IST (+05:30)."
            )

        st.markdown("---")
        st.download_button(
            label="Download Currently Filtered Kolkata Dataset (CSV)",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="kolkata_traffic_filtered.csv",
            mime="text/csv",
        )
