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
    page_title="Kolkata Urban Traffic Intelligence — GATv2-DEC Dashboard (v4.1)",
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
        background: linear-gradient(135deg, rgba(37, 99, 235, 0.14), rgba(124, 58, 237, 0.10));
        border-left: 5px solid #2563eb;
        margin-bottom: 1rem;
    }
    .hero-title {
        font-size: 1.66rem;
        font-weight: 700;
        margin: 0 0 0.2rem 0;
        line-height: 1.25;
    }
    .hero-sub {
        font-size: 0.90rem;
        opacity: 0.86;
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

# Day 5 & Day 5.1 Deep Learning Artifacts (GATv2-DEC + Ablation + Ripple Engine)
gat_geojson = load_optional_geojson("kolkata_gat_road_predictions.geojson")
gnn_imp_ablation_df = load_optional_csv("gnn_imputation_ablation.csv")
gat_imp_bench_df = load_optional_csv("gat_imputation_benchmark.csv")
gat_unrec_df = load_optional_csv("kolkata_gat_inferred_unrecorded.csv")
gat_graph_bench_df = load_optional_csv("gat_dec_vs_baselines_graph.csv")
gat_dec_ablation_df = load_optional_csv("gat_dec_component_ablation.csv")
gat_k_sweep_df = load_optional_csv("gat_dec_k_sensitivity.csv")
gat_regimes_df = load_optional_csv("gat_dec_regime_summary.csv")
gat_spill_df = load_optional_csv("gat_spillover_edges.csv")
gat_emb_df = load_optional_csv("gat_latent_embeddings.csv")
rip_sum_df = load_optional_csv("gat_cascading_ripple_summary.csv")
rip_det_df = load_optional_csv("gat_cascading_ripple_details.csv")
hac_point_bench_df = load_optional_csv("hac_vs_classical_point_benchmark.csv")

# Day 3 & Day 4 Artifacts
snapped_df = load_optional_csv("kolkata_osm_snapped_hotspots.csv")
stressed_geojson = load_optional_geojson("kolkata_stressed_arterials.geojson")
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
    return cong_pipe, risk_pipe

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
st.sidebar.subheader("Tab 2 Map Overlays")
show_dbscan = st.sidebar.checkbox("Show DBSCAN Hotspot Circles", value=True)
show_heatmap = st.sidebar.checkbox("Show Incident Density Heatmap", value=False)
show_snapped = st.sidebar.checkbox("Show Snapped Centerlines", value=False, disabled=(snapped_df is None))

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
# HERO BANNER & CLEAN KPI STRIP (ZERO TRUNCATION)
# ---------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-title">Kolkata Urban Traffic Intelligence — Road-Graph Deep Learning (GATv2-DEC)</div>
        <p class="hero-sub">
            Topology-Aware Graph Attention Clustering (GATv2-DEC) · GNN Architecture Ablation (GCN / GraphSAGE / GATv2) ·
            Counterfactual Cascading Ripple Simulator · Semi-Supervised Imputation · Classical Audit (incl. HAC) (v4.1)
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4, k5 = st.columns(5)
n_filt = len(filtered)
red_share = (filtered[tier_col] == "Red").mean() * 100 if n_filt else 0.0
avg_risk = filtered["risk_score"].mean() if n_filt else 0.0
base_red = (df[tier_col] == "Red").mean() * 100
base_risk = df["risk_score"].mean()

k1.metric("Kolkata Road Graph", "3,379 nodes", "27,596 road edges")
k2.metric("GATv2-DEC Modularity", "0.6447", "+30.3% vs HAC-Ward")
k3.metric("GATv2 Imputation R²", "0.7423", "+0.107 vs GCN")
k4.metric("Filtered Incidents", f"{n_filt:,}", f"Red: {red_share:.1f}% ({red_share - base_red:+.1f} pp)", delta_color="inverse")
k5.metric("Avg Risk Score", f"{avg_risk:.3f}", f"{avg_risk - base_risk:+.3f} vs city", delta_color="inverse")

# ---------------------------------------------------------------------
# MAP HELPER FOR DBSCAN CIRCLES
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
# SIX CONCISE TABS (FULL DAY 3 + DAY 4 + DAY 5.1 SUITE)
# ---------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "GATv2-DEC Deep Learning",
    "Arterial Stress & Time-Shift",
    "Classical Audit (incl. HAC)",
    "ML Risk Simulator",
    "Corridor Scorecard & Clock",
    "Webel More & Optimizer",
])

# =====================================================================
# TAB 1: DAY 5 DEEP LEARNING CENTERPIECE (GATv2-DEC + ABLATION + RIPPLE)
# =====================================================================
with tab1:
    dl_view = st.radio(
        "Deep Learning Road-Graph Module",
        [
            "GATv2-DEC Regimes & Spillover",
            "What-If Cascading Ripple Simulator",
            "Zero-Incident Imputation & GNN Ablation",
            "Benchmarks, Component Ablation & K-Audit",
        ],
        horizontal=True,
    )

    REGIME_COLORS = {
        "Regime 1: Critical Arterial Spine": "#b91c1c",
        "Regime 2: High-Stress Core Corridors": "#ea580c",
        "Regime 3: Peak-Surge Connectors": "#7c3aed",
        "Regime 4: Moderate Urban Feeders": "#eab308",
        "Regime 5: Semi-Peripheral Links": "#0284c7",
        "Regime 6: Low-Stress Outer Network": "#16a34a",
    }

    if gat_geojson is None:
        st.warning("Upload Day 5 Deep Learning files (`kolkata_gat_road_predictions.geojson` and GAT CSVs) to view this tab.")

    elif dl_view == "GATv2-DEC Regimes & Spillover":
        st.subheader("Topology-Aware Road-Graph Clustering (GATv2-DEC) & Attention Spillover")
        c_dl1, c_dl2 = st.columns([2.2, 1])
        all_regimes = list(REGIME_COLORS.keys())
        sel_regimes = c_dl1.multiselect("Visible GATv2-DEC Corridor Regimes", all_regimes, default=all_regimes)
        show_spill_n = c_dl2.slider("Overlay Top Congestion Spillover Links", min_value=0, max_value=30, value=15, step=5)

        m_dl = make_basemap([22.558, 88.362], 11)
        vis_feats = [ft for ft in gat_geojson["features"] if ft["properties"].get("gat_regime") in sel_regimes]
        if vis_feats:
            folium.GeoJson(
                {"type": "FeatureCollection", "features": vis_feats},
                name="GATv2-DEC Corridor Regimes",
                style_function=lambda feat: {
                    "color": REGIME_COLORS.get(feat["properties"].get("gat_regime"), "#64748b"),
                    "weight": 3.4 if "Regime 1" in str(feat["properties"].get("gat_regime")) else (
                        2.5 if "Regime 2" in str(feat["properties"].get("gat_regime")) else 1.8
                    ),
                    "opacity": 0.86,
                },
                tooltip=folium.GeoJsonTooltip(
                    fields=["road_name", "highway_class", "gat_regime", "unified_stress", "gat_inferred_tier", "was_unrecorded"],
                    aliases=["Road:", "OSM Class:", "GATv2-DEC Regime:", "Unified Stress (0–100):", "Stress Tier:", "Zero-Incident Imputed:"],
                ),
            ).add_to(m_dl)

        if show_spill_n > 0 and gat_spill_df is not None:
            for _, sp in gat_spill_df.head(show_spill_n).iterrows():
                sp_html = (
                    f"<div style='font-family:sans-serif;font-size:13px;min-width:230px;'>"
                    f"<b>GATv2 Congestion Spillover</b><br>"
                    f"<b>From:</b> {sp['source_road']} (Stress {sp['source_stress']:.1f})<br>"
                    f"<b>To:</b> {sp['target_road']} (Stress {sp['target_stress']:.1f})<br>"
                    f"<b>Attention Weight (α):</b> {sp['attention_weight']:.4f}<br>"
                    f"<b>Spillover Index:</b> {sp['spillover_index']:.2f}"
                    f"</div>"
                )
                folium.PolyLine(
                    locations=[[sp["src_lat"], sp["src_lon"]], [sp["dst_lat"], sp["dst_lon"]]],
                    color="#0f172a" if "Dark" not in basemap_choice else "#f8fafc",
                    weight=4.5, opacity=0.9,
                    popup=folium.Popup(sp_html, max_width=300),
                ).add_to(m_dl)
                folium.CircleMarker(
                    location=[sp["dst_lat"], sp["dst_lon"]],
                    radius=5.5, color="#0f172a", fill=True, fill_color="#f43f5e", fill_opacity=0.95,
                    popup=folium.Popup(sp_html, max_width=300),
                ).add_to(m_dl)

        st_folium(m_dl, use_container_width=True, height=530, returned_objects=[], key="gat_regimes_map_v41")
        st.caption(
            "Regime colors: Crimson = Regime 1 Critical Spine, Orange = Regime 2 High-Stress Core, Purple = Regime 3 Peak Connectors, "
            "Amber = Regime 4 Urban Feeders, Blue = Regime 5 Semi-Peripheral, Green = Regime 6 Outer Network. Rose dots mark top GATv2 spillover junctions."
        )

        if gat_regimes_df is not None:
            st.markdown("#### Learned GATv2-DEC Kolkata Traffic Regimes (6 Topology-Connected Clusters)")
            st.dataframe(
                gat_regimes_df[["gat_regime", "segments", "mean_stress", "mean_risk", "mean_degree", "top_roads"]].rename(columns={
                    "gat_regime": "GATv2-DEC Traffic Regime", "segments": "Road Segments",
                    "mean_stress": "Mean Stress (0–100)", "mean_risk": "Mean Risk",
                    "mean_degree": "Avg Junction Degree", "top_roads": "Representative Kolkata Corridors",
                }),
                use_container_width=True, hide_index=True,
            )

        if gat_spill_df is not None:
            st.markdown("#### Top 15 Directional Congestion Spillover Junctions (Learned GATv2 Attention Weights)")
            st.dataframe(
                gat_spill_df.head(15)[[
                    "source_road", "target_road", "attention_weight", "source_stress", "target_stress", "spillover_index"
                ]].rename(columns={
                    "source_road": "Upstream Source Corridor", "target_road": "Downstream Target Corridor",
                    "attention_weight": "GATv2 Attention (α)", "source_stress": "Source Stress",
                    "target_stress": "Target Stress", "spillover_index": "Spillover Index (α × Stress)",
                }),
                use_container_width=True, hide_index=True,
            )

    elif dl_view == "What-If Cascading Ripple Simulator":
        st.subheader("Counterfactual GATv2 Cascading Network Ripple Simulator (1-Hop & 2-Hop Policy Impact)")
        if rip_sum_df is None or rip_det_df is None:
            st.info("Upload `gat_cascading_ripple_summary.csv` and `gat_cascading_ripple_details.csv` to enable this simulator.")
        else:
            st.caption(
                "Perturbs a target Kolkata arterial corridor by ±25 stress points (simulating either a monsoon/festival surge shock "
                "or targeted signal/decongestion relief) and propagates the cascading ripple across 1-hop and 2-hop neighboring roads via trained GATv2 attention."
            )
            rc1, rc2 = st.columns([1.4, 1])
            corr_list = rip_sum_df["Target_Corridor"].unique().tolist()
            default_idx = corr_list.index("Mahatma Gandhi Road") if "Mahatma Gandhi Road" in corr_list else 0
            sim_corr = rc1.selectbox("Select Target Kolkata Corridor", corr_list, index=default_idx)
            sim_scen = rc2.radio(
                "Counterfactual Perturbation",
                ["Intervention Relief (-25 Stress)", "Surge Shock (+25 Stress)"],
                horizontal=True,
            )
            is_relief = sim_scen.startswith("Intervention")

            row_s = rip_sum_df[(rip_sum_df["Target_Corridor"] == sim_corr) & (rip_sum_df["Scenario"] == sim_scen)].iloc[0]
            det_sub = rip_det_df[(rip_det_df["target_corridor"] == sim_corr) & (rip_det_df["scenario"] == sim_scen)].copy()

            rk1, rk2, rk3, rk4 = st.columns(4)
            rk1.metric("Impacted Neighbor Segments", f"{int(row_s['Impacted_Neighbor_Segs'])}", f"from {int(row_s['Source_Segments'])} target segs")
            rk2.metric("Mean 1-Hop Stress Delta", f"{row_s['Mean_1Hop_Delta']:+.2f} pts", "Direct junction neighbors")
            rk3.metric("Mean 2-Hop Stress Delta", f"{row_s['Mean_2Hop_Delta']:+.2f} pts", "Secondary spillover links")
            rk4.metric("Peak Single-Link Ripple", f"{row_s['Max_Neighbor_Delta']:+.2f} pts", "Strongest affected road")

            # Build interactive counterfactual map centered on target corridor & impacted neighbors
            if not det_sub.empty:
                m_center = [float(det_sub["lat"].mean()), float(det_sub["lon"].mean())]
                m_zoom = 13
            else:
                m_center, m_zoom = [22.565, 88.365], 12

            m_rip = make_basemap(m_center, m_zoom)

            # Highlight Target Corridor in bold Indigo
            target_feats = [ft for ft in gat_geojson["features"] if ft["properties"].get("road_name") == sim_corr]
            if target_feats:
                folium.GeoJson(
                    {"type": "FeatureCollection", "features": target_feats},
                    name=f"Target Corridor: {sim_corr}",
                    style_function=lambda feat: {"color": "#4f46e5", "weight": 5.5, "opacity": 0.95},
                    tooltip=f"TARGET INTERVENTION CORRIDOR: {sim_corr}",
                ).add_to(m_rip)

            # Plot impacted downstream neighbor links
            for _, nr in det_sub.iterrows():
                d_val = float(nr["delta_stress"])
                if is_relief:
                    c_dot = "#059669" if d_val <= -10 else ("#10b981" if d_val <= -5 else "#34d399")
                else:
                    c_dot = "#b91c1c" if d_val >= 10 else ("#ea580c" if d_val >= 5 else "#f59e0b")
                pop_html = (
                    f"<div style='font-family:sans-serif;font-size:13px;min-width:225px;'>"
                    f"<b>Cascading Impact ({int(nr['hop_distance'])}-Hop Neighbor)</b><br>"
                    f"<b>Affected Road:</b> {nr['affected_road']} ({nr['highway_class']})<br>"
                    f"<b>Baseline Stress:</b> {nr['base_stress']:.1f}<br>"
                    f"<b>Post-Scenario Stress:</b> {nr['new_stress']:.1f}<br>"
                    f"<b>GATv2 Stress Delta:</b> <b>{d_val:+.2f} pts</b>"
                    f"</div>"
                )
                folium.CircleMarker(
                    location=[float(nr["lat"]), float(nr["lon"])],
                    radius=float(np.clip(6 + abs(d_val) * 0.55, 6, 17)),
                    color="#0f172a", weight=1.5, fill=True, fill_color=c_dot, fill_opacity=0.85,
                    popup=folium.Popup(pop_html, max_width=290),
                ).add_to(m_rip)

            st_folium(m_rip, use_container_width=True, height=490, returned_objects=[], key="gat_ripple_map_v41")
            st.caption(
                f"Indigo lines = Target Corridor ({sim_corr}). Colored circles = top downstream 1-hop & 2-hop affected road segments "
                f"(size proportional to |Δ Stress|; Green = congestion relief, Red/Orange = congestion surge)."
            )

            # Cross-corridor ROI multiplier chart
            scen_all = rip_sum_df[rip_sum_df["Scenario"] == sim_scen].sort_values("Impacted_Neighbor_Segs", ascending=True)
            rc_ch1, rc_ch2 = st.columns(2)
            with rc_ch1:
                fig_reach = px.bar(
                    scen_all, x="Impacted_Neighbor_Segs", y="Target_Corridor", orientation="h",
                    color="Mean_1Hop_Delta",
                    color_continuous_scale="Tealgrn_r" if is_relief else "YlOrRd",
                    labels={"Impacted_Neighbor_Segs": "Neighboring Segments Impacted", "Target_Corridor": ""},
                    title=f"Network-Wide Ripple Reach Across Top 12 Corridors ({sim_scen})",
                )
                st.plotly_chart(fig_reach, use_container_width=True)
            with rc_ch2:
                fig_1h = px.bar(
                    scen_all.sort_values("Mean_1Hop_Delta", ascending=is_relief),
                    x="Mean_1Hop_Delta", y="Target_Corridor", orientation="h",
                    color_discrete_sequence=["#059669" if is_relief else "#dc2626"],
                    labels={"Mean_1Hop_Delta": "Mean 1-Hop Stress Change (pts)", "Target_Corridor": ""},
                    title="Mean Direct 1-Hop Spillover Intensity by Corridor",
                )
                st.plotly_chart(fig_1h, use_container_width=True)

            st.markdown(f"#### Top Downstream Roads Affected by {sim_corr} ({sim_scen})")
            st.dataframe(
                det_sub[["affected_road", "highway_class", "hop_distance", "base_stress", "new_stress", "delta_stress"]].rename(columns={
                    "affected_road": "Affected Neighbor Road", "highway_class": "OSM Class",
                    "hop_distance": "Graph Hops", "base_stress": "Baseline Stress",
                    "new_stress": "Simulated Stress", "delta_stress": "GATv2 Stress Delta",
                }),
                use_container_width=True, hide_index=True,
            )

    elif dl_view == "Zero-Incident Imputation & GNN Ablation":
        st.subheader("Semi-Supervised GATv2 Stress Imputation on Kolkata's 723 Zero-Incident Roads")
        st.caption(
            "6-model 5-fold CV ablation proves uniform graph convolutions (GCN 0.6356 R², GraphSAGE 0.6537 R²) over-smooth across unequal "
            "Kolkata junctions, whereas dynamic multi-head GATv2 reaches 0.7423 R² and 10.03 RMSE—beating every GNN and non-graph baseline."
        )

        if gat_unrec_df is not None:
            i1, i2, i3, i4 = st.columns(4)
            i1.metric("Zero-Incident Roads Inferred", f"{len(gat_unrec_df):,}", "100% network coverage")
            i2.metric("Hidden Critical Stress", f"{int((gat_unrec_df['gat_inferred_tier'] == 'Critical Stress').sum())}", "Satin Sen Sarani, Duttabad Rd", delta_color="inverse")
            i3.metric("Hidden High Stress", f"{int((gat_unrec_df['gat_inferred_tier'] == 'High Stress').sum())}", "Rash Behari Conn., EM Bypass", delta_color="inverse")
            i4.metric("GATv2 5-Fold CV R² / RMSE", "0.7423 / 10.03", "Beats GCN (+0.107) & RF")

        m_imp = make_basemap([22.560, 88.365], 11)
        rec_feats = [ft for ft in gat_geojson["features"] if not ft["properties"].get("was_unrecorded")]
        unrec_feats = [ft for ft in gat_geojson["features"] if ft["properties"].get("was_unrecorded")]

        if rec_feats:
            folium.GeoJson(
                {"type": "FeatureCollection", "features": rec_feats},
                name="Recorded Roads (Context)",
                style_function=lambda feat: {"color": "#94a3b8", "weight": 1.1, "opacity": 0.28},
            ).add_to(m_imp)

        tier_imp_styles = {
            "Critical Stress": ("#b91c1c", 4.6, 0.96),
            "High Stress": ("#ea580c", 3.6, 0.90),
            "Moderate Stress": ("#eab308", 2.5, 0.82),
            "Low Stress": ("#16a34a", 1.8, 0.72),
        }
        if unrec_feats:
            folium.GeoJson(
                {"type": "FeatureCollection", "features": unrec_feats},
                name="GATv2 Inferred Zero-Incident Roads",
                style_function=lambda feat: {
                    "color": tier_imp_styles.get(feat["properties"].get("gat_inferred_tier"), ("#16a34a", 2.0, 0.7))[0],
                    "weight": tier_imp_styles.get(feat["properties"].get("gat_inferred_tier"), ("#16a34a", 2.0, 0.7))[1],
                    "opacity": tier_imp_styles.get(feat["properties"].get("gat_inferred_tier"), ("#16a34a", 2.0, 0.7))[2],
                },
                tooltip=folium.GeoJsonTooltip(
                    fields=["road_name", "highway_class", "gat_predicted_stress", "gat_inferred_tier"],
                    aliases=["Unrecorded Road:", "OSM Class:", "GATv2 Predicted Stress:", "Inferred Risk Tier:"],
                ),
            ).add_to(m_imp)

        st_folium(m_imp, use_container_width=True, height=490, returned_objects=[], key="gat_imputation_map_v41")

        active_imp_df = gnn_imp_ablation_df if gnn_imp_ablation_df is not None else gat_imp_bench_df
        if active_imp_df is not None:
            st.markdown("#### Full 6-Model GNN & Tabular Stress Imputation Ablation (5-Fold CV, Zero Leakage)")
            ib1, ib2 = st.columns(2)
            with ib1:
                fig_r2 = px.bar(
                    active_imp_df.sort_values("CV_R2", ascending=True),
                    x="CV_R2", y="Model", orientation="h",
                    color="Category" if "Category" in active_imp_df.columns else "Model",
                    title="Imputation Explained Variance R² (Higher is Better)",
                )
                fig_r2.update_layout(yaxis_title="")
                st.plotly_chart(fig_r2, use_container_width=True)
            with ib2:
                fig_rmse = px.bar(
                    active_imp_df.sort_values("CV_RMSE_Stress", ascending=False),
                    x="CV_RMSE_Stress", y="Model", orientation="h",
                    color="Category" if "Category" in active_imp_df.columns else "Model",
                    title="Imputation RMSE on Held-Out Road Stress (Lower is Better)",
                )
                fig_rmse.update_layout(yaxis_title="")
                st.plotly_chart(fig_rmse, use_container_width=True)
            st.dataframe(active_imp_df, use_container_width=True, hide_index=True)

        if gat_unrec_df is not None:
            st.markdown("#### Top Hidden-Risk Zero-Incident Kolkata Roads Discovered by GATv2")
            named_unrec = gat_unrec_df[~gat_unrec_df["road_name"].str.startswith("Unnamed")].drop_duplicates(subset=["road_name"])
            st.dataframe(
                named_unrec.head(15)[["road_name", "highway_class", "gat_predicted_stress", "gat_inferred_tier", "degree"]].rename(columns={
                    "road_name": "Unrecorded Arterial Road", "highway_class": "OSM Class",
                    "gat_predicted_stress": "GATv2 Predicted Stress (0–100)",
                    "gat_inferred_tier": "Inferred Tier", "degree": "Connected Graph Degree",
                }),
                use_container_width=True, hide_index=True,
            )

    else:
        st.subheader("1. 5-Way Road-Graph Benchmark (GATv2-DEC vs. Classical Baselines incl. HAC)")
        if gat_graph_bench_df is not None:
            st.dataframe(
                gat_graph_bench_df.rename(columns={
                    "Noise_Pct": "Noise (%)", "Davies_Bouldin": "Davies-Bouldin",
                    "Graph_Modularity": "Graph Modularity", "Road_Edge_Continuity_Pct": "Edge Continuity (%)",
                    "Stress_Regime_R2": "Stress Regime R²",
                }),
                use_container_width=True, hide_index=True,
            )
            gb1, gb2 = st.columns(2)
            with gb1:
                fig_mod = px.bar(gat_graph_bench_df, x="Algorithm", y="Graph_Modularity", color="Algorithm", title="Road-Network Graph Modularity (Higher is Better)")
                fig_mod.update_layout(showlegend=False, xaxis_title="")
                st.plotly_chart(fig_mod, use_container_width=True)
            with gb2:
                fig_cont = px.bar(gat_graph_bench_df, x="Algorithm", y="Road_Edge_Continuity_Pct", color="Algorithm", title="Connected Junction Continuity % (Higher is Better)")
                fig_cont.update_layout(showlegend=False, xaxis_title="", yaxis_range=[55, 95])
                st.plotly_chart(fig_cont, use_container_width=True)

        if gat_dec_ablation_df is not None:
            st.markdown("---")
            st.subheader("2. Deep Clustering Component Ablation (Proving Attention + DEC Necessity)")
            st.caption(
                "Removing DEC KL-divergence fine-tuning collapses Silhouette from 0.6250 to 0.1255. Replacing GATv2 dynamic attention with uniform GCN "
                "reduces Silhouette by 19.1% (0.5054) and worsens Davies-Bouldin by 49.1% (0.7223 vs. 0.4844) due to spatial over-smoothing."
            )
            st.dataframe(gat_dec_ablation_df, use_container_width=True, hide_index=True)

            ab1, ab2 = st.columns(2)
            with ab1:
                fig_ab_sil = px.bar(
                    gat_dec_ablation_df, x="Model_Variant", y="Silhouette", color="Model_Variant",
                    title="Component Ablation: Latent Silhouette Score (Higher Better)",
                )
                fig_ab_sil.update_layout(showlegend=False, xaxis_title="")
                st.plotly_chart(fig_ab_sil, use_container_width=True)
            with ab2:
                fig_ab_dbi = px.bar(
                    gat_dec_ablation_df, x="Model_Variant", y="Davies_Bouldin", color="Model_Variant",
                    title="Component Ablation: Davies-Bouldin Index (Lower Better)",
                )
                fig_ab_dbi.update_layout(showlegend=False, xaxis_title="")
                st.plotly_chart(fig_ab_dbi, use_container_width=True)

        if gat_k_sweep_df is not None:
            st.markdown("---")
            st.subheader("3. Optimal Regime Count Audit (GATv2-DEC Sensitivity Across K = 4 to 8)")
            ks1, ks2 = st.columns([1.3, 1])
            with ks1:
                fig_k = go.Figure()
                fig_k.add_trace(go.Scatter(x=gat_k_sweep_df["K"], y=gat_k_sweep_df["Silhouette"], mode="lines+markers", name="Silhouette (Higher Better)", line=dict(color="#2563eb", width=3), marker=dict(size=9)))
                fig_k.add_trace(go.Scatter(x=gat_k_sweep_df["K"], y=gat_k_sweep_df["Davies_Bouldin"], mode="lines+markers", name="Davies-Bouldin (Lower Better)", line=dict(color="#dc2626", width=3), marker=dict(size=9)))
                fig_k.add_trace(go.Scatter(x=gat_k_sweep_df["K"], y=gat_k_sweep_df["Graph_Modularity"], mode="lines+markers", name="Graph Modularity", line=dict(color="#16a34a", width=2.5, dash="dot"), marker=dict(size=8)))
                fig_k.add_vline(x=6, line_dash="dash", line_color="#16a34a", line_width=2, annotation_text="Optimal K = 6")
                fig_k.update_layout(
                    title="GATv2-DEC Cluster Quality & Modularity Across Regime Count K",
                    xaxis_title="Number of Traffic Regimes (K)", yaxis_title="Metric Score",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                )
                st.plotly_chart(fig_k, use_container_width=True)
            with ks2:
                st.dataframe(gat_k_sweep_df, use_container_width=True, hide_index=True)

        if gat_emb_df is not None:
            st.markdown("---")
            st.subheader("4. Learned 16-D GATv2-DEC Road Embedding Space (2D PCA Projection)")
            fig_emb = px.scatter(
                gat_emb_df, x="emb_x", y="emb_y", color="gat_regime",
                hover_name="road_name", hover_data=["highway_class", "unified_stress", "was_unrecorded"],
                color_discrete_map=REGIME_COLORS, opacity=0.75,
                labels={"emb_x": "Latent Component 1 (PCA)", "emb_y": "Latent Component 2 (PCA)", "gat_regime": "GATv2-DEC Regime"},
                title="Separation of 3,379 Kolkata Road Segments in Learned GATv2-DEC Embedding Space",
            )
            st.plotly_chart(fig_emb, use_container_width=True)

# =====================================================================
# TAB 2: ARTERIAL ROAD STRESS & SPATIO-TEMPORAL MIGRATION (DAY 4)
# =====================================================================
with tab2:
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
        active_geo = stressed_geojson if stressed_geojson is not None else gat_geojson
        if active_geo is not None:
            tier_styles = {
                "Critical Stress": ("#b91c1c", 4.0, 0.92),
                "High Stress": ("#ea580c", 3.0, 0.84),
                "Moderate Stress": ("#eab308", 2.2, 0.78),
                "Low Stress": ("#16a34a", 1.5, 0.65),
                "No Recorded Incidents": ("#94a3b8", 1.0, 0.35),
            }
            visible_feats = [ft for ft in active_geo["features"] if ft["properties"].get("stress_tier") in stress_filter]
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
                    weight=2, dash_array="4, 4", opacity=0.85,
                ).add_to(m)

        st_folium(m, use_container_width=True, height=530, returned_objects=[], key="stress_road_map_v41")

        if road_stress_df is not None:
            st.markdown("#### Highest-Stress Named Kolkata Arterial Corridors")
            st.dataframe(
                road_stress_df.head(20).rename(columns={
                    "road_name": "Arterial Road Name", "highway_class": "OSM Class", "segments": "Scored Segments",
                    "max_stress": "Peak Segment Stress (0–100)", "avg_stress": "Mean Corridor Stress",
                    "peak_incidents_on_seg": "Max Incidents / Segment", "avg_red_cong_pct": "Avg Red Congestion (%)", "avg_risk": "Avg Risk Score",
                }),
                use_container_width=True, hide_index=True,
            )

    elif map_mode == "Spatio-Temporal Hotspot Migration (4 Time Windows)":
        st.subheader("Diurnal Hotspot Formation & Migration Across 4 Kolkata Time Windows")
        if st_hotspots_df is not None:
            w_order = ["Morning Rush (07:00-11:59)", "Midday Flow (12:00-16:59)", "Evening Rush (17:00-21:59)", "Late Night (22:00-06:59)"]
            w_colors = {w_order[0]: "#dc2626", w_order[1]: "#16a34a", w_order[2]: "#7c3aed", w_order[3]: "#0284c7"}
            c_st = st.columns(4)
            for col_obj, w_name in zip(c_st, w_order):
                sub_w = st_hotspots_df[st_hotspots_df["time_window"] == w_name]
                col_obj.metric(
                    w_name.split(" (")[0],
                    f"{len(sub_w)} hotspots",
                    f"{int(sub_w['incidents'].sum())} red inc | risk {sub_w['avg_risk'].mean():.3f}" if len(sub_w) else "0 red inc",
                )
            win_pick = st.selectbox("Select Time Window to Map", ["All 4 Diurnal Windows (Color-Coded)"] + w_order, index=0)
            st_sub = st_hotspots_df if win_pick.startswith("All 4") else st_hotspots_df[st_hotspots_df["time_window"] == win_pick]
            m_st = make_basemap([22.555, 88.360], 11)
            for _, row in st_sub.iterrows():
                col = w_colors.get(row["time_window"], "#2563eb")
                folium.CircleMarker(
                    location=[float(row["lat"]), float(row["lon"])],
                    radius=float(np.clip(7 + row["incidents"] * 0.9, 7, 19)),
                    color=col, weight=2, fill=True, fill_color=col, fill_opacity=0.72,
                    popup=f"<b>{row['time_window']}</b><br>{row['nearest_road']} ({row['areas']})<br>Red Inc: {int(row['incidents'])} | Risk: {row['avg_risk']:.3f}",
                ).add_to(m_st)
            st_folium(m_st, use_container_width=True, height=500, returned_objects=[], key="spatiotemporal_map_v41")
            st.dataframe(st_sub, use_container_width=True, hide_index=True)

    else:
        st.subheader("Side-by-Side Comparison: DBSCAN Corridor Hotspots vs. K-Means (k=6)")
        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("**Left: Metric DBSCAN (Corridor-Shaped, Noise Filtered — Silhouette 0.6423)**")
            m_l = make_basemap([22.555, 88.360], 11)
            add_dbscan_markers(m_l, filtered, cluster_col)
            st_folium(m_l, use_container_width=True, height=470, returned_objects=[], key="cmp_dbscan_v41")
        with c_right:
            st.markdown("**Right: K-Means (k=6 Forced Partitions, 0% Noise — Silhouette 0.3869)**")
            m_r = make_basemap([22.555, 88.360], 11)
            palette = ["#2563eb", "#16a34a", "#f59e0b", "#dc2626", "#7c3aed", "#0891b2"]
            for _, pt in filtered.sample(min(700, len(filtered)), random_state=42).iterrows():
                kid = int(pt["kmeans_all"]) % len(palette)
                folium.CircleMarker(
                    location=[float(pt["latitude"]), float(pt["longitude"])],
                    radius=3, color=palette[kid], fill=True, fill_opacity=0.65,
                ).add_to(m_r)
            st_folium(m_r, use_container_width=True, height=470, returned_objects=[], key="cmp_kmeans_v41")

# =====================================================================
# TAB 3: COMPLETE CLASSICAL POINT AUDIT (DBSCAN, HDBSCAN, K-MEANS, HAC)
# =====================================================================
with tab3:
    st.subheader("1. Complete 5-Algorithm Point-Clustering Baseline Audit (Includes HAC Ward & Average)")
    active_pt_bench = hac_point_bench_df if hac_point_bench_df is not None else bench3_df
    if active_pt_bench is not None:
        st.caption(
            "Direct empirical audit of classical Euclidean algorithms on Kolkata's incident coordinates (UTM Zone 45N). "
            "Because HAC (Ward & Average) assigns 0% noise, scattered suburban incidents degrade cluster separation compared to DBSCAN — "
            "motivating our shift to Topology-Aware Road-Graph Deep Learning (GATv2-DEC) on Tab 1."
        )
        st.dataframe(active_pt_bench, use_container_width=True, hide_index=True)

        b1, b2 = st.columns(2)
        with b1:
            st.plotly_chart(
                px.bar(active_pt_bench, x="Subset", y="Silhouette", color="Algorithm", barmode="group", title="Point-Level Silhouette Score (Higher is Better)"),
                use_container_width=True,
            )
        with b2:
            st.plotly_chart(
                px.bar(active_pt_bench, x="Subset", y="Davies_Bouldin", color="Algorithm", barmode="group", title="Point-Level Davies-Bouldin Index (Lower is Better)"),
                use_container_width=True,
            )

    if eps_sweep_df is not None and kdist_df is not None:
        st.markdown("---")
        st.subheader("2. DBSCAN Epsilon Sensitivity Sweep (500 m – 1,500 m) & k-Distance Elbow")
        p1, p2 = st.columns(2)
        with p1:
            fig_sw = go.Figure()
            fig_sw.add_trace(go.Scatter(x=eps_sweep_df["eps_m"], y=eps_sweep_df["silhouette"], mode="lines+markers", name="Silhouette", line=dict(color="#2563eb", width=3)))
            fig_sw.add_trace(go.Scatter(x=eps_sweep_df["eps_m"], y=eps_sweep_df["davies_bouldin"], mode="lines+markers", name="Davies-Bouldin", line=dict(color="#dc2626", width=3)))
            fig_sw.add_vline(x=900, line_dash="dash", line_color="#16a34a", annotation_text="Selected eps = 900 m")
            fig_sw.update_layout(title="Cluster Separation Across Epsilon", xaxis_title="Epsilon (m)", yaxis_title="Score")
            st.plotly_chart(fig_sw, use_container_width=True)
        with p2:
            fig_kd = px.line(kdist_df, x="point_rank", y="k7_distance_m", title="DBSCAN k-Distance Elbow Curve (k = 7)")
            fig_kd.add_hline(y=900, line_dash="dash", line_color="#16a34a", annotation_text="eps = 900 m")
            st.plotly_chart(fig_kd, use_container_width=True)
        st.dataframe(eps_sweep_df, use_container_width=True, hide_index=True)

# =====================================================================
# TAB 4: EXPLAINABLE ML TRAFFIC & RISK SIMULATOR
# =====================================================================
with tab4:
    st.subheader("Interactive Kolkata Traffic Congestion & Accident Risk Simulator (Random Forest)")
    cong_model, risk_model = train_traffic_predictors(df)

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
    loc_x, loc_y = float(loc_sub["x_m"].median()), float(loc_sub["y_m"].median())
    loc_dist, loc_art400 = float(loc_sub["dist_to_arterial_m"].median()), float(loc_sub["arterials_within_400m"].median())

    sim_24_df = pd.DataFrame([{
        "hour": h, "hour_sin": np.sin(2 * np.pi * h / 24.0), "hour_cos": np.cos(2 * np.pi * h / 24.0),
        "is_peak_hour": 1 if (8 <= h <= 11 or 17 <= h <= 20) else 0,
        "is_weekend": 1 if sim_day in ("Saturday", "Sunday") else 0,
        "is_festival": 1 if sim_fest == "Festival / Holiday" else 0,
        "x_m": loc_x, "y_m": loc_y, "dist_to_arterial_m": loc_dist, "arterials_within_400m": loc_art400,
        "day_of_week": sim_day, "weather": sim_weather, "road_type": sim_road, "visibility_str": sim_vis,
    } for h in range(24)])

    probs_cong_24 = cong_model.predict_proba(sim_24_df)[:, 1] * 100.0
    probs_risk_24 = risk_model.predict_proba(sim_24_df)[:, 1] * 100.0

    p_k1, p_k2, p_k3, p_k4 = st.columns(4)
    p_k1.metric("Predicted Red-Congestion Prob.", f"{probs_cong_24[sim_hour]:.1f}%")
    p_k2.metric("Predicted High-Risk Prob.", f"{probs_risk_24[sim_hour]:.1f}%")
    p_k3.metric("Median Dist. to Arterial", f"{loc_dist:.0f} m", f"{loc_art400:.0f} arterials <=400m")
    p_k4.metric("Peak Forecast Hour", f"{int(np.argmax(probs_cong_24)):02d}:00", f"{probs_cong_24.max():.1f}% max")

    fig_fc = go.Figure()
    fig_fc.add_trace(go.Scatter(x=list(range(24)), y=np.round(probs_cong_24, 1), mode="lines+markers", name="High Congestion Prob (%)", line=dict(color="#2563eb", width=3)))
    fig_fc.add_trace(go.Scatter(x=list(range(24)), y=np.round(probs_risk_24, 1), mode="lines+markers", name="High Accident Risk Prob (%)", line=dict(color="#dc2626", width=3)))
    fig_fc.add_vline(x=sim_hour, line_dash="dash", line_color="#16a34a", annotation_text=f"Selected {sim_hour:02d}:00")
    fig_fc.update_layout(title=f"24-Hour ML Forecast — {sim_loc} ({sim_day}, {sim_weather})", xaxis_title="Hour (0–23)", yaxis_title="Probability (%)", yaxis_range=[0, 100])
    st.plotly_chart(fig_fc, use_container_width=True)

    if ml_bench_df is not None:
        st.markdown("#### 5-Fold Cross-Validation Benchmark (Pre-Incident Features Only)")
        st.dataframe(ml_bench_df, use_container_width=True, hide_index=True)
    if ml_fi_df is not None:
        fi1, fi2 = st.columns(2)
        with fi1:
            sub_c = ml_fi_df[ml_fi_df["Target"] == "High Congestion (Red Tier)"].head(8).iloc[::-1]
            st.plotly_chart(px.bar(sub_c, x="Importance", y="Feature", orientation="h", color_discrete_sequence=["#2563eb"], title="Top Drivers of High Congestion (RF)"), use_container_width=True)
        with fi2:
            sub_r = ml_fi_df[ml_fi_df["Target"] == "High Accident Risk (Red Tier)"].head(8).iloc[::-1]
            st.plotly_chart(px.bar(sub_r, x="Importance", y="Feature", orientation="h", color_discrete_sequence=["#dc2626"], title="Top Drivers of High Risk (RF)"), use_container_width=True)

# =====================================================================
# TAB 5: CORRIDOR PRIORITY SCORECARD, POLAR CLOCK & FESTIVALS
# =====================================================================
with tab5:
    st.subheader("1. Corridor Priority Scorecard (CPI Ranking & Engineering Interventions)")
    if scorecard_df is not None:
        tier_colors = {"Tier 1: Critical": "#dc2626", "Tier 2: Peak Control": "#f59e0b", "Tier 3: Monitor": "#2563eb"}
        sc1, sc2 = st.columns(2)
        with sc1:
            st.plotly_chart(
                px.scatter(
                    scorecard_df, x="incidents", y="avg_risk", size="peak_pct", color="priority_tier",
                    hover_name="corridor_label", color_discrete_map=tier_colors,
                    title="Hotspot Risk vs. Volume Quadrant (Bubble = Peak %)",
                ),
                use_container_width=True,
            )
        with sc2:
            st.plotly_chart(
                px.bar(
                    scorecard_df.head(15).iloc[::-1], x="priority_score", y="corridor_label", color="priority_tier",
                    orientation="h", color_discrete_map=tier_colors, title="Top 15 Priority Corridors (CPI 0–100)",
                ),
                use_container_width=True,
            )
        st.dataframe(
            scorecard_df[["priority_rank", "priority_tier", "priority_score", "corridor_label", "incidents", "peak_pct", "avg_risk", "recommended_intervention"]],
            use_container_width=True, hide_index=True,
        )

    st.markdown("---")
    st.subheader("2. 24-Hour Polar Traffic Clock, Weather & Kolkata Festival Calendar")
    if not filtered.empty:
        hourly = filtered.groupby("hour").agg(
            Total_Incidents=("risk_score", "count"),
            Red_Tier_Count=(tier_col, lambda s: (s == "Red").sum()),
            Avg_Risk=("risk_score", "mean"),
        ).reset_index()
        hourly["Hour_Label"] = hourly["hour"].apply(lambda h: f"{int(h):02d}:00")

        t1, t2 = st.columns([1.2, 1])
        with t1:
            hm_m = hourly.melt(id_vars="hour", value_vars=["Total_Incidents", "Red_Tier_Count"], var_name="Metric", value_name="Count")
            st.plotly_chart(
                px.bar(hm_m, x="hour", y="Count", color="Metric", barmode="group",
                       color_discrete_map={"Total_Incidents": "#2563eb", "Red_Tier_Count": "#dc2626"},
                       title="Hourly Volume vs. Red Tier Count"),
                use_container_width=True,
            )
        with t2:
            st.plotly_chart(
                px.bar_polar(hourly, r="Red_Tier_Count", theta="Hour_Label", color="Avg_Risk",
                             color_continuous_scale="YlOrRd", start_angle=90, direction="clockwise",
                             title="24-Hour Polar Traffic Clock"),
                use_container_width=True,
            )

        fest_only = df[df["is_festival"] == 1]
        if not fest_only.empty:
            f_counts = fest_only.groupby("festival_name").agg(Incidents=("risk_score", "count"), Avg_Risk=("risk_score", "mean")).sort_values("Incidents", ascending=False).reset_index()
            st.plotly_chart(px.bar(f_counts, x="festival_name", y="Incidents", color="Avg_Risk", color_continuous_scale="YlOrRd", title="Major Kolkata Festival Impact (2022–2025)"), use_container_width=True)

# =====================================================================
# TAB 6: WEBEL MORE VALIDATION, SIGNAL OPTIMIZER & DATA EXPORT
# =====================================================================
with tab6:
    st.subheader("Micro-Level Ground-Truth Validation & Webster Signal Optimizer: Webel More")
    if sig_df is not None and gps_runs_df is not None:
        v1, v2, v3, v4 = st.columns(4)
        v1.metric("Evening Peak Discharge", "9.06 veh/cycle", "+81.2% vs Midday (5.00)")
        v2.metric("Evening Peak Red Wait", "88.0 s", "+56.6% vs Midday (56.2 s)", delta_color="inverse")
        v3.metric("Evening Peak GPS Speed", "15.86 km/h", "-8.9% vs Midday (17.40 km/h)", delta_color="inverse")
        v4.metric("Max Single GPS Stall", "111.0 s", "+59.0 s vs Midday (52.0 s)", delta_color="inverse")

        delta_g = st.slider("Proposed Evening Peak Green-Phase Extension (seconds)", min_value=0, max_value=20, value=10, step=1)
        C_obs, g_obs = 125.8, 37.8
        q_obs, s_sat = 9.06 / C_obs, 9.06 / (g_obs * 0.85)

        def webster_delay(dg):
            gn = g_obs + dg
            lam = gn / C_obs
            x_val = min(0.96, q_obs / (s_sat * lam))
            d_u = (0.5 * C_obs * (1 - lam) ** 2) / (1 - min(1.0, x_val) * lam)
            d_o = (x_val ** 2) / (2 * q_obs * max(0.04, 1 - x_val))
            return gn, C_obs - gn, x_val, round(0.9 * (d_u + d_o), 1)

        _, _, _, base_d = webster_delay(0)
        g_n, r_n, x_n, d_n = webster_delay(delta_g)
        o1, o2, o3, o4 = st.columns(4)
        o1.metric("Adjusted Split", f"{g_n:.1f}s G / {r_n:.1f}s R", f"+{delta_g}s green")
        o2.metric("Saturation (X)", f"{x_n:.3f}", f"{x_n - 0.850:+.3f}", delta_color="inverse")
        o3.metric("Est. Avg Delay", f"{d_n:.1f} s/veh", f"{d_n - base_d:+.1f} s", delta_color="inverse")
        o4.metric("Delay Reduction", f"{(base_d - d_n)/base_d*100:.1f}%", "Webster Model")

        if sig_opt_df is not None:
            fig_opt = px.line(sig_opt_df, x="Green_s", y="Est_Avg_Delay_s", markers=True, text="Delay_Reduction_Pct",
                              title="Webel More Evening Peak Delay Curve Under Green-Split Reallocation")
            fig_opt.update_traces(line=dict(color="#2563eb", width=3), texttemplate="-%{text}%", textposition="top right")
            fig_opt.add_vline(x=g_n, line_dash="dash", line_color="#16a34a", annotation_text=f"Selected: {g_n:.1f}s")
            st.plotly_chart(fig_opt, use_container_width=True)

        if gps_tracks_df is not None:
            st.markdown("#### Interactive Webel More Speed-Colored GPS Trajectory Map")
            ds_select = st.selectbox("Select Leader–Follower Experiment Pair", ["All 6 Paired Runs (ds 1 to ds 6)"] + [f"Pair ds {i}" for i in sorted(gps_tracks_df["ds_id"].unique())])
            tr_sub = gps_tracks_df[gps_tracks_df["ds_id"] == int(ds_select.split()[-1])] if ds_select.startswith("Pair ds ") else gps_tracks_df
            wm_map = make_basemap([22.5718, 88.4266], 14)
            folium.Marker(location=[22.5718, 88.4266], popup="Webel More Intersection", icon=folium.Icon(color="red", icon="flag")).add_to(wm_map)
            stride = max(1, len(tr_sub) // 900)
            for _, pt in tr_sub.iloc[::stride].iterrows():
                spd = float(pt["speed_kmh"])
                c = "#dc2626" if spd < 10.0 else ("#f59e0b" if spd < 25.0 else "#16a34a")
                folium.CircleMarker(location=[float(pt["lat"]), float(pt["lon"])], radius=3, color=c, fill=True, fill_color=c, fill_opacity=0.8).add_to(wm_map)
            st_folium(wm_map, use_container_width=True, height=430, returned_objects=[], key="webel_gps_map_v41")

        st.markdown("---")
        st.download_button(
            label="Download Currently Filtered Kolkata Dataset (CSV)",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="kolkata_traffic_filtered.csv",
            mime="text/csv",
        )
