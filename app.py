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
import pydeck as pdk

st.set_page_config(
    page_title="Kolkata Urban Traffic Patterns & Hotspot Dashboard (v3)",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------
# CUSTOM VISUAL STYLING (ADAPTS CLEANLY TO LIGHT & DARK MODE)
# ---------------------------------------------------------------------
st.markdown(
    """
    <style>
    .hero-banner {
        padding: 1.1rem 1.4rem;
        border-radius: 12px;
        background: linear-gradient(135deg, rgba(37, 99, 235, 0.14), rgba(220, 38, 38, 0.08));
        border-left: 5px solid #2563eb;
        margin-bottom: 1rem;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
        line-height: 1.25;
    }
    .hero-sub {
        font-size: 0.92rem;
        opacity: 0.85;
        margin: 0;
    }
    div[data-testid="stMetric"] {
        background: rgba(148, 163, 184, 0.10);
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-top: 3px solid #2563eb;
        padding: 0.75rem 0.95rem;
        border-radius: 10px;
    }
    .tier-badge {
        display: inline-block;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        margin-right: 0.4rem;
    }
    .t1 { background: rgba(220, 38, 38, 0.15); color: #dc2626; border: 1px solid rgba(220, 38, 38, 0.35); }
    .t2 { background: rgba(245, 158, 11, 0.15); color: #d97706; border: 1px solid rgba(245, 158, 11, 0.35); }
    .t3 { background: rgba(22, 163, 74, 0.15); color: #15803d; border: 1px solid rgba(22, 163, 74, 0.35); }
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
    return df

@st.cache_data
def load_optional_csv(path):
    return pd.read_csv(path) if os.path.exists(path) else None

@st.cache_data
def load_arterials_geojson(path="kolkata_osm_arterials.geojson"):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

df = load_main_data()
snapped_df = load_optional_csv("kolkata_osm_snapped_hotspots.csv")
arterials_geojson = load_arterials_geojson()
sig_df = load_optional_csv("webel_signal_cycles.csv")
gps_runs_df = load_optional_csv("webel_gps_summary.csv")
gps_pairs_df = load_optional_csv("webel_gps_pairs_summary.csv")
gps_tracks_df = load_optional_csv("webel_gps_tracks_sampled.csv")
kdist_df = load_optional_csv("dbscan_kdist_curve.csv")
eps_sweep_df = load_optional_csv("dbscan_eps_sensitivity.csv")
scorecard_df = load_optional_csv("kolkata_corridor_scorecard.csv")

if scorecard_df is not None:
    scorecard_df = scorecard_df.copy()
    scorecard_df["corridor_label"] = scorecard_df.apply(
        lambda r: f"{r['snapped_road']} ({r['areas']})"
        if str(r["snapped_road"]).startswith("Unnamed")
        else str(r["snapped_road"]),
        axis=1,
    )

snapped_lookup = {}
if snapped_df is not None:
    snapped_lookup = snapped_df.set_index("cluster_id").to_dict(orient="index")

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
    "Map Basemap Style",
    [
        "OpenStreetMap (Street Detail)",
        "Esri Clean Light Gray (GIS)",
        "Esri High-Contrast Dark Gray",
        "Esri Satellite Imagery",
    ],
    index=0,
)
pydeck_style = (
    "https://tiles.openfreemap.org/styles/liberty"
    if basemap_choice in ("OpenStreetMap (Street Detail)", "Esri Satellite Imagery")
    else "https://tiles.openfreemap.org/styles/positron"
)

def make_basemap(location, zoom_start):
    if basemap_choice == "OpenStreetMap (Street Detail)":
        return folium.Map(location=location, zoom_start=zoom_start, tiles="OpenStreetMap")
    if basemap_choice == "Esri Clean Light Gray (GIS)":
        fmap = folium.Map(
            location=location,
            zoom_start=zoom_start,
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
            attr="Tiles &copy; Esri — Esri, DeLorme, NAVTEQ",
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

named_areas = (
    df.loc[df["area"] != "Kolkata (General)", "area"]
    .value_counts()
    .index.tolist()
)
locality_options = ["All Kolkata (City-Wide)", "All Named Localities Only"] + named_areas
selected_locality = st.sidebar.selectbox(
    "Locality / Area Search",
    locality_options,
    index=0,
    help="Type any Kolkata locality (e.g., Baghajatin, Behala, Ballygunge, Santoshpur) to zoom in.",
)

time_window = st.sidebar.selectbox(
    "Time Window",
    ["All Hours", "Peak Hours Only", "Off-Peak Hours Only"],
    index=0,
)

day_type = st.sidebar.selectbox(
    "Day Type",
    ["All Days", "Weekday (Mon-Fri)", "Weekend (Sat-Sun)"],
    index=0,
)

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
st.sidebar.subheader("2D Map Overlay Layers")
show_dbscan = st.sidebar.checkbox("Show DBSCAN Hotspot Zones", value=True)
show_heatmap = st.sidebar.checkbox("Show Density Heatmap", value=True)
show_arterials = st.sidebar.checkbox(
    "Show OSM Arterial Roads (Geofabrik)",
    value=True,
    disabled=(arterials_geojson is None),
)
show_snapped = st.sidebar.checkbox(
    "Show Snapped Road Centerlines",
    value=False,
    disabled=(snapped_df is None),
)
show_kmeans = st.sidebar.checkbox("Show K-Means Centroids (k=6)", value=False)

# ---------------------------------------------------------------------
# APPLY FILTERS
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
# HERO HEADER & LIVE KPI STRIP
# ---------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-title">Kolkata Urban Traffic Patterns & Hotspot Dashboard</div>
        <p class="hero-sub">
            DBSCAN Hotspot Detection & Sensitivity Audit · 3D Geospatial Exploration · Geofabrik OSM Arterial Snapping ·
            Corridor Priority Scorecard · Webel More Ground-Truth Validation (v3)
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
# HELPER: BUILD FOLIUM CORRIDOR MAP
# ---------------------------------------------------------------------
def add_arterials_layer(fmap):
    if arterials_geojson is None:
        return
    class_colors = {
        "motorway": "#7c3aed",
        "trunk": "#9333ea",
        "primary": "#1d4ed8",
        "secondary": "#64748b",
    }
    class_weights = {"motorway": 2.8, "trunk": 2.4, "primary": 1.8, "secondary": 1.1}
    folium.GeoJson(
        arterials_geojson,
        name="OSM Arterial Network (Geofabrik)",
        style_function=lambda feat: {
            "color": class_colors.get(feat["properties"].get("highway_class"), "#64748b"),
            "weight": class_weights.get(feat["properties"].get("highway_class"), 1.1),
            "opacity": 0.62,
        },
        tooltip=folium.GeoJsonTooltip(
            fields=["road_name", "highway_class"],
            aliases=["Arterial Road:", "OSM Class:"],
        ),
    ).add_to(fmap)

def add_dbscan_markers(fmap, data_df, c_col, include_snap=True):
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
        snap_info = snapped_lookup.get(cid) if (include_snap and c_col == "dbscan_congestion_red") else None
        road_line = ""
        if snap_info:
            road_line = (
                f"<br><b>Snapped Arterial:</b> {snap_info['snapped_road']} "
                f"({snap_info['highway_class']}, {snap_info['snap_dist_m']} m)"
            )
        popup_html = (
            f"<div style='font-family:sans-serif;font-size:13px;min-width:220px;'>"
            f"<b>DBSCAN Hotspot #{cid}</b><br>"
            f"<b>Area:</b> {r['areas']}{road_line}<br>"
            f"<b>Incidents:</b> {int(r['count'])}<br>"
            f"<b>Avg Risk Score:</b> {risk:.3f}<br>"
            f"<b>Peak-Hour Share:</b> {r['peak_pct']:.1f}%"
            f"</div>"
        )
        radius = float(np.clip(7 + r["count"] * 0.45, 7, 22))
        folium.CircleMarker(
            location=[float(r["lat"]), float(r["lon"])],
            radius=radius,
            color="#991b1b" if risk >= 0.55 else color,
            weight=2,
            fill=True,
            fill_color=color,
            fill_opacity=0.72,
            popup=folium.Popup(popup_html, max_width=300),
        ).add_to(fmap)

# ---------------------------------------------------------------------
# SIX-TAB ARCHITECTURE (DAY 4 — DASHBOARD v3)
# ---------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Interactive & 3D Maps",
    "DBSCAN Audit & Benchmark",
    "Corridor Priority Scorecard",
    "Temporal, Polar Clock & Festivals",
    "Webel More Validation",
    "Dataset & Export",
])

# =====================================================================
# TAB 1: 2D CORRIDOR MAP, 3D PYDECK VIEW & SIDE-BY-SIDE COMPARISON
# =====================================================================
with tab1:
    map_mode = st.radio(
        "Spatial Visualization Mode",
        [
            "2D Corridor & Arterial Map",
            "3D Extruded Hotspot & Density Map",
            "Side-by-Side Visual Comparison",
        ],
        horizontal=True,
    )

    if filtered.empty:
        st.warning("No records match the current filter combination. Widen one or more sidebar filters.")
    elif map_mode == "2D Corridor & Arterial Map":
        st.subheader(f"Kolkata Spatial Hotspots — {view_mode}")
        if selected_locality not in ("All Kolkata (City-Wide)", "All Named Localities Only"):
            map_center = [float(filtered["latitude"].mean()), float(filtered["longitude"].mean())]
            zoom_start = 13
        else:
            map_center = [22.555, 88.360]
            zoom_start = 11

        m = make_basemap(location=map_center, zoom_start=zoom_start)
        if show_arterials:
            add_arterials_layer(m)
        if show_heatmap:
            heat_pts = filtered[["latitude", "longitude"]].dropna().values.tolist()
            if heat_pts:
                HeatMap(heat_pts, radius=16, blur=20, min_opacity=0.35).add_to(m)
        if show_dbscan:
            add_dbscan_markers(m, filtered, cluster_col, include_snap=True)
        if show_snapped and snapped_df is not None and is_congestion_view:
            active_ids = set(filtered.loc[filtered["dbscan_congestion_red"] >= 0, "dbscan_congestion_red"].unique())
            snap_sub = snapped_df[snapped_df["cluster_id"].isin(active_ids)]
            for _, sr in snap_sub.iterrows():
                folium.PolyLine(
                    locations=[[sr["orig_lat"], sr["orig_lon"]], [sr["snapped_lat"], sr["snapped_lon"]]],
                    color="#0f172a" if "Dark" not in basemap_choice else "#f8fafc",
                    weight=2,
                    dash_array="4, 4",
                    opacity=0.85,
                ).add_to(m)
                snap_html = (
                    f"<div style='font-family:sans-serif;font-size:13px;min-width:200px;'>"
                    f"<b>Snapped to {sr['snapped_road']}</b><br>"
                    f"Distance: {sr['snap_dist_m']} m from Cluster #{int(sr['cluster_id'])}<br>"
                    f"OSM Class: {sr['highway_class']}"
                    f"</div>"
                )
                folium.CircleMarker(
                    location=[sr["snapped_lat"], sr["snapped_lon"]],
                    radius=4.5,
                    color="#0f172a",
                    fill=True,
                    fill_color="#38bdf8",
                    fill_opacity=0.95,
                    popup=folium.Popup(snap_html, max_width=270),
                ).add_to(m)
        if show_kmeans and "kmeans_all" in filtered.columns:
            km = filtered.groupby("kmeans_all").agg(
                count=("latitude", "count"),
                lat=("latitude", "mean"),
                lon=("longitude", "mean"),
                avg_risk=("risk_score", "mean"),
            ).reset_index()
            for _, kr in km.iterrows():
                folium.Marker(
                    location=[float(kr["lat"]), float(kr["lon"])],
                    icon=folium.Icon(color="blue", icon="info-sign"),
                    popup=folium.Popup(
                        f"<div style='min-width:170px;'><b>K-Means Zone #{int(kr['kmeans_all'])}</b><br>"
                        f"Records: {int(kr['count'])}<br>Avg Risk: {kr['avg_risk']:.3f}</div>",
                        max_width=240,
                    ),
                ).add_to(m)

        st_folium(m, use_container_width=True, height=540, returned_objects=[], key="main_2d_map")
        st.caption(
            "DBSCAN circle risk key: Green (< 0.40), Amber (0.40–0.55), Red (>= 0.55). "
            "Switch basemaps in the sidebar (OpenStreetMap / Esri Light Gray / Dark Gray / Satellite) for crisp road contrast."
        )

    elif map_mode == "3D Extruded Hotspot & Density Map":
        st.subheader("3D Interactive Kolkata Traffic Density & Hotspot Elevation Map")
        d3_choice = st.radio(
            "3D Layer Type",
            ["3D Incident Density Hexbins", "3D DBSCAN Hotspot Risk Columns"],
            horizontal=True,
        )
        view_state = pdk.ViewState(
            latitude=float(filtered["latitude"].mean()),
            longitude=float(filtered["longitude"].mean()),
            zoom=11.3,
            pitch=48,
            bearing=-18,
        )

        if d3_choice == "3D Incident Density Hexbins":
            hex_df = filtered[["longitude", "latitude", "risk_score"]].dropna()
            layer = pdk.Layer(
                "HexagonLayer",
                data=hex_df,
                get_position="[longitude, latitude]",
                radius=380,
                elevation_scale=28,
                elevation_range=[0, 2600],
                extruded=True,
                pickable=True,
                coverage=0.88,
                color_range=[
                    [34, 197, 94, 190],
                    [132, 204, 22, 200],
                    [234, 179, 8, 210],
                    [249, 115, 22, 225],
                    [220, 38, 38, 240],
                    [153, 27, 27, 255],
                ],
            )
            tooltip = {"html": "<b>3D Grid Cell</b><br/>Incidents in cell: {elevationValue}", "style": {"color": "white"}}
        else:
            if scorecard_df is not None:
                col_df = scorecard_df.copy()
                col_df["r_col"] = np.where(col_df["priority_tier"].str.startswith("Tier 1"), 220, np.where(col_df["priority_tier"].str.startswith("Tier 2"), 245, 37))
                col_df["g_col"] = np.where(col_df["priority_tier"].str.startswith("Tier 1"), 38, np.where(col_df["priority_tier"].str.startswith("Tier 2"), 158, 99))
                col_df["b_col"] = np.where(col_df["priority_tier"].str.startswith("Tier 1"), 38, np.where(col_df["priority_tier"].str.startswith("Tier 2"), 11, 235))
                col_df["elev_val"] = col_df["priority_score"] * 45.0
                layer = pdk.Layer(
                    "ColumnLayer",
                    data=col_df,
                    get_position="[orig_lon, orig_lat]",
                    get_elevation="elev_val",
                    elevation_scale=1,
                    radius=260,
                    get_fill_color="[r_col, g_col, b_col, 225]",
                    pickable=True,
                    auto_highlight=True,
                )
                tooltip = {
                    "html": "<b>#{priority_rank} {corridor_label}</b><br/>Tier: {priority_tier}<br/>CPI Score: {priority_score}<br/>Incidents: {incidents} | Peak: {peak_pct}% | Risk: {avg_risk}",
                    "style": {"color": "white"},
                }
            else:
                st.info("Upload `kolkata_corridor_scorecard.csv` to view 3D Priority Columns.")
                layer, tooltip = None, None

        if layer is not None:
            deck = pdk.Deck(
                layers=[layer],
                initial_view_state=view_state,
                map_provider=None,
                map_style=pydeck_style,
                tooltip=tooltip,
            )
            st.pydeck_chart(deck, use_container_width=True)
            st.caption(
                "Hold right-click (or Ctrl + drag) to tilt and rotate the 3D map. Column heights represent incident concentration "
                "(Hexbins) or Composite Priority Index (Hotspot Columns: Red = Tier 1 Critical, Amber = Tier 2, Blue = Tier 3)."
            )

    else:
        st.subheader("Side-by-Side Spatial Comparison")
        cmp_type = st.radio(
            "Comparison Pair",
            ["DBSCAN Corridor Hotspots vs. K-Means Zones (k=6)", "Peak Hours vs. Off-Peak Hours"],
            horizontal=True,
        )
        c_left, c_right = st.columns(2)

        if cmp_type.startswith("DBSCAN"):
            with c_left:
                st.markdown("**Left: DBSCAN Hotspots (Corridor-Shaped, Noise Filtered)**")
                m_l = make_basemap(location=[22.555, 88.360], zoom_start=11)
                add_arterials_layer(m_l)
                add_dbscan_markers(m_l, filtered, cluster_col, include_snap=True)
                st_folium(m_l, use_container_width=True, height=460, returned_objects=[], key="cmp_dbscan")
            with c_right:
                st.markdown("**Right: K-Means (k=6 Forced Circular Partitions, 0% Noise)**")
                m_r = make_basemap(location=[22.555, 88.360], zoom_start=11)
                palette = ["#2563eb", "#16a34a", "#f59e0b", "#dc2626", "#7c3aed", "#0891b2"]
                sample_km = filtered.sample(min(700, len(filtered)), random_state=42)
                for _, pt in sample_km.iterrows():
                    kid = int(pt["kmeans_all"]) % len(palette)
                    folium.CircleMarker(
                        location=[float(pt["latitude"]), float(pt["longitude"])],
                        radius=3,
                        color=palette[kid],
                        fill=True,
                        fill_opacity=0.6,
                    ).add_to(m_r)
                km_c = filtered.groupby("kmeans_all").agg(lat=("latitude", "mean"), lon=("longitude", "mean"), count=("latitude", "count")).reset_index()
                for _, kr in km_c.iterrows():
                    folium.Marker(
                        location=[float(kr["lat"]), float(kr["lon"])],
                        icon=folium.Icon(color="darkblue", icon="flag"),
                        popup=f"K-Means Zone #{int(kr['kmeans_all'])} ({int(kr['count'])} pts)",
                    ).add_to(m_r)
                st_folium(m_r, use_container_width=True, height=460, returned_objects=[], key="cmp_kmeans")
        else:
            peak_df = filtered[filtered["is_peak_hour"] == 1]
            off_df = filtered[filtered["is_peak_hour"] == 0]
            with c_left:
                st.markdown(f"**Left: Peak Hours ({len(peak_df):,} records | Red: {(peak_df[tier_col]=='Red').mean()*100 if len(peak_df) else 0:.1f}%)**")
                m_p = make_basemap(location=[22.555, 88.360], zoom_start=11)
                if not peak_df.empty:
                    HeatMap(peak_df[["latitude", "longitude"]].dropna().values.tolist(), radius=16, blur=20, min_opacity=0.35).add_to(m_p)
                    add_dbscan_markers(m_p, peak_df, cluster_col, include_snap=True)
                st_folium(m_p, use_container_width=True, height=460, returned_objects=[], key="cmp_peak")
            with c_right:
                st.markdown(f"**Right: Off-Peak Hours ({len(off_df):,} records | Red: {(off_df[tier_col]=='Red').mean()*100 if len(off_df) else 0:.1f}%)**")
                m_o = make_basemap(location=[22.555, 88.360], zoom_start=11)
                if not off_df.empty:
                    HeatMap(off_df[["latitude", "longitude"]].dropna().values.tolist(), radius=16, blur=20, min_opacity=0.35).add_to(m_o)
                    add_dbscan_markers(m_o, off_df, cluster_col, include_snap=True)
                st_folium(m_o, use_container_width=True, height=460, returned_objects=[], key="cmp_offpeak")

    # Snapped Hotspots Alignment Summary below Tab 1 map
    if snapped_df is not None:
        st.markdown("---")
        st.markdown("#### Geofabrik Arterial Road Alignment Summary (All 26 High-Congestion DBSCAN Hotspots)")
        c_m1, c_m2, c_m3 = st.columns(3)
        c_m1.metric("Median Distance to Arterial", f"{snapped_df['snap_dist_m'].median():.1f} m")
        c_m2.metric("Hotspots Within 500 m", f"{int((snapped_df['snap_dist_m'] <= 500).sum())} / {len(snapped_df)} ({(snapped_df['snap_dist_m'] <= 500).mean()*100:.1f}%)")
        c_m3.metric("Hotspots Within 1,000 m", f"{int((snapped_df['snap_dist_m'] <= 1000).sum())} / {len(snapped_df)} ({(snapped_df['snap_dist_m'] <= 1000).mean()*100:.1f}%)")

        st.dataframe(
            snapped_df[[
                "cluster_id", "incidents", "peak_pct", "avg_risk",
                "snapped_road", "highway_class", "snap_dist_m", "arterials_within_500m", "areas"
            ]].rename(columns={
                "cluster_id": "Cluster",
                "incidents": "Incidents",
                "peak_pct": "Peak %",
                "avg_risk": "Avg Risk",
                "snapped_road": "Snapped OSM Arterial",
                "highway_class": "Class",
                "snap_dist_m": "Snap Dist (m)",
                "arterials_within_500m": "Arterials <=500m",
                "areas": "Local Area Tags",
            }),
            use_container_width=True,
            hide_index=True,
        )

# =====================================================================
# TAB 2: DBSCAN PARAMETER AUDIT & K-MEANS BENCHMARK
# =====================================================================
with tab2:
    st.subheader("1. DBSCAN vs. K-Means Quantitative Benchmark (UTM Zone 45N)")

    bench_df = pd.DataFrame([
        {"Subset": "All Incidents (n=3,025)", "Algorithm": "DBSCAN (eps=950m, ms=15)", "Clusters": 21, "Noise_Pct": 68.8, "Silhouette": 0.3998, "Davies_Bouldin": 0.6002},
        {"Subset": "All Incidents (n=3,025)", "Algorithm": "K-Means (k=6)", "Clusters": 6, "Noise_Pct": 0.0, "Silhouette": 0.3763, "Davies_Bouldin": 0.7947},
        {"Subset": "High-Congestion Red Tier (n=1,063)", "Algorithm": "DBSCAN (eps=900m, ms=7)", "Clusters": 26, "Noise_Pct": 73.7, "Silhouette": 0.6423, "Davies_Bouldin": 0.4392},
        {"Subset": "High-Congestion Red Tier (n=1,063)", "Algorithm": "K-Means (k=6)", "Clusters": 6, "Noise_Pct": 0.0, "Silhouette": 0.3869, "Davies_Bouldin": 0.7693},
        {"Subset": "High-Risk Red Tier (n=357)", "Algorithm": "DBSCAN (eps=1300m, ms=6)", "Clusters": 13, "Noise_Pct": 71.7, "Silhouette": 0.5663, "Davies_Bouldin": 0.5332},
        {"Subset": "High-Risk Red Tier (n=357)", "Algorithm": "K-Means (k=6)", "Clusters": 6, "Noise_Pct": 0.0, "Silhouette": 0.3834, "Davies_Bouldin": 0.7801},
    ])
    st.dataframe(bench_df, use_container_width=True, hide_index=True)

    b1, b2 = st.columns(2)
    with b1:
        fig_sil = px.bar(
            bench_df, x="Subset", y="Silhouette", color="Algorithm", barmode="group",
            title="Silhouette Score (Higher is Better)",
        )
        st.plotly_chart(fig_sil, use_container_width=True)
    with b2:
        fig_dbi = px.bar(
            bench_df, x="Subset", y="Davies_Bouldin", color="Algorithm", barmode="group",
            title="Davies-Bouldin Index (Lower is Better)",
        )
        st.plotly_chart(fig_dbi, use_container_width=True)

    if eps_sweep_df is not None and kdist_df is not None:
        st.markdown("---")
        st.subheader("2. DBSCAN Parameter Justification: Epsilon Sensitivity Sweep & k-Distance Elbow")
        st.caption(
            "Evaluating eps from 500 m to 1,500 m (min_samples = 7) on the High-Congestion Red Tier confirms eps = 900 m "
            "as the optimal balance: Davies-Bouldin improves to 0.4392 across 26 corridors, while eps >= 1,000 m causes "
            "rapid Silhouette decay and negative scores at 1,400–1,500 m due to corridor over-merging."
        )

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

        st.markdown("**Full Epsilon Sensitivity Audit Table (High-Congestion Red Tier, n = 1,063)**")
        st.dataframe(
            eps_sweep_df.rename(columns={
                "eps_m": "Epsilon (m)",
                "min_samples": "Min Samples",
                "clusters_found": "Clusters Found",
                "clustered_points": "Clustered Points",
                "noise_pct": "Noise (%)",
                "silhouette": "Silhouette Score",
                "davies_bouldin": "Davies-Bouldin Index",
                "selected": "Selected Config",
            }),
            use_container_width=True,
            hide_index=True,
        )

# =====================================================================
# TAB 3: CORRIDOR PRIORITY SCORECARD & INTERVENTION PLAN
# =====================================================================
with tab3:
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

        st.caption(
            "Composite Priority Index (CPI, 0–100) weights Incident Volume (35%), Average Risk Score (30%), "
            "Peak-Hour Share (20%), and Arterial Road Proximity (15%) across all 26 snapped DBSCAN hotspots."
        )

        tier_colors = {
            "Tier 1: Critical": "#dc2626",
            "Tier 2: Peak Control": "#f59e0b",
            "Tier 3: Monitor": "#2563eb",
        }

        sc1, sc2 = st.columns(2)
        with sc1:
            fig_bub = px.scatter(
                scorecard_df,
                x="incidents",
                y="avg_risk",
                size="peak_pct",
                color="priority_tier",
                hover_name="corridor_label",
                hover_data=["priority_score", "snap_dist_m", "recommended_intervention"],
                color_discrete_map=tier_colors,
                labels={"incidents": "High-Congestion Incidents", "avg_risk": "Average Risk Score", "priority_tier": "Priority Tier"},
                title="Hotspot Risk vs. Volume Quadrant (Bubble Size = Peak-Hour %)",
            )
            st.plotly_chart(fig_bub, use_container_width=True)

        with sc2:
            top15 = scorecard_df.head(15).iloc[::-1]
            fig_rank = px.bar(
                top15,
                x="priority_score",
                y="corridor_label",
                color="priority_tier",
                orientation="h",
                color_discrete_map=tier_colors,
                labels={"priority_score": "Composite Priority Index (0–100)", "corridor_label": "Snapped Arterial Corridor"},
                title="Top 15 Priority Kolkata Corridors (CPI Ranking)",
            )
            fig_rank.update_layout(yaxis_title="")
            st.plotly_chart(fig_rank, use_container_width=True)

        st.markdown("#### Actionable Corridor Intervention Matrix")
        tier_filter = st.multiselect(
            "Filter by Priority Tier",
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
                "priority_rank": "Rank",
                "priority_tier": "Priority Tier",
                "priority_score": "CPI Score",
                "corridor_label": "Corridor / Local Area",
                "highway_class": "Class",
                "incidents": "Incidents",
                "peak_pct": "Peak %",
                "avg_risk": "Avg Risk",
                "snap_dist_m": "Snap (m)",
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
# TAB 4: TEMPORAL, 24-HOUR POLAR CLOCK, WEATHER & FESTIVALS
# =====================================================================
with tab4:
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
                hourly,
                r="Red_Tier_Count",
                theta="Hour_Label",
                color="Avg_Risk",
                color_continuous_scale="YlOrRd",
                start_angle=90,
                direction="clockwise",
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
                piv,
                color_continuous_scale="RdYlGn_r",
                aspect="auto",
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

        # Full-width Festival Comparison Table (zero clipped columns)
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
# TAB 5: WEBEL MORE GROUND-TRUTH VALIDATION (FULL-WIDTH CLEAN TABLES)
# =====================================================================
with tab5:
    st.subheader("Micro-Level Ground-Truth Validation: Webel More, Salt Lake Sector V (Zenodo 11191588)")

    if sig_df is None or gps_runs_df is None:
        st.info("Upload Webel More validation CSVs to enable this tab.")
    else:
        v1, v2, v3, v4 = st.columns(4)
        v1.metric("Evening Peak Discharge", "9.06 veh/cycle", "+81.2% vs Midday (5.00)")
        v2.metric("Evening Peak Red Wait", "88.0 s", "+56.6% vs Midday (56.2 s)", delta_color="inverse")
        v3.metric("Evening Peak GPS Speed", "15.86 km/h", "-8.9% vs Midday (17.40 km/h)", delta_color="inverse")
        v4.metric("Max Single GPS Stall", "111.0 s", "+59.0 s vs Midday (52.0 s)", delta_color="inverse")

        st.markdown("#### 1. Intersection Signal-Timing & Discharge Cycles (11 CSVs, 123 Green & 123 Red Phases)")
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
            title="Webel More Average Green vs. Red Phase Duration",
        )
        st.plotly_chart(fig_sig, use_container_width=True)

        # Full-width Signal Table (all columns clearly visible)
        st.dataframe(
            sig_agg[["period", "Phase", "Cycles", "Avg_Duration_s", "Max_Duration_s", "Avg_Vehicles", "Avg_Headway_s"]].rename(
                columns={
                    "period": "Observed Period",
                    "Avg_Duration_s": "Avg Duration (s)",
                    "Max_Duration_s": "Max Duration (s)",
                    "Avg_Vehicles": "Avg Vehicles / Cycle",
                    "Avg_Headway_s": "Avg Headway Delay (s)",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("---")
        st.markdown("#### 2. Leader–Follower GPS Trajectories, Speed Drops & Queue Spacing (12 Logs, 18,317 Points)")
        gps_plot = gps_runs_df.copy()
        gps_plot["Track"] = "ds" + gps_plot["ds_id"].astype(str) + "-" + gps_plot["role"]
        fig_crawl = px.bar(
            gps_plot, x="Track", y=["stop_pct", "crawl_pct"], barmode="group",
            labels={"value": "Share of Trip Time (%)", "variable": "Congestion Metric"},
            title="Stop (<3.6 km/h) vs. Crawl (<10 km/h) Time Share Across All 12 GPS Runs",
        )
        st.plotly_chart(fig_crawl, use_container_width=True)

        if gps_pairs_df is not None:
            st.markdown("**Synchronized Leader–Follower Separation & Queue Spacing (Full Table)**")
            st.dataframe(
                gps_pairs_df.rename(columns={
                    "ds_id": "Pair",
                    "period": "Observed Period",
                    "sync_secs": "Synced Seconds",
                    "median_sep_m": "Median Gap (m)",
                    "queued_median_sep_m": "Queued Gap (m)",
                    "free_median_sep_m": "Free-Flow Gap (m)",
                    "avg_pair_speed_kmh": "Avg Pair Speed (km/h)",
                }),
                use_container_width=True,
                hide_index=True,
            )

        if gps_tracks_df is not None:
            st.markdown("#### 3. Interactive Webel More Speed-Colored GPS Trajectory Map")
            ds_select = st.selectbox(
                "Select Leader–Follower Experiment Pair to Plot",
                ["All 6 Paired Runs (ds 1 to ds 6)"] + [f"Pair ds {i}" for i in sorted(gps_tracks_df["ds_id"].unique())],
                index=0,
            )
            tr_sub = gps_tracks_df[gps_tracks_df["ds_id"] == int(ds_select.split()[-1])] if ds_select.startswith("Pair ds ") else gps_tracks_df

            wm_map = make_basemap(location=[22.5718, 88.4266], zoom_start=14)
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
                    radius=3,
                    color=c,
                    fill=True,
                    fill_color=c,
                    fill_opacity=0.8,
                    popup=f"ds {int(pt['ds_id'])} {pt['role']} | {spd:.1f} km/h | {pt['period']}",
                ).add_to(wm_map)

            st_folium(wm_map, use_container_width=True, height=450, returned_objects=[], key="webel_gps_map")
            st.caption(
                "GPS speed color key: Red (< 10 km/h stop-and-go crawl), Amber (10–25 km/h moderate urban flow), "
                "Green (> 25 km/h free flow). All timestamps converted from UTC to IST (+05:30)."
            )

# =====================================================================
# TAB 6: DATASET & EXPORT
# =====================================================================
with tab6:
    st.subheader("Open-Source Data Sources, Methodology & Filtered Export")
    st.markdown(
        """
- **Primary Dataset 1 (Kaggle):** Indian Road Accident Dataset (2022–2025) — Kolkata subset (`2,559` records)
- **Primary Dataset 2 (Kaggle):** West Bengal Accident Dataset — Kolkata district subset (`466` deduplicated records with `95` local area labels)
- **Arterial Road Network:** Geofabrik Eastern Zone OpenStreetMap Shapefile (`88,504` Kolkata road segments; `3,673` motorway/trunk/primary/secondary arterials projected to UTM Zone 45N)
- **Hotspot Detection & Audit:** Metric DBSCAN (`EPSG:32645`) verified via 500–1,500 m epsilon sensitivity sweep and `k=7` k-distance elbow curve, benchmarked against K-Means (`k=6`)
- **Corridor Priority Index (CPI):** Weighted 0–100 index combining Incident Volume (35%), Average Risk Score (30%), Peak-Hour Share (20%), and Arterial Proximity (15%)
- **Micro-Level Validation Reference:** Kolkata (Webel More) Car Trajectory & Traffic Count Dataset (Zenodo Record `11191588` — `11` signal-timing CSVs and `12` leader–follower 1 Hz GPS logs)
        """
    )

    st.download_button(
        label="Download Currently Filtered Kolkata Data (CSV)",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="kolkata_traffic_filtered.csv",
        mime="text/csv",
    )

    st.dataframe(filtered.head(100), use_container_width=True, hide_index=True)
