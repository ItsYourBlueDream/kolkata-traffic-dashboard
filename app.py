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

st.set_page_config(
    page_title="Kolkata Urban Traffic Patterns & Hotspot Dashboard",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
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

# Locality / Area Search (built-in type-to-search in Streamlit selectbox)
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
    help="Type any Kolkata locality (e.g., Baghajatin, Behala, Santoshpur, Esplanade) to focus and zoom.",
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
selected_weather = st.sidebar.multiselect(
    "Weather Condition",
    weather_opts,
    default=weather_opts,
)

road_opts = sorted(df["road_type"].dropna().unique().tolist())
selected_roads = st.sidebar.multiselect(
    "Road Type",
    road_opts,
    default=road_opts,
)

st.sidebar.markdown("---")
st.sidebar.subheader("Map Overlay Layers")
show_dbscan = st.sidebar.checkbox("Show DBSCAN Hotspot Zones", value=True)
show_heatmap = st.sidebar.checkbox("Show Density Heatmap", value=True)
show_arterials = st.sidebar.checkbox(
    "Show OSM Arterial Roads (Geofabrik)",
    value=False,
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
# HEADER & LIVE KPI STRIP
# ---------------------------------------------------------------------
st.title("Kolkata Urban Traffic Patterns & Hotspot Dashboard")
st.caption(
    "Geospatial Analysis, Hotspot Detection (DBSCAN vs. K-Means), Geofabrik OSM Arterial Snapping, "
    "and Webel More Ground-Truth Validation | Winter Internship Project (v2)"
)

k1, k2, k3, k4, k5 = st.columns(5)
n_filt = len(filtered)
red_share = (filtered[tier_col] == "Red").mean() * 100 if n_filt else 0.0
yel_share = (filtered[tier_col] == "Yellow").mean() * 100 if n_filt else 0.0
avg_risk = filtered["risk_score"].mean() if n_filt else 0.0
active_clusters = int(filtered.loc[filtered[cluster_col] >= 0, cluster_col].nunique()) if n_filt else 0

k1.metric("Filtered Records", f"{n_filt:,}")
k2.metric("Red Tier Share", f"{red_share:.1f}%")
k3.metric("Yellow Tier Share", f"{yel_share:.1f}%")
k4.metric("Avg Risk Score", f"{avg_risk:.3f}")
k5.metric("Active DBSCAN Hotspots", f"{active_clusters}")

# ---------------------------------------------------------------------
# FIVE-TAB LAYOUT
# ---------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Interactive Geospatial Map",
    "DBSCAN vs. K-Means Benchmark",
    "Temporal, Weather & Festivals",
    "Webel More Validation",
    "Dataset & Validation Notes",
])

# =====================================================================
# TAB 1: INTERACTIVE GEOSPATIAL MAP + OSM ARTERIAL SNAPPING
# =====================================================================
with tab1:
    st.subheader(f"Kolkata Spatial Hotspots — {view_mode}")

    if filtered.empty:
        st.warning("No records match the current filter combination. Widen one or more sidebar filters.")
    else:
        if selected_locality not in ("All Kolkata (City-Wide)", "All Named Localities Only"):
            map_center = [float(filtered["latitude"].mean()), float(filtered["longitude"].mean())]
            zoom_start = 13
        else:
            map_center = [22.555, 88.360]
            zoom_start = 11

        m = folium.Map(location=map_center, zoom_start=zoom_start, tiles="OpenStreetMap")

        # Optional Geofabrik OSM Arterial Network Layer
        if show_arterials and arterials_geojson is not None:
            class_colors = {
                "motorway": "#7c3aed",
                "trunk": "#9333ea",
                "primary": "#1d4ed8",
                "secondary": "#475569",
            }
            class_weights = {
                "motorway": 2.8,
                "trunk": 2.4,
                "primary": 1.9,
                "secondary": 1.2,
            }
            folium.GeoJson(
                arterials_geojson,
                name="OSM Arterial Network (Geofabrik)",
                style_function=lambda feat: {
                    "color": class_colors.get(feat["properties"].get("highway_class"), "#64748b"),
                    "weight": class_weights.get(feat["properties"].get("highway_class"), 1.2),
                    "opacity": 0.65,
                },
                tooltip=folium.GeoJsonTooltip(
                    fields=["road_name", "highway_class"],
                    aliases=["Arterial Road:", "OSM Class:"],
                ),
            ).add_to(m)

        # Density Heatmap Layer
        if show_heatmap:
            heat_pts = filtered[["latitude", "longitude"]].dropna().values.tolist()
            if heat_pts:
                HeatMap(heat_pts, radius=16, blur=20, min_opacity=0.35).add_to(m)

        # DBSCAN Hotspot Circles (enriched with snapped OSM arterial road info)
        if show_dbscan:
            valid_c = filtered[filtered[cluster_col] >= 0]
            if not valid_c.empty:
                grp = valid_c.groupby(cluster_col).agg(
                    count=("latitude", "count"),
                    lat=("latitude", "mean"),
                    lon=("longitude", "mean"),
                    avg_risk=("risk_score", "mean"),
                    peak_pct=("is_peak_hour", lambda s: s.mean() * 100.0),
                    areas=("area", lambda s: ", ".join([a for a in s.unique() if a != "Kolkata (General)"][:3]) or "Kolkata Urban"),
                ).reset_index()

                for _, r in grp.iterrows():
                    cid = int(r[cluster_col])
                    risk = float(r["avg_risk"])
                    if risk >= 0.55:
                        color = "#dc2626"
                    elif risk >= 0.40:
                        color = "#f59e0b"
                    else:
                        color = "#16a34a"

                    snap_info = snapped_lookup.get(cid) if is_congestion_view else None
                    road_line = ""
                    if snap_info:
                        road_line = (
                            f"<br><b>Snapped Arterial:</b> {snap_info['snapped_road']} "
                            f"({snap_info['highway_class']}, {snap_info['snap_dist_m']} m)"
                        )

                    popup_html = (
                        f"<div style='font-family:sans-serif;font-size:13px;min-width:210px;'>"
                        f"<b>DBSCAN Hotspot #{cid}</b><br>"
                        f"<b>Area:</b> {r['areas']}{road_line}<br>"
                        f"<b>Filtered Incidents:</b> {int(r['count'])}<br>"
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
                        fill_opacity=0.68,
                        popup=folium.Popup(popup_html, max_width=290),
                    ).add_to(m)

        # Optional Snapped Arterial Centerline Connectors (Day 3 Geofabrik Layer)
        if show_snapped and snapped_df is not None and is_congestion_view:
            active_ids = set(filtered.loc[filtered["dbscan_congestion_red"] >= 0, "dbscan_congestion_red"].unique())
            snap_sub = snapped_df[snapped_df["cluster_id"].isin(active_ids)]
            for _, sr in snap_sub.iterrows():
                folium.PolyLine(
                    locations=[[sr["orig_lat"], sr["orig_lon"]], [sr["snapped_lat"], sr["snapped_lon"]]],
                    color="#111827",
                    weight=2,
                    dash_array="4, 4",
                    opacity=0.85,
                ).add_to(m)
                folium.CircleMarker(
                    location=[sr["snapped_lat"], sr["snapped_lon"]],
                    radius=4.5,
                    color="#111827",
                    fill=True,
                    fill_color="#38bdf8",
                    fill_opacity=0.95,
                    popup=f"Snapped to {sr['snapped_road']} ({sr['snap_dist_m']} m from Cluster #{int(sr['cluster_id'])})",
                ).add_to(m)

        # Optional K-Means Centroids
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
                    popup=f"K-Means Zone #{int(kr['kmeans_all'])} | Records: {int(kr['count'])} | Avg Risk: {kr['avg_risk']:.3f}",
                ).add_to(m)

        st_folium(m, use_container_width=True, height=540, returned_objects=[])
        st.caption(
            "Severity color key for DBSCAN circles: Green (Avg Risk < 0.40), Yellow/Orange (0.40–0.55), Red (>= 0.55). "
            "Enable 'Show OSM Arterial Roads' or 'Show Snapped Road Centerlines' in the sidebar to inspect Geofabrik road alignment."
        )

        # Snapped Hotspots Table below Map
        if snapped_df is not None:
            st.markdown("#### Top Detected DBSCAN Hotspots & Geofabrik Arterial Road Alignment (UTM Zone 45N)")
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
# TAB 2: DBSCAN VS. K-MEANS BENCHMARK
# =====================================================================
with tab2:
    st.subheader("Quantitative Clustering Comparison (Kolkata UTM Zone 45N)")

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

# =====================================================================
# TAB 3: TEMPORAL, WEATHER & FESTIVAL ANALYSIS
# =====================================================================
with tab3:
    st.subheader("Hourly, Weather, Risk Heatmap & Festival Breakdown")

    if filtered.empty:
        st.warning("No filtered records available for temporal analysis.")
    else:
        # 1. Hourly Volume vs. Red Tier Count
        hourly = filtered.groupby("hour").agg(
            Total_Incidents=("risk_score", "count"),
            Red_Tier_Count=(tier_col, lambda s: (s == "Red").sum()),
        ).reset_index()
        hourly_m = hourly.melt(id_vars="hour", var_name="Metric", value_name="Count")
        fig_hr = px.bar(
            hourly_m, x="hour", y="Count", color="Metric", barmode="group",
            color_discrete_map={"Total_Incidents": "#2563eb", "Red_Tier_Count": "#dc2626"},
            labels={"hour": "Hour of Day (0-23)"},
            title=f"Hourly Volume vs. Red Tier Count ({view_mode})",
        )
        st.plotly_chart(fig_hr, use_container_width=True)

        # 2. Weather Breakdown + Day vs. Hour Risk Heatmap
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

        # 3. Kolkata Festival Calendar Impact (Full City Context)
        st.markdown("---")
        st.markdown("#### Kolkata Festival Calendar Impact (2022–2025 City-Wide Reference)")
        f_col1, f_col2 = st.columns([1, 1.4])
        with f_col1:
            fest_comp = df.groupby("is_festival").agg(
                Incidents=("risk_score", "count"),
                Red_Congestion_Pct=("congestion_tier", lambda s: round((s == "Red").mean() * 100, 1)),
                Red_Risk_Pct=("risk_tier", lambda s: round((s == "Red").mean() * 100, 1)),
                Avg_Risk=("risk_score", lambda s: round(s.mean(), 3)),
            ).reset_index()
            fest_comp["Calendar_Type"] = fest_comp["is_festival"].map({0: "Regular Day", 1: "Festival / Holiday"})
            st.dataframe(
                fest_comp[["Calendar_Type", "Incidents", "Red_Congestion_Pct", "Red_Risk_Pct", "Avg_Risk"]],
                use_container_width=True,
                hide_index=True,
            )
        with f_col2:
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

# =====================================================================
# TAB 4: WEBEL MORE GROUND-TRUTH VALIDATION (SIGNALS + 12 GPS LOGS)
# =====================================================================
with tab4:
    st.subheader("Micro-Level Ground-Truth Validation: Webel More, Salt Lake Sector V (Zenodo 11191588)")

    if sig_df is None or gps_runs_df is None:
        st.info("Upload `webel_signal_cycles.csv`, `webel_gps_summary.csv`, `webel_gps_pairs_summary.csv`, and `webel_gps_tracks_sampled.csv` to the repository to enable this tab.")
    else:
        # Headline Ground-Truth KPIs
        v1, v2, v3, v4 = st.columns(4)
        v1.metric("Evening Peak Discharge", "9.06 veh/cycle", "+81.2% vs Midday (5.00)")
        v2.metric("Evening Peak Red Wait", "88.0 s", "+56.6% vs Midday (56.2 s)", delta_color="inverse")
        v3.metric("Evening Peak GPS Speed", "15.86 km/h", "-8.9% vs Midday (17.40 km/h)")
        v4.metric("Max Single GPS Stall", "111.0 s", "+59.0 s vs Midday (52.0 s)", delta_color="inverse")

        st.markdown("#### 1. Intersection Signal-Timing & Discharge Cycles (11 CSVs, 123 Green & 123 Red Phases)")
        sig_agg = sig_df.groupby(["period", "phase"]).agg(
            Cycles=("duration_sec", "count"),
            Avg_Duration_s=("duration_sec", lambda s: round(s.mean(), 1)),
            Max_Duration_s=("duration_sec", lambda s: round(s.max(), 1)),
            Avg_Vehicles=("veh_count", lambda s: round(s.mean(), 2)),
            Avg_Headway_s=("headway_sec", lambda s: round(s.mean(), 2)),
        ).reset_index()
        sig_agg["Phase_Label"] = sig_agg["phase"].map({"g": "Green (g)", "r": "Red (r)"})

        s1, s2 = st.columns([1.2, 1])
        with s1:
            fig_sig = px.bar(
                sig_agg, x="period", y="Avg_Duration_s", color="Phase_Label", barmode="group",
                color_discrete_map={"Green (g)": "#16a34a", "Red (r)": "#dc2626"},
                labels={"period": "Observed Period", "Avg_Duration_s": "Avg Phase Duration (s)"},
                title="Webel More Average Green vs. Red Phase Duration",
            )
            st.plotly_chart(fig_sig, use_container_width=True)
        with s2:
            st.dataframe(
                sig_agg[["period", "Phase_Label", "Cycles", "Avg_Duration_s", "Max_Duration_s", "Avg_Vehicles", "Avg_Headway_s"]],
                use_container_width=True,
                hide_index=True,
            )

        st.markdown("---")
        st.markdown("#### 2. Leader–Follower GPS Trajectories, Speed Drops & Queue Spacing (12 Logs, 18,317 Points)")

        g1, g2 = st.columns([1.15, 1])
        with g1:
            gps_plot = gps_runs_df.copy()
            gps_plot["Track"] = "ds" + gps_plot["ds_id"].astype(str) + "-" + gps_plot["role"]
            fig_crawl = px.bar(
                gps_plot, x="Track", y=["stop_pct", "crawl_pct"], barmode="group",
                labels={"value": "Share of Trip Time (%)", "variable": "Congestion Metric"},
                title="Stop (<3.6 km/h) vs. Crawl (<10 km/h) Time Share Across All 12 GPS Runs",
            )
            st.plotly_chart(fig_crawl, use_container_width=True)
        with g2:
            if gps_pairs_df is not None:
                st.markdown("**Synchronized Leader–Follower Separation & Queue Spacing**")
                st.dataframe(
                    gps_pairs_df.rename(columns={
                        "ds_id": "Pair",
                        "period": "Period",
                        "sync_secs": "Synced (s)",
                        "median_sep_m": "Median Gap (m)",
                        "queued_median_sep_m": "Queued Gap (m)",
                        "free_median_sep_m": "Free-Flow Gap (m)",
                        "avg_pair_speed_kmh": "Avg Speed (km/h)",
                    })[["Pair", "Period", "Synced (s)", "Median Gap (m)", "Queued Gap (m)", "Avg Speed (km/h)"]],
                    use_container_width=True,
                    hide_index=True,
                )

        # Interactive Webel More GPS Trajectory Speed Map
        if gps_tracks_df is not None:
            st.markdown("#### 3. Interactive Webel More Speed-Colored GPS Trajectory Map")
            ds_select = st.selectbox(
                "Select Leader–Follower Experiment Pair to Plot",
                ["All 6 Paired Runs (ds 1 to ds 6)"] + [f"Pair ds {i}" for i in sorted(gps_tracks_df["ds_id"].unique())],
                index=0,
            )
            if ds_select.startswith("Pair ds "):
                chosen_id = int(ds_select.split()[-1])
                tr_sub = gps_tracks_df[gps_tracks_df["ds_id"] == chosen_id]
            else:
                tr_sub = gps_tracks_df

            wm_map = folium.Map(location=[22.5718, 88.4266], zoom_start=14, tiles="OpenStreetMap")
            folium.Marker(
                location=[22.5718, 88.4266],
                popup="Webel More Intersection (Salt Lake Sector V)",
                icon=folium.Icon(color="red", icon="flag"),
            ).add_to(wm_map)

            # Plot sampled GPS speed markers (red <10 km/h crawl, orange 10-25, green >25)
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
                    fill_opacity=0.75,
                    popup=f"ds {int(pt['ds_id'])} {pt['role']} | {spd:.1f} km/h | {pt['period']}",
                ).add_to(wm_map)

            st_folium(wm_map, use_container_width=True, height=440, returned_objects=[])
            st.caption(
                "GPS speed color key: Red (< 10 km/h stop-and-go crawl), Orange (10–25 km/h moderate urban flow), "
                "Green (> 25 km/h free flow). All timestamps converted from UTC to IST (+05:30)."
            )

# =====================================================================
# TAB 5: DATASET & VALIDATION NOTES
# =====================================================================
with tab5:
    st.subheader("Open-Source Data Sources & Scope Notes")
    st.markdown(
        """
- **Primary Dataset 1 (Kaggle):** Indian Road Accident Dataset (2022–2025) — Kolkata subset (`2,559` records)
- **Primary Dataset 2 (Kaggle):** West Bengal Accident Dataset — Kolkata district subset (`466` deduplicated records with `95` local area labels)
- **Arterial Road Network:** Geofabrik Eastern Zone OpenStreetMap Shapefile (`88,504` Kolkata road segments; `3,673` motorway/trunk/primary/secondary arterials projected to UTM Zone 45N)
- **Micro-Level Validation Reference:** Kolkata (Webel More) Car Trajectory & Traffic Count Dataset (Zenodo Record `11191588` — `11` signal-timing CSVs and `12` leader–follower 1 Hz GPS logs)
- **Analytical Separation:** Traffic congestion density tiers and accident risk score tiers are evaluated as separate analytical metrics.
        """
    )

    csv_bytes = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Currently Filtered Kolkata Data (CSV)",
        data=csv_bytes,
        file_name="kolkata_traffic_filtered.csv",
        mime="text/csv",
    )

    st.dataframe(filtered.head(100), use_container_width=True)
