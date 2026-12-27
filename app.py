import streamlit as st
import pandas as pd
import numpy as np
import folium
from folium.plugins import HeatMap
from streamlit_folium import st_folium
import plotly.express as px

st.set_page_config(
    page_title="Kolkata Urban Traffic Geospatial Dashboard",
    layout="wide"
)

@st.cache_data
def load_data():
    df = pd.read_csv("kolkata_clustered.csv")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df

df = load_data()

# --- Header ---
st.title("Kolkata Urban Traffic Patterns & Hotspot Dashboard")
st.caption(
    "Geospatial Analysis, Hotspot Detection (DBSCAN vs. K-Means), and Temporal Severity Visualization "
    "Using Open-Source Data | Winter Internship Project"
)

# --- Sidebar Filters ---
st.sidebar.header("Dashboard Controls")

metric_mode = st.sidebar.radio(
    "Analytical View (Kept Distinct)",
    ["Traffic Congestion (Density Tier)", "Accident Risk (Risk Score Tier)"]
)

time_filter = st.sidebar.selectbox(
    "Time Window", ["All Hours", "Peak Hours Only", "Off-Peak Hours Only"]
)
day_filter = st.sidebar.selectbox(
    "Day Type", ["All Days", "Weekday (Mon-Fri)", "Weekend (Sat-Sun)"]
)
weather_opts = sorted(df["weather"].dropna().unique().tolist())
selected_weather = st.sidebar.multiselect("Weather Condition", weather_opts, default=weather_opts)

road_opts = sorted(df["road_type"].dropna().unique().tolist())
selected_roads = st.sidebar.multiselect("Road Type", road_opts, default=road_opts)

st.sidebar.markdown("---")
st.sidebar.subheader("Map Overlay Layers")
show_dbscan = st.sidebar.checkbox("Show DBSCAN Hotspot Zones", value=True)
show_heatmap = st.sidebar.checkbox("Show Density Heatmap", value=True)
show_kmeans = st.sidebar.checkbox("Show K-Means Centroids (k=6)", value=False)

# --- Apply Filters ---
filtered = df[
    df["weather"].isin(selected_weather) &
    df["road_type"].isin(selected_roads)
].copy()

if time_filter == "Peak Hours Only":
    filtered = filtered[filtered["is_peak_hour"] == 1]
elif time_filter == "Off-Peak Hours Only":
    filtered = filtered[filtered["is_peak_hour"] == 0]

if day_filter == "Weekday (Mon-Fri)":
    filtered = filtered[filtered["is_weekend"] == 0]
elif day_filter == "Weekend (Sat-Sun)":
    filtered = filtered[filtered["is_weekend"] == 1]

if filtered.empty:
    st.warning("No records match the current filter selection. Please widen your sidebar filters.")
    st.stop()

is_congestion = metric_mode.startswith("Traffic Congestion")
tier_col = "congestion_tier" if is_congestion else "risk_tier"
cluster_col = "dbscan_congestion_red" if is_congestion else "dbscan_risk_red"

# --- KPI Row ---
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Filtered Records", f"{len(filtered):,}")
c2.metric("Red Tier Share", f"{(filtered[tier_col] == 'Red').mean() * 100:.1f}%")
c3.metric("Yellow Tier Share", f"{(filtered[tier_col] == 'Yellow').mean() * 100:.1f}%")
c4.metric("Avg Risk Score", f"{filtered['risk_score'].mean():.3f}")
active_clusters = filtered.loc[filtered[cluster_col] >= 0, cluster_col].nunique()
c5.metric("Active DBSCAN Hotspots", f"{active_clusters}")

# --- Main Tabs ---
tab_map, tab_bench, tab_temp, tab_data = st.tabs([
    "Interactive Geospatial Map",
    "DBSCAN vs. K-Means Benchmark",
    "Temporal & Weather Analysis",
    "Dataset & Validation Notes"
])

# ================= TAB 1: FOLIUM MAP =================
with tab_map:
    st.subheader(f"Kolkata Spatial Hotspots — {metric_mode}")
    m = folium.Map(location=[22.54, 88.36], zoom_start=11, tiles="OpenStreetMap")

    if show_heatmap:
        HeatMap(filtered[["latitude", "longitude"]].values.tolist(), radius=12, blur=15).add_to(m)

    if show_dbscan:
        valid_db = filtered[filtered[cluster_col] >= 0]
        for cid, grp in valid_db.groupby(cluster_col):
            avg_r = grp["risk_score"].mean()
            color = "#d62728" if avg_r >= 0.55 else ("#f39c12" if avg_r >= 0.40 else "#2ca02c")
            named = [a for a in grp["area"].unique() if a != "Kolkata (General)"][:3]
            area_label = ", ".join(named) if named else "Kolkata Corridor"
            popup_html = (
                f"<b>DBSCAN Hotspot #{int(cid)}</b><br>"
                f"Area: {area_label}<br>"
                f"Filtered Incidents: {len(grp)}<br>"
                f"Avg Risk Score: {avg_r:.3f}<br>"
                f"Peak-Hour Share: {grp['is_peak_hour'].mean()*100:.1f}%"
            )
            folium.CircleMarker(
                location=[grp["latitude"].mean(), grp["longitude"].mean()],
                radius=max(7, min(22, len(grp) * 0.75)),
                color=color,
                fill=True,
                fill_color=color,
                fill_opacity=0.65,
                popup=folium.Popup(popup_html, max_width=260)
            ).add_to(m)

    if show_kmeans:
        for cid, grp in filtered.groupby("kmeans_all"):
            folium.Marker(
                location=[grp["latitude"].mean(), grp["longitude"].mean()],
                icon=folium.Icon(color="darkblue", icon="info-sign"),
                popup=f"K-Means Zone #{int(cid)} | Records: {len(grp)} | Avg Risk: {grp['risk_score'].mean():.3f}"
            ).add_to(m)

    st_folium(m, width=None, height=540, returned_objects=[])
    st.caption("Severity color key for DBSCAN circles: Green (Avg Risk < 0.40), Yellow/Orange (0.40–0.55), Red (>= 0.55).")

    valid_db = filtered[filtered[cluster_col] >= 0]
    if not valid_db.empty:
        st.markdown("**Top Detected DBSCAN Hotspots (Current Filter)**")
        top_tbl = valid_db.groupby(cluster_col).agg(
            Incidents=("latitude", "count"),
            Center_Lat=("latitude", "mean"),
            Center_Lon=("longitude", "mean"),
            Avg_Risk=("risk_score", "mean"),
            Peak_Hour_Pct=("is_peak_hour", lambda s: round(s.mean() * 100, 1)),
            Key_Areas=("area", lambda s: ", ".join([a for a in s.unique() if a != "Kolkata (General)"][:3]) or "General Kolkata")
        ).sort_values("Incidents", ascending=False).head(10).round(4)
        st.dataframe(top_tbl, use_container_width=True)

# ================= TAB 2: CLUSTERING BENCHMARK =================
with tab_bench:
    st.subheader("Quantitative Clustering Comparison (Kolkata UTM Zone 45N)")
    bench_df = pd.DataFrame([
        {"Subset": "All Incidents (n=3,025)", "Algorithm": "DBSCAN (eps=950m, ms=15)", "Clusters": 21, "Silhouette": 0.3998, "Davies_Bouldin": 0.6002},
        {"Subset": "All Incidents (n=3,025)", "Algorithm": "K-Means (k=6)", "Clusters": 6, "Silhouette": 0.3763, "Davies_Bouldin": 0.7947},
        {"Subset": "High-Congestion Red Tier (n=1,063)", "Algorithm": "DBSCAN (eps=900m, ms=7)", "Clusters": 26, "Silhouette": 0.6423, "Davies_Bouldin": 0.4392},
        {"Subset": "High-Congestion Red Tier (n=1,063)", "Algorithm": "K-Means (k=6)", "Clusters": 6, "Silhouette": 0.3869, "Davies_Bouldin": 0.7693},
        {"Subset": "High-Risk Red Tier (n=357)", "Algorithm": "DBSCAN (eps=1300m, ms=6)", "Clusters": 13, "Silhouette": 0.5663, "Davies_Bouldin": 0.5332},
        {"Subset": "High-Risk Red Tier (n=357)", "Algorithm": "K-Means (k=6)", "Clusters": 6, "Silhouette": 0.3834, "Davies_Bouldin": 0.7801},
    ])
    st.dataframe(bench_df, use_container_width=True, hide_index=True)

    col_a, col_b = st.columns(2)
    with col_a:
        fig_sil = px.bar(
            bench_df, x="Subset", y="Silhouette", color="Algorithm", barmode="group",
            title="Silhouette Score (Higher is Better)"
        )
        st.plotly_chart(fig_sil, use_container_width=True)
    with col_b:
        fig_dbi = px.bar(
            bench_df, x="Subset", y="Davies_Bouldin", color="Algorithm", barmode="group",
            title="Davies-Bouldin Index (Lower is Better)"
        )
        st.plotly_chart(fig_dbi, use_container_width=True)

# ================= TAB 3: TEMPORAL & WEATHER =================
with tab_temp:
    st.subheader("Hourly, Weather & Severity Breakdown")
    hourly = filtered.groupby("hour").agg(
        Total_Incidents=("risk_score", "count"),
        Red_Tier_Count=(tier_col, lambda s: (s == "Red").sum()),
        Avg_Risk=("risk_score", "mean")
    ).reset_index()

    fig_hr = px.bar(
        hourly, x="hour", y=["Total_Incidents", "Red_Tier_Count"], barmode="group",
        title=f"Hourly Volume vs. Red Tier Count ({metric_mode})",
        labels={"hour": "Hour of Day (0-23)", "value": "Count", "variable": "Metric"},
        color_discrete_map={"Total_Incidents": "#2b5c8f", "Red_Tier_Count": "#d62728"}
    )
    st.plotly_chart(fig_hr, use_container_width=True)

    c_left, c_right = st.columns(2)
    with c_left:
        w_tier = filtered.groupby(["weather", tier_col]).size().reset_index(name="Count")
        fig_w = px.bar(
            w_tier, x="weather", y="Count", color=tier_col, barmode="group",
            title=f"Green / Yellow / Red Tier Distribution by Weather",
            color_discrete_map={"Green": "#2ca02c", "Yellow": "#f1c40f", "Red": "#d62728"}
        )
        st.plotly_chart(fig_w, use_container_width=True)

    with c_right:
        day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        heat_df = filtered.pivot_table(
            index="day_of_week", columns="hour", values="risk_score", aggfunc="mean"
        ).reindex(day_order)
        fig_hm = px.imshow(
            heat_df, color_continuous_scale="RdYlGn_r", aspect="auto",
            title="Average Risk Score Heatmap (Day vs. Hour)",
            labels=dict(x="Hour", y="Day of Week", color="Avg Risk")
        )
        st.plotly_chart(fig_hm, use_container_width=True)

# ================= TAB 4: DATA & VALIDATION =================
with tab_data:
    st.subheader("Open-Source Data Sources & Scope Notes")
    st.markdown("""
    - **Primary Dataset 1 (Kaggle):** Indian Road Accident Dataset (2022–2025) — Kolkata subset (2,559 records)
    - **Primary Dataset 2 (Kaggle):** West Bengal Accident Dataset — Kolkata district subset (466 deduplicated records with local area labels)
    - **Base Map Layer:** OpenStreetMap (ODbL) rendered via Folium & Leaflet.js
    - **Micro-Level Validation Reference:** Kolkata (Webel More) Car Trajectory & Traffic Count Dataset (Zenodo Record 11191588)
    - **Analytical Separation:** Traffic congestion density tiers and accident risk score tiers are evaluated as separate analytical metrics.
    """)
    csv_bytes = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Currently Filtered Kolkata Data (CSV)",
        data=csv_bytes,
        file_name="kolkata_filtered_export.csv",
        mime="text/csv"
    )
    st.dataframe(filtered.head(50), use_container_width=True)
