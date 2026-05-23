from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


st.set_page_config(page_title="RTCV Telemetry", layout="wide")
st.title("RTCV Telemetry Dashboard")

default_csv = Path("artifacts/benchmarks/synthetic_metrics.csv")
csv_path = Path(st.sidebar.text_input("Metrics CSV", str(default_csv)))

if not csv_path.exists():
    st.warning(f"Metrics file not found: {csv_path}")
    st.stop()

df = pd.read_csv(csv_path)
st.sidebar.metric("Frames", len(df))
st.sidebar.metric("Mean FPS", f"{df['fps'].mean():.1f}")
st.sidebar.metric("Mean Total Latency", f"{df['total_ms'].mean():.2f} ms")

st.subheader("Latency Over Time")
latency_fig = px.line(
    df,
    x="frame_id",
    y=["capture_ms", "detect_ms", "track_ms", "predict_ms", "render_ms", "total_ms"],
)
st.plotly_chart(latency_fig, use_container_width=True)

left, right = st.columns(2)
with left:
    st.subheader("Latency Histogram")
    st.plotly_chart(px.histogram(df, x="total_ms", nbins=40), use_container_width=True)
with right:
    st.subheader("Detection and Track Counts")
    st.plotly_chart(
        px.line(df, x="frame_id", y=["detection_count", "track_count", "dropped_frames"]),
        use_container_width=True,
    )

st.subheader("Raw Metrics")
st.dataframe(df.tail(200), use_container_width=True)
