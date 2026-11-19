"""Streamlit UI for X-Ray Defect Detection (inference + analytics)."""

import os
import time

import pandas as pd
import plotly.express as px
import psycopg2
import requests
import streamlit as st
from PIL import Image

API_URL = os.getenv("API_URL", "http://api:8000")
API_KEY = os.getenv("API_KEY", "")
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://xray:xray@postgres:5432/xray_db")

CLASSES = ["NoDifetto", "Difetto1", "Difetto2", "Difetto4"]
CLASS_COLORS = {
    "NoDifetto": "#2ca02c",
    "Difetto1": "#1f77b4",
    "Difetto2": "#ff7f0e",
    "Difetto4": "#d62728",
}

st.set_page_config(
    page_title="X-Ray Defect Detection",
    page_icon="🔬",
    layout="wide",
)


@st.cache_resource
def get_db_conn():
    """Persistent DB connection (cached by Streamlit)."""
    return psycopg2.connect(DATABASE_URL)


def fetch_predictions(limit=100):
    """Fetch latest predictions from PostgreSQL."""
    conn = psycopg2.connect(DATABASE_URL)
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT task_id, status, filename, class_name, confidence,
                       latency_ms, created_at, completed_at
                FROM predictions
                ORDER BY created_at DESC
                LIMIT %s
                """,
                (limit,),
            )
            rows = cur.fetchall()
        df = pd.DataFrame(
            rows,
            columns=[
                "task_id",
                "status",
                "filename",
                "class_name",
                "confidence",
                "latency_ms",
                "created_at",
                "completed_at",
            ],
        )
        return df
    finally:
        conn.close()


def submit_and_poll(image_bytes, filename, timeout=30):
    """Submit image to API, poll until completion."""
    files = {"file": (filename, image_bytes, "image/png")}
    headers = {"X-API-Key": API_KEY} if API_KEY else {}
    r = requests.post(f"{API_URL}/predict", files=files, headers=headers, timeout=10)
    if r.status_code != 202:
        try:
            detail = r.json().get("detail", r.text)
        except Exception:
            detail = r.text
        raise RuntimeError(f"API rejected request ({r.status_code}): {detail}")
    task_id = r.json()["task_id"]

    start = time.time()
    while time.time() - start < timeout:
        resp = requests.get(f"{API_URL}/predict/{task_id}", timeout=5)
        data = resp.json()
        if data["status"] in ("completed", "failed"):
            return data
        time.sleep(0.3)
    return {"status": "timeout", "task_id": task_id}


# ============ Header ============
st.title("🔬 X-Ray Defect Detection")
st.caption(
    "**MLOps demo** · EfficientNet-B0 (AdaBN) · ONNX Runtime · "
    "Async inference (Celery + Redis) · PostgreSQL"
)

# ============ Tabs ============
tab_predict, tab_history = st.tabs(["🔍 Predict", "📊 History & Analytics"])


# ============================================================
# TAB 1: PREDICT
# ============================================================
with tab_predict:
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Upload X-Ray")
        uploaded = st.file_uploader(
            "Choose an X-ray image",
            type=["png", "jpg", "jpeg"],
            key="uploader",
        )
        if uploaded is not None:
            img = Image.open(uploaded).convert("L")
            st.image(
                img,
                caption=f"{uploaded.name} ({img.size[0]}×{img.size[1]})",
                use_container_width=True,
            )

    with col2:
        st.subheader("Prediction")
        if uploaded is None:
            st.info("Upload an image on the left to run inference.")
        else:
            if st.button("🚀 Run Inference", type="primary", use_container_width=True):
                with st.spinner("Submitting to Celery worker..."):
                    image_bytes = uploaded.getvalue()
                    result = submit_and_poll(image_bytes, uploaded.name)

                if result["status"] == "completed":
                    pred_class = result["class_name"]
                    color = CLASS_COLORS.get(pred_class, "#333")

                    st.markdown(
                        f"<h2 style='color:{color};text-align:center;margin:0'>"
                        f"{pred_class}</h2>",
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f"<p style='text-align:center;color:#666'>"
                        f"confidence: <b>{result['confidence']:.2%}</b> · "
                        f"latency: <b>{result['latency_ms']:.1f} ms</b></p>",
                        unsafe_allow_html=True,
                    )

                    probs = result["probabilities"]
                    df_probs = pd.DataFrame(
                        {
                            "class": list(probs.keys()),
                            "probability": list(probs.values()),
                        }
                    )
                    fig = px.bar(
                        df_probs,
                        x="probability",
                        y="class",
                        orientation="h",
                        color="class",
                        color_discrete_map=CLASS_COLORS,
                        title="Probability distribution",
                        range_x=[0, 1],
                    )
                    fig.update_layout(
                        showlegend=False, height=280, margin=dict(t=40, b=20, l=20, r=20)
                    )
                    st.plotly_chart(fig, use_container_width=True)

                    st.success(f"task_id: `{result['task_id']}`")

                elif result["status"] == "failed":
                    st.error(f"Inference failed: {result.get('error', 'unknown')}")
                else:
                    st.warning(f"Timeout after {result.get('status')}")


# ============================================================
# TAB 2: HISTORY & ANALYTICS
# ============================================================
with tab_history:
    st.subheader("📊 Prediction History & Analytics")

    # Refresh button
    col_refresh, col_limit = st.columns([1, 3])
    with col_refresh:
        st.button("🔄 Refresh", use_container_width=True)
    with col_limit:
        limit = st.slider("Show last N predictions", 10, 500, 100, step=10)

    try:
        df = fetch_predictions(limit=limit)
    except Exception as e:
        st.error(f"DB error: {e}")
        st.stop()

    if len(df) == 0:
        st.info("No predictions yet. Run an inference on the 🔍 Predict tab.")
        st.stop()

    # ---- KPIs ----
    completed = df[df["status"] == "completed"]
    failed = df[df["status"] == "failed"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total predictions", len(df))
    k2.metric("Completed", len(completed), delta=f"{len(completed)/len(df):.0%}")
    k3.metric(
        "Failed",
        len(failed),
        delta=None if len(failed) == 0 else f"{len(failed)/len(df):.0%}",
        delta_color="inverse",
    )
    if len(completed) > 0:
        k4.metric("Avg latency", f"{completed['latency_ms'].mean():.1f} ms")
    else:
        k4.metric("Avg latency", "—")

    st.divider()

    # ---- Class distribution + latency histogram ----
    if len(completed) > 0:
        col_a, col_b = st.columns(2)

        with col_a:
            class_counts = completed["class_name"].value_counts().reset_index()
            class_counts.columns = ["class", "count"]
            fig = px.pie(
                class_counts,
                values="count",
                names="class",
                color="class",
                color_discrete_map=CLASS_COLORS,
                title="Class distribution (completed only)",
                hole=0.4,
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_b:
            fig = px.histogram(
                completed,
                x="latency_ms",
                nbins=30,
                title="Latency distribution (ms)",
                color_discrete_sequence=["#1f77b4"],
            )
            fig.update_layout(showlegend=False, yaxis_title="Count")
            st.plotly_chart(fig, use_container_width=True)

        # ---- Confidence over time ----
        st.subheader("Confidence over time")
        completed_sorted = completed.sort_values("created_at")
        fig = px.line(
            completed_sorted,
            x="created_at",
            y="confidence",
            color="class_name",
            color_discrete_map=CLASS_COLORS,
            markers=True,
        )
        fig.update_layout(yaxis_range=[0, 1], height=300)
        st.plotly_chart(fig, use_container_width=True)

    # ---- Filters + table ----
    st.subheader("Recent predictions")
    col_f1, col_f2 = st.columns(2)
    with col_f1:
        status_filter = st.multiselect(
            "Status filter",
            options=["completed", "failed", "pending", "processing"],
            default=["completed", "failed"],
        )
    with col_f2:
        class_filter = st.multiselect(
            "Class filter",
            options=CLASSES,
            default=CLASSES,
        )

    filtered = df[
        df["status"].isin(status_filter)
        & (df["class_name"].isin(class_filter) | df["class_name"].isna())
    ]

    st.dataframe(
        filtered[["created_at", "filename", "status", "class_name", "confidence", "latency_ms"]],
        use_container_width=True,
        height=300,
    )

    # ---- Download CSV ----
    csv = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download as CSV",
        data=csv,
        file_name="xray_predictions.csv",
        mime="text/csv",
    )
