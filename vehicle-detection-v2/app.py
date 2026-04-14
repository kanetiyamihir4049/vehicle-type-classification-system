from __future__ import annotations
from io import BytesIO
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from vehicle_system.analytics import analyze_batch_results, extract_timestamp
from vehicle_system.config import PipelineConfig
from vehicle_system.inference import VehicleInferenceEngine
from vehicle_system.visualization import draw_detections, LABEL_COLORS

st.set_page_config(
    page_title="Indian Road Vehicle Detection",
    layout="wide",
    page_icon="🚗",
    initial_sidebar_state="expanded",
)

# ── CSS ─────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.metric-card {
    background: #1e1e2e;
    border-radius: 12px;
    padding: 16px 20px;
    margin: 6px 0;
    border-left: 4px solid #6366f1;
}
.metric-title { color: #94a3b8; font-size: 13px; margin-bottom: 4px; }
.metric-value { color: #f1f5f9; font-size: 28px; font-weight: 700; }
.metric-sub   { color: #64748b; font-size: 12px; margin-top: 2px; }
.det-card {
    background: #1e1e2e;
    border-radius: 10px;
    padding: 10px 14px;
    margin: 4px 0;
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 600;
    color: white;
}
</style>
""", unsafe_allow_html=True)

LABEL_HEX = {
    "bike":          "#ff8c00",
    "bus":           "#22c55e",
    "car":           "#3b82f6",
    "truck":         "#ef4444",
    "van":           "#a855f7",
    "three_wheeler": "#eab308",
    "unknown":       "#6b7280",
}

LABEL_ICONS = {
    "bike": "🏍️", "bus": "🚌", "car": "🚗",
    "truck": "🚛", "van": "🚐", "three_wheeler": "🛺", "unknown": "🚘",
}

def load_image(uploaded_file) -> np.ndarray:
    return np.array(Image.open(BytesIO(uploaded_file.getvalue())).convert("RGB"))

@st.cache_resource
def load_engine():
    return VehicleInferenceEngine(config=PipelineConfig())

# ── density gauge ────────────────────────────────────────────────────────────
def density_gauge(level: str, ratio: float) -> plt.Figure:
    level_map = {"empty": 0.05, "low": 0.2, "moderate": 0.5, "high": 0.75, "very high": 0.95}
    val  = level_map.get(level, ratio)
    colors_seq = ["#22c55e", "#84cc16", "#eab308", "#f97316", "#ef4444"]
    idx  = min(int(val * 5), 4)
    col  = colors_seq[idx]

    fig, ax = plt.subplots(figsize=(3.2, 1.6), facecolor="#0f0f1a")
    ax.set_facecolor("#0f0f1a")
    # background bar
    ax.barh(0, 1, height=0.4, color="#1e1e2e", zorder=1)
    # filled bar
    ax.barh(0, val, height=0.4, color=col, zorder=2)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.5, 0.5)
    ax.axis("off")
    ax.text(0.5, -0.35, level.upper(), ha="center", va="top",
            color=col, fontsize=11, fontweight="bold",
            transform=ax.transAxes)
    ax.text(val, 0, f" {val:.0%}", va="center", color="white",
            fontsize=9, fontweight="bold")
    fig.tight_layout(pad=0.2)
    return fig

# ── confidence chart ─────────────────────────────────────────────────────────
def confidence_chart(detections: list[dict]) -> plt.Figure | None:
    if not detections:
        return None
    labels = [f'{LABEL_ICONS.get(d["label"],"🚘")} {d["label"]} #{i+1}'
              for i, d in enumerate(detections)]
    confs  = [d["confidence"] for d in detections]
    cols   = [LABEL_HEX.get(d["label"], "#6b7280") for d in detections]

    fig, ax = plt.subplots(figsize=(5, max(2, len(detections) * 0.45)),
                           facecolor="#0f0f1a")
    ax.set_facecolor("#0f0f1a")
    bars = ax.barh(labels, confs, color=cols, height=0.6)
    for bar, conf in zip(bars, confs):
        ax.text(min(conf + 0.02, 0.97), bar.get_y() + bar.get_height()/2,
                f"{conf:.0%}", va="center", color="white", fontsize=9, fontweight="bold")
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("Confidence", color="#94a3b8", fontsize=9)
    ax.tick_params(colors="#94a3b8", labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#2d2d3d")
    ax.xaxis.label.set_color("#94a3b8")
    fig.tight_layout(pad=0.5)
    return fig

# ── vehicle count pie ─────────────────────────────────────────────────────────
def count_pie(class_counts: dict) -> plt.Figure | None:
    if not class_counts:
        return None
    labels = list(class_counts.keys())
    sizes  = list(class_counts.values())
    colors = [LABEL_HEX.get(l, "#6b7280") for l in labels]
    explode = [0.05] * len(labels)

    fig, ax = plt.subplots(figsize=(3.5, 3.5), facecolor="#0f0f1a")
    ax.set_facecolor("#0f0f1a")
    wedges, texts, autotexts = ax.pie(
        sizes, labels=None, colors=colors, explode=explode,
        autopct="%1.0f%%", startangle=140,
        textprops={"color": "white", "fontsize": 9},
        wedgeprops={"edgecolor": "#0f0f1a", "linewidth": 2},
    )
    for at in autotexts:
        at.set_fontweight("bold")
    patches = [mpatches.Patch(color=colors[i], label=f"{LABEL_ICONS.get(labels[i],'')} {labels[i]} ({sizes[i]})")
               for i in range(len(labels))]
    ax.legend(handles=patches, loc="lower center", bbox_to_anchor=(0.5, -0.22),
              ncol=2, fontsize=8, framealpha=0, labelcolor="white")
    fig.tight_layout(pad=0.3)
    return fig

# ── sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Settings")
    st.markdown("---")
    enhance     = st.toggle("🌙 Low-light Enhancement", value=False)
    night_mode  = st.toggle("👁️ Night Vision Preview",  value=False)
    det_thresh  = st.slider("🎯 Detection Threshold", 0.05, 0.95, 0.14, 0.01)
    st.markdown("---")
    st.markdown("**Vehicle Legend**")
    for lbl, icon in LABEL_ICONS.items():
        if lbl == "unknown": continue
        hex_c = LABEL_HEX[lbl]
        st.markdown(
            f'<span style="color:{hex_c}">■</span> {icon} {lbl.replace("_"," ").title()}',
            unsafe_allow_html=True,
        )

# ── tabs ──────────────────────────────────────────────────────────────────────
st.title("🚗 vehicle type classification")
st.caption("Upload any traffic image — get instant vehicle detection, density & confidence analysis")

tab1, tab2, tab3 = st.tabs(["📷 Single Image", "📦 Batch Analysis", "ℹ️ About"])

# ════════════════════════════════════════════════════════════════════════════
with tab1:
    uploaded = st.file_uploader("Upload a traffic / vehicle image",
                                type=["jpg","jpeg","png"], key="single")
    if not uploaded:
        st.info("👆 Upload an image to begin detection.")
    else:
        engine = load_engine()
        image  = load_image(uploaded)

        with st.spinner("🔍 Detecting vehicles..."):
            result = engine.detect_vehicles(
                image, enhance=enhance, night_mode=night_mode,
                detector_confidence_threshold=det_thresh,
            )

        annotated = draw_detections(result["processed_image"], result["detections"])
        dets       = result["detections"]
        counts     = result["class_counts"]
        density    = result["density"]
        pred       = result["image_prediction"]

        # ── top metrics row ──────────────────────────────────────────────
        m1, m2, m3, m4 = st.columns(4)
        total = density["vehicle_count"]
        level = density["density_level"]
        ratio = density["occupied_ratio"]
        conf_avg = (sum(d["confidence"] for d in dets)/len(dets)) if dets else 0

        with m1:
            st.markdown(f"""
            <div class="metric-card" style="border-color:#3b82f6;">
              <div class="metric-title">🚗 Total Vehicles</div>
              <div class="metric-value">{total}</div>
              <div class="metric-sub">detected in frame</div>
            </div>""", unsafe_allow_html=True)
        with m2:
            col = LABEL_HEX.get(level.replace(" ","_"), "#6366f1")
            lmap = {"empty":"#22c55e","low":"#84cc16","moderate":"#eab308",
                    "high":"#f97316","very high":"#ef4444"}
            bc = lmap.get(level,"#6366f1")
            st.markdown(f"""
            <div class="metric-card" style="border-color:{bc};">
              <div class="metric-title">🚦 Traffic Density</div>
              <div class="metric-value" style="color:{bc};">{level.title()}</div>
              <div class="metric-sub">road congestion level</div>
            </div>""", unsafe_allow_html=True)
        with m3:
            st.markdown(f"""
            <div class="metric-card" style="border-color:#a855f7;">
              <div class="metric-title">📐 Road Occupied</div>
              <div class="metric-value">{ratio:.1%}</div>
              <div class="metric-sub">area covered by vehicles</div>
            </div>""", unsafe_allow_html=True)
        with m4:
            st.markdown(f"""
            <div class="metric-card" style="border-color:#22c55e;">
              <div class="metric-title">🎯 Avg Confidence</div>
              <div class="metric-value">{conf_avg:.1%}</div>
              <div class="metric-sub">detection accuracy</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("---")

        # ── main image + charts ──────────────────────────────────────────
        col_img, col_charts = st.columns([3, 2])

        with col_img:
            st.subheader("🖼️ Detected Vehicles")
            st.image(annotated, use_container_width=True)
            if night_mode:
                st.image(result["preview_image"],
                         caption="Night Vision Preview", use_container_width=True)

        with col_charts:
            st.subheader("📊 Traffic Density")
            st.pyplot(density_gauge(level, ratio), use_container_width=True)

            if counts:
                st.subheader("🥧 Vehicle Distribution")
                pie = count_pie(counts)
                if pie:
                    st.pyplot(pie, use_container_width=True)

        # ── confidence chart (full width) ────────────────────────────────
        if dets:
            st.markdown("---")
            st.subheader("📈 Per-Vehicle Confidence Scores")
            conf_fig = confidence_chart(dets)
            if conf_fig:
                st.pyplot(conf_fig, use_container_width=True)

        # ── detection cards ──────────────────────────────────────────────
        if dets:
            st.markdown("---")
            st.subheader(f"🔍 Detection Details  ({len(dets)} vehicles)")
            cols = st.columns(3)
            for i, det in enumerate(dets):
                lbl  = det["label"]
                conf = det["confidence"]
                box  = det["box"]
                hex_c = LABEL_HEX.get(lbl, "#6b7280")
                icon  = LABEL_ICONS.get(lbl, "🚘")
                with cols[i % 3]:
                    st.markdown(f"""
                    <div class="det-card">
                      <div>
                        <span style="font-size:20px;">{icon}</span>
                        <span class="badge" style="background:{hex_c}; margin-left:6px;">
                          {lbl.replace('_',' ').title()}
                        </span>
                      </div>
                      <div style="text-align:right;">
                        <div style="color:#f1f5f9; font-weight:700; font-size:16px;">
                          {conf:.1%}
                        </div>
                        <div style="color:#64748b; font-size:11px;">
                          {box[2]}×{box[3]}px
                        </div>
                      </div>
                    </div>""", unsafe_allow_html=True)
        else:
            st.warning("⚠️ No vehicles detected. Try lowering the Detection Threshold in the sidebar.")

# ════════════════════════════════════════════════════════════════════════════
with tab2:
    files = st.file_uploader("Upload multiple traffic images",
                             type=["jpg","jpeg","png"],
                             accept_multiple_files=True, key="batch")
    if not files:
        st.info("👆 Upload multiple images for batch traffic analysis.")
    else:
        engine  = load_engine()
        prog    = st.progress(0, text="Processing…")
        results = []
        for i, f in enumerate(files, 1):
            img = load_image(f)
            r   = engine.detect_vehicles(img,
                    enhance=enhance, night_mode=night_mode,
                    detector_confidence_threshold=det_thresh)
            r["filename"]  = f.name
            r["timestamp"] = extract_timestamp(f.name)
            results.append(r)
            prog.progress(i/len(files), text=f"Processed {i}/{len(files)}")

        summary = analyze_batch_results(results)
        prog.empty()

        m1, m2, m3 = st.columns(3)
        m1.metric("📁 Images", summary["total_images"])
        m2.metric("🚗 Total Vehicles", summary["total_vehicles"])
        peak = summary["peak_hour"]
        m3.metric("⏰ Peak Hour", f"{peak:02d}:00" if peak is not None else "N/A")

        c1, c2 = st.columns(2)
        with c1:
            if summary["class_counts"]:
                st.subheader("Vehicle Types")
                df = pd.DataFrame(summary["class_counts"].items(), columns=["Class","Count"])
                st.bar_chart(df.set_index("Class"))
        with c2:
            if summary["density_distribution"]:
                st.subheader("Density Distribution")
                df = pd.DataFrame(summary["density_distribution"].items(), columns=["Density","Images"])
                st.bar_chart(df.set_index("Density"))

        if summary["hourly_counts"]:
            st.subheader("Peak Hour Trend")
            df = pd.DataFrame(summary["hourly_counts"].items(), columns=["Hour","Count"])
            df["Hour"] = df["Hour"].apply(lambda h: f"{h:02d}:00")
            st.line_chart(df.set_index("Hour"))

        per_df = pd.DataFrame(summary["per_image_summary"])
        st.subheader("Per-Image Summary")
        st.dataframe(per_df, use_container_width=True)
        st.download_button("⬇️ Download CSV Report",
                           per_df.to_csv(index=False).encode(),
                           "vehicle_report.csv", "text/csv")

# ════════════════════════════════════════════════════════════════════════════
with tab3:
    st.header("ℹ️ About This System")
    st.markdown("""
    ### Indian Road Vehicle Detection System

    Detects and classifies vehicles in Indian-road traffic images using **YOLO ONNX** — works on any Python version.

    | Vehicle | Description |
    |---------|-------------|
    | 🏍️ Bike | Motorcycles, scooters |
    | 🚌 Bus | Buses, minibuses |
    | 🚗 Car | Hatchbacks, sedans, SUVs |
    | 🚛 Truck | Heavy goods vehicles |
    | 🚐 Van | Passenger & goods vans |
    | 🛺 Three Wheeler | Auto rickshaws, tuk-tuks |

    **Features:** Detection · Counting · Density Analysis · Confidence Scores · Batch Processing · Night Vision
    """)
