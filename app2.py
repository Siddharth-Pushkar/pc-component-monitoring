import streamlit as st
import psutil
import requests
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
import plotly.graph_objects as go
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_fscore_support
import json, zlib

# ── NVIDIA GPU ────────────────────────────────────────────────────────────────
try:
    from pynvml import (
        nvmlInit, nvmlDeviceGetHandleByIndex, nvmlDeviceGetName,
        nvmlDeviceGetTemperature, NVML_TEMPERATURE_GPU,
        nvmlDeviceGetPowerUsage, nvmlDeviceGetPowerManagementLimit,
        nvmlDeviceGetUtilizationRates, nvmlDeviceGetMemoryInfo,
        nvmlDeviceGetClockInfo, NVML_CLOCK_GRAPHICS, NVML_CLOCK_MEM,
        nvmlDeviceGetFanSpeed
    )
    nvmlInit()
    gpu_handle = nvmlDeviceGetHandleByIndex(0)
    NVIDIA_AVAILABLE = True
except Exception:
    NVIDIA_AVAILABLE = False

SERVER_URL = "http://localhost:5050"

st.set_page_config(page_title="PSU & System Monitor", page_icon="⚡", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Barlow:wght@400;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Barlow', sans-serif; background-color: #0d0f14; color: #e2e8f0; }
h1, h2, h3 { font-family: 'Share Tech Mono', monospace; color: #00f5c4; }
.stMetric { background: #161b27; border: 1px solid #1e2a3a; border-radius: 8px; padding: 12px; }
.stMetric label { color: #64748b !important; font-size: 0.75rem !important; letter-spacing: 0.1em; text-transform: uppercase; }
div[data-testid="stHorizontalBlock"] { gap: 12px; }
.block-container { padding: 2rem 2.5rem; }
hr { border-color: #1e2a3a !important; }
.ok   { color: #00f5c4; font-family: 'Share Tech Mono', monospace; font-size: 0.8rem; }
.warn { color: #f59e0b; font-family: 'Share Tech Mono', monospace; font-size: 0.8rem; }
.crit { color: #ef4444; font-family: 'Share Tech Mono', monospace; font-size: 0.8rem; }
</style>
""", unsafe_allow_html=True)

if "history" not in st.session_state:
    st.session_state.history = {"ts": [], "cpu_usage": [], "cpu_temp": [], "ram": [], "gpu_temp": [], "gpu_usage": []}

# ═══════════════════════════════════════════════════════════════════════════════
# PM HELPERS
# ═══════════════════════════════════════════════════════════════════════════════
def detect_zscore(df, sensors, threshold=3.0):
    mask = np.zeros(len(df), dtype=bool)
    for s in sensors:
        vals = df[s].values
        z = np.abs((vals - np.nanmean(vals)) / (np.nanstd(vals) + 1e-9))
        mask[z > threshold] = True
    return np.where(mask)[0]

def detect_mad(df, sensors, threshold=3.5):
    mask = np.zeros(len(df), dtype=bool)
    for s in sensors:
        vals = df[s].values
        med = np.nanmedian(vals)
        mad = np.nanmedian(np.abs(vals - med)) + 1e-9
        mz = 0.6745 * (vals - med) / mad
        mask[np.abs(mz) > threshold] = True
    return np.where(mask)[0]

def detect_iforest(df, sensors, contamination=0.03):
    X = (df[sensors] - df[sensors].mean()) / (df[sensors].std() + 1e-9)
    model = IsolationForest(contamination=contamination, random_state=42)
    preds = model.fit_predict(X.values)
    return np.where(preds == -1)[0]

def detect_rolling(df, sensors, window=10, threshold=3.0):
    mask = np.zeros(len(df), dtype=bool)
    for s in sensors:
        vals = df[s].values
        roll = pd.Series(vals).rolling(window, min_periods=1).mean().shift(1).ffill().bfill().values
        resid = vals - roll
        std = np.std(resid) + 1e-9
        mask[np.abs(resid) > threshold * std] = True
    return np.where(mask)[0]

def inject_anomalies(df, sensors, fraction=0.005, magnitude=6.0, seed=42):
    rng = np.random.RandomState(seed)
    n = len(df)
    dfc = df.copy().reset_index(drop=True)
    labels = np.zeros(n, dtype=bool)
    k = max(1, int(n * fraction))
    idxs = rng.choice(n, size=k, replace=False)
    means = dfc[sensors].mean()
    stds  = dfc[sensors].std() + 1e-9
    for idx in idxs:
        cnt = rng.randint(1, min(3, len(sensors)) + 1)
        chosen = rng.choice(sensors, size=cnt, replace=False)
        for s in chosen:
            if rng.rand() < 0.6:
                dfc.at[idx, s] = means[s] + magnitude * stds[s]
            else:
                end = min(n, idx + rng.randint(5, 20))
                dfc.loc[idx:end, s] += magnitude * stds[s]
        labels[idx] = True
    return dfc, labels

def evaluate_detector(fn, df, sensors, labels):
    t0 = time.time()
    try:    idxs = fn(df, sensors)
    except: return 0.0, 0.0, 0.0, 1.0, 999.0
    rt   = time.time() - t0
    pred = np.zeros(len(df), dtype=int); pred[idxs] = 1
    true = labels.astype(int)
    if pred.sum() == 0 and true.sum() == 0: return 1.0, 1.0, 1.0, 0.0, rt
    if pred.sum() == 0: return 0.0, 0.0, 0.0, 0.0, rt
    p, r, f1, _ = precision_recall_fscore_support(true, pred, average="binary", zero_division=0)
    fp  = int(((pred == 1) & (true == 0)).sum())
    far = fp / (len(df) - int(true.sum()) + 1e-9)
    return p, r, f1, far, rt

@st.cache_data(show_spinner=False)
def run_model_selection(arrays, sensors_tuple, fraction, eval_size):
    cols = list(sensors_tuple)
    df_norm = pd.DataFrame({col: arrays[i] for i, col in enumerate(cols)})
    df_eval, labels = inject_anomalies(df_norm, cols, fraction=fraction, seed=42)
    detectors = {
        "IsolationForest": lambda d, s: detect_iforest(d, s, 0.03),
        "Z-Score":         lambda d, s: detect_zscore(d, s, 3.0),
        "MAD":             lambda d, s: detect_mad(d, s, 3.5),
        "RollingResidual": lambda d, s: detect_rolling(d, s, 10, 3.0),
    }
    results = {}; rts = []
    for name, fn in detectors.items():
        p, r, f1, far, rt = evaluate_detector(fn, df_eval, cols, labels)
        results[name] = {"precision": round(p,3), "recall": round(r,3), "f1": round(f1,3), "far": round(far,3), "runtime": round(rt,3)}
        rts.append(rt)
    max_rt = max(1e-6, max(rts))
    best_name, best_score = None, -1
    for name, stats in results.items():
        score = 0.4*stats["f1"] + 0.3*(1-stats["far"]) + 0.2*(1-min(1.0, stats["runtime"]/max_rt)) + 0.1
        results[name]["score"] = round(score, 3)
        if score > best_score: best_score = score; best_name = name
    return best_name, results, round(best_score, 3)

def run_full_detection(df_norm, sensors, best_name, contamination):
    fn_map = {
        "IsolationForest": lambda d, s: detect_iforest(d, s, contamination),
        "Z-Score":         lambda d, s: detect_zscore(d, s, 3.0),
        "MAD":             lambda d, s: detect_mad(d, s, 3.5),
        "RollingResidual": lambda d, s: detect_rolling(d, s, 10, 3.0),
    }
    idxs = fn_map[best_name](df_norm, sensors)
    mask = np.zeros(len(df_norm), dtype=bool); mask[idxs] = True
    return mask

def plot_sensors(df, sensors, mask):
    fig, axes = plt.subplots(len(sensors), 1, figsize=(12, 3*len(sensors)), sharex=True)
    fig.patch.set_facecolor("#0d0f14")
    if len(sensors) == 1: axes = [axes]
    for i, s in enumerate(sensors):
        axes[i].set_facecolor("#161b27")
        axes[i].plot(df.index, df[s], color="#00f5c4", linewidth=0.8, label=s)
        if mask is not None and mask.sum() > 0:
            axes[i].scatter(df.index[mask], df[s].iloc[mask], color="#ef4444", s=8, label="Anomaly", zorder=5)
        axes[i].set_ylabel(s, color="#64748b", fontsize=9)
        axes[i].tick_params(colors="#64748b")
        axes[i].legend(loc="upper right", fontsize=8)
        axes[i].grid(True, color="#1e2a3a", linewidth=0.5)
        for spine in axes[i].spines.values(): spine.set_edgecolor("#1e2a3a")
    axes[-1].set_xlabel("Sample index", color="#64748b")
    fig.tight_layout()
    return fig

def render_pm_tab(tab_key, default_sensors, dataset_label):
    st.markdown(f"### {dataset_label} — Predictive Maintenance")
    upload = st.file_uploader(f"Upload CSV ({dataset_label})", type=["csv"], key=f"upload_{tab_key}")
    if upload is None:
        st.info(f"Upload the sample dataset for {dataset_label}. Download the sample CSVs from the files provided.")
        return
    df_raw = pd.read_csv(upload)
    st.markdown("**Dataset Preview**")
    st.dataframe(df_raw.head(5), use_container_width=True)
    numeric_cols = df_raw.select_dtypes(include=[np.number]).columns.tolist()
    selectable   = [c for c in numeric_cols if c != "fault_label"]
    preselect    = [s for s in default_sensors if s in selectable][:4]
    sensors = st.multiselect("Select sensor columns", options=selectable, default=preselect, key=f"sensors_{tab_key}")
    if not sensors:
        st.warning("Select at least one sensor column.")
        return
    col1, col2, col3 = st.columns(3)
    with col1: contamination  = st.slider("Contamination",       0.001, 0.2,  0.03,  0.001, key=f"cont_{tab_key}")
    with col2: inject_frac    = st.slider("Injection fraction",  0.001, 0.02, 0.005, 0.001, key=f"inj_{tab_key}")
    with col3: rolling_window = st.number_input("Rolling window", 50, 2000, 200, 10, key=f"rw_{tab_key}")
    alert_threshold = st.slider("Fault alert threshold", 0.01, 1.0, 0.3, 0.01, key=f"at_{tab_key}")

    if st.button(f"🚀 Run Detection", key=f"run_{tab_key}"):
        df      = df_raw[sensors].copy().reset_index(drop=True)
        df_norm = (df - df.mean()) / (df.std() + 1e-9)
        eval_size = min(5000, len(df))
        with st.spinner("Selecting best model..."):
            arrays = tuple(df_norm.iloc[:eval_size][col].values for col in sensors)
            best_name, results, best_score = run_model_selection(arrays, tuple(sensors), inject_frac, eval_size)
        st.success(f"✅ Best model: **{best_name}** (score: {best_score})")
        st.dataframe(pd.DataFrame(results).T[["precision","recall","f1","far","runtime","score"]], use_container_width=True)
        with st.spinner("Running detection on full dataset..."):
            t0   = time.time()
            mask = run_full_detection(df_norm, sensors, best_name, contamination)
            rt   = round(time.time() - t0, 2)
        total_anomalies = int(mask.sum())
        st.success(f"Detected **{total_anomalies}** anomalies in {len(df)} samples ({rt}s)")
        fig = plot_sensors(df, sensors, mask)
        st.pyplot(fig); plt.close(fig)
        st.markdown("---")
        st.subheader("📊 Machine Health")
        score = round(100 - (mask.sum() / len(df)) * 100, 2)
        c1, c2, c3 = st.columns(3)
        with c1: st.metric("Health Score",  f"{score:.1f}%")
        with c2: st.metric("Anomalies",     f"{total_anomalies}")
        with c3: st.metric("Total Samples", f"{len(df)}")
        st.progress(min(1.0, max(0.0, score / 100)))
        if score > 90:   st.success("✅ Condition: Excellent")
        elif score > 70: st.info("⚙️ Condition: Moderate — minor attention advised")
        else:            st.error("🚨 Condition: Poor — significant anomalies detected")
        rolling_sum   = np.convolve(mask.astype(int), np.ones(rolling_window, dtype=int), mode="same")
        rolling_ratio = rolling_sum / rolling_window
        latest_ratio  = float(rolling_ratio[-1])
        if latest_ratio > 0.6:
            st.error("🚨 Critical Fault — immediate attention required.")
            st.write("**Action:** Shut down, inspect hardware, recalibrate.")
        elif latest_ratio > 0.3:
            st.warning("⚠️ Major Anomaly — potential fault developing.")
            st.write("**Action:** Schedule urgent maintenance.")
        elif latest_ratio > 0.15:
            st.info("🟡 Minor anomalies — monitor closely.")
        else:
            st.success("✅ Normal Operation — system stable.")
        st.subheader("Rolling Anomaly Ratio")
        fig2, ax2 = plt.subplots(figsize=(12, 3))
        fig2.patch.set_facecolor("#0d0f14"); ax2.set_facecolor("#161b27")
        ax2.plot(rolling_ratio, color="#f59e0b", linewidth=1)
        ax2.axhline(alert_threshold, color="#ef4444", linestyle="--", label="Fault Threshold")
        ax2.tick_params(colors="#64748b"); ax2.set_ylabel("Anomaly Ratio", color="#64748b")
        ax2.legend()
        for spine in ax2.spines.values(): spine.set_edgecolor("#1e2a3a")
        st.pyplot(fig2); plt.close(fig2)
        if "fault_label" in df_raw.columns:
            st.markdown("---"); st.subheader("📐 Accuracy vs Ground Truth")
            truth = df_raw["fault_label"].values[:len(mask)]
            pred  = mask.astype(int)
            if truth.sum() > 0:
                p, r, f1, _ = precision_recall_fscore_support(truth, pred, average="binary", zero_division=0)
                c1, c2, c3 = st.columns(3)
                with c1: st.metric("Precision", f"{p:.3f}")
                with c2: st.metric("Recall",    f"{r:.3f}")
                with c3: st.metric("F1 Score",  f"{f1:.3f}")
        st.markdown("---"); st.subheader("📦 Alert Packet")
        packet = {"timestamp": str(datetime.now()), "component": tab_key, "total_samples": len(df),
                  "anomaly_count": total_anomalies, "health_score": score, "model_used": best_name,
                  "status": "⚠️ Fault Predicted" if total_anomalies > 0 else "✅ Normal"}
        raw = json.dumps(packet).encode("utf-8"); compressed = zlib.compress(raw)
        st.json(packet)
        st.caption(f"Raw: {len(raw)} bytes → Compressed: {len(compressed)} bytes (ratio: {len(compressed)/len(raw):.3f})")
        st.download_button("⬇️ Download Compressed Packet", data=compressed,
                           file_name=f"{tab_key}_alert_packet.bin", key=f"dl_{tab_key}")

# ═══════════════════════════════════════════════════════════════════════════════
# LIVE MONITOR HELPERS
# ═══════════════════════════════════════════════════════════════════════════════
def fetch(endpoint):
    try: return requests.get(f"{SERVER_URL}/{endpoint}", timeout=2).json()
    except: return None

def get_cpu():
    data = {}
    try:
        temps = psutil.sensors_temperatures()
        for key in ("coretemp", "acpitz", "cpu_thermal", "k10temp"):
            if key in temps and temps[key]:
                data["temp"] = temps[key][0].current; break
        else: data["temp"] = None
    except: data["temp"] = None
    freq = psutil.cpu_freq()
    data["freq"]     = freq.current if freq else None
    data["usage"]    = psutil.cpu_percent(interval=0.3)
    data["cores"]    = psutil.cpu_count(logical=False)
    data["threads"]  = psutil.cpu_count(logical=True)
    data["per_core"] = psutil.cpu_percent(interval=0.3, percpu=True)
    return data

def get_gpu_via_smi():
    import subprocess
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,temperature.gpu,utilization.gpu,power.draw,"
             "power.limit,memory.used,memory.total,clocks.gr,clocks.mem,fan.speed",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
        if result.returncode != 0: return None
        vals = [v.strip() for v in result.stdout.strip().split(",")]
        if len(vals) < 10: return None
        def sf(v, d=0.0):
            try: return float(v)
            except: return d
        vu, vt = sf(vals[5]), sf(vals[6])
        return {"name": vals[0], "temp": sf(vals[1]), "usage": sf(vals[2]),
                "power": sf(vals[3]), "power_cap": sf(vals[4]),
                "vram_used": vu/1024, "vram_total": vt/1024,
                "vram_pct": (vu/vt*100) if vt else 0,
                "gfx_clk": int(sf(vals[7])), "mem_clk": int(sf(vals[8])),
                "fan": int(sf(vals[9])) if vals[9] not in ("N/A","[N/A]") else None,
                "simulated": False}
    except: return None

def get_gpu_simulated():
    import math, random
    t = time.time()
    return {"name": "NVIDIA GeForce RTX 3050 Laptop GPU (simulated)",
            "temp": round(62 + 8*math.sin(t/30), 1),
            "usage": round(max(0, min(100, 35 + 25*math.sin(t/20) + random.uniform(-5,5))), 1),
            "power": round(max(8, 18 + 12*math.sin(t/25) + random.uniform(-2,2)), 1),
            "power_cap": 75.0, "vram_used": round(random.uniform(0.8, 2.5), 2),
            "vram_total": 4.0, "vram_pct": round(random.uniform(20, 62), 1),
            "gfx_clk": random.randint(900, 1477), "mem_clk": random.randint(3000, 6000),
            "fan": random.randint(30, 55), "simulated": True}

def get_gpu():
    if NVIDIA_AVAILABLE:
        try:
            d = {}
            d["name"]      = nvmlDeviceGetName(gpu_handle)
            d["temp"]      = nvmlDeviceGetTemperature(gpu_handle, NVML_TEMPERATURE_GPU)
            d["power"]     = nvmlDeviceGetPowerUsage(gpu_handle) / 1000
            d["power_cap"] = nvmlDeviceGetPowerManagementLimit(gpu_handle) / 1000
            util           = nvmlDeviceGetUtilizationRates(gpu_handle)
            d["usage"]     = util.gpu
            mem            = nvmlDeviceGetMemoryInfo(gpu_handle)
            d["vram_used"]  = mem.used / (1024**3)
            d["vram_total"] = mem.total / (1024**3)
            d["vram_pct"]   = (mem.used / mem.total) * 100
            d["gfx_clk"]   = nvmlDeviceGetClockInfo(gpu_handle, NVML_CLOCK_GRAPHICS)
            d["mem_clk"]   = nvmlDeviceGetClockInfo(gpu_handle, NVML_CLOCK_MEM)
            try:    d["fan"] = nvmlDeviceGetFanSpeed(gpu_handle)
            except: d["fan"] = None
            d["simulated"] = False
            return d
        except: pass
    smi = get_gpu_via_smi()
    if smi: return smi
    return get_gpu_simulated()

def get_ram():
    m = psutil.virtual_memory()
    return {"total": m.total/(1024**3), "used": m.used/(1024**3), "avail": m.available/(1024**3), "pct": m.percent}

def get_disk():
    out = []
    for p in psutil.disk_partitions():
        try:
            u = psutil.disk_usage(p.mountpoint)
            out.append({"dev": p.device, "mp": p.mountpoint, "total": u.total/(1024**3),
                        "used": u.used/(1024**3), "free": u.free/(1024**3), "pct": u.percent})
        except: continue
    return out

def temp_label(t):
    if t is None: return ""
    if t >= 85:   return '<span class="crit">● CRITICAL</span>'
    if t >= 70:   return '<span class="warn">● WARM</span>'
    return '<span class="ok">● NORMAL</span>'

def chart(x, y, name, color, ylabel, height=220):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=name,
                             line=dict(color=color, width=2), fill="tozeroy",
                             fillcolor=color.replace("rgb(","rgba(").replace(")",",0.1)")))
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#64748b", family="Share Tech Mono"),
                      xaxis=dict(showgrid=False, tickfont=dict(size=9)),
                      yaxis=dict(showgrid=True, gridcolor="#1e2a3a", title=ylabel, tickfont=dict(size=9)),
                      margin=dict(l=40,r=10,t=10,b=30), height=height, showlegend=False)
    return fig

# ═══════════════════════════════════════════════════════════════════════════════
# TABS
# ═══════════════════════════════════════════════════════════════════════════════
tab_live, tab_psu_pm, tab_cpu_pm, tab_gpu_pm = st.tabs([
    "⚡ Live Monitor",
    "🔌 PSU Predictive Maintenance",
    "🔧 CPU Predictive Maintenance",
    "🎮 GPU Predictive Maintenance"
])

# ── LIVE ──────────────────────────────────────────────────────────────────────
with tab_live:
    psu_data    = fetch("current")
    psu_history = fetch("history") or []
    cpu  = get_cpu(); gpu = get_gpu(); ram = get_ram(); disk = get_disk()
    now_str = datetime.now().strftime("%H:%M:%S")
    h = st.session_state.history
    h["ts"].append(now_str); h["cpu_usage"].append(cpu["usage"])
    h["cpu_temp"].append(cpu["temp"] or 0); h["ram"].append(ram["pct"])
    h["gpu_temp"].append(gpu["temp"]); h["gpu_usage"].append(gpu["usage"])
    for k in h:
        if len(h[k]) > 60: h[k] = h[k][-60:]

    col1, col2 = st.columns([3, 1])
    with col1: st.title("⚡ PSU & System Monitor")
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        if psu_data and psu_data.get("connected"):
            st.markdown('<span class="ok">● ESP32 CONNECTED</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="warn">● SERVER OFFLINE</span>', unsafe_allow_html=True)
        st.caption(f"Last updated: {now_str}")
    st.markdown("---")

    st.header("⚡ PSU 12V Rail — Live Current")
    if psu_data:
        amps = psu_data.get("current", 0.0)
        avg_a = sum(x["a"] for x in psu_history) / len(psu_history) if psu_history else 0
        c1, c2, c3 = st.columns(3)
        with c1: st.metric("Current Draw",          f"{amps:.3f} A")
        with c2: st.metric("Estimated Power (12V)", f"{abs(amps)*12:.2f} W")
        with c3: st.metric("Session Average",        f"{avg_a:.3f} A")
        if len(psu_history) > 2:
            xs = [x["t"] for x in psu_history]; ys = [x["a"] for x in psu_history]
            st.plotly_chart(chart(xs, ys, "Current", "rgb(0,245,196)", "Amps", 200), use_container_width=True)
        else: st.info("Waiting for ESP32 readings...")
    else:
        st.error("⚠️ Cannot reach server.py — run `python server.py` first")
    st.markdown("---")

    st.header("🔧 CPU Monitoring")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Temperature", f"{cpu['temp']:.1f}°C" if cpu["temp"] else "N/A")
        if cpu["temp"]: st.markdown(temp_label(cpu["temp"]), unsafe_allow_html=True)
    with c2:
        prev = h["cpu_usage"][-2] if len(h["cpu_usage"]) > 1 else None
        st.metric("Usage", f"{cpu['usage']:.1f}%", delta=f"{cpu['usage']-prev:.1f}%" if prev else None)
    with c3: st.metric("Frequency",      f"{cpu['freq']:.0f} MHz" if cpu["freq"] else "N/A")
    with c4: st.metric("Cores/Threads",  f"{cpu['cores']} / {cpu['threads']}")
    if cpu["per_core"]:
        st.subheader("Core Breakdown")
        cols = st.columns(min(8, len(cpu["per_core"])))
        for i, (col, u) in enumerate(zip(cols, cpu["per_core"])): col.metric(f"Core {i}", f"{u:.0f}%")
    if cpu["temp"]:
        st.plotly_chart(chart(h["ts"], h["cpu_temp"], "CPU Temp", "rgb(239,68,68)", "°C"), use_container_width=True)
    st.markdown("---")

    st.header("🎮 GPU Monitoring")
    if gpu.get("simulated"): st.caption("⚠️ Simulated RTX 3050 data — live GPU access unavailable")
    c1, c2, c3, c4 = st.columns(4)
    with c1: st.metric("Temperature", f"{gpu['temp']}°C"); st.markdown(temp_label(gpu["temp"]), unsafe_allow_html=True)
    with c2: st.metric("GPU Usage",   f"{gpu['usage']}%")
    with c3: st.metric("Power",       f"{gpu['power']:.1f}W / {gpu['power_cap']:.1f}W")
    with c4: st.metric("Fan Speed",   f"{gpu['fan']}%" if gpu["fan"] else "N/A")
    c1, c2, c3 = st.columns(3)
    with c1: st.metric("VRAM",           f"{gpu['vram_used']:.2f} / {gpu['vram_total']:.2f} GB")
    with c2: st.metric("Graphics Clock", f"{gpu['gfx_clk']} MHz")
    with c3: st.metric("Memory Clock",   f"{gpu['mem_clk']} MHz")
    st.progress(min(gpu["vram_pct"]/100, 1.0))
    if len(h["gpu_temp"]) > 1:
        col1, col2 = st.columns(2)
        with col1: st.plotly_chart(chart(h["ts"][-len(h["gpu_temp"]):],  h["gpu_temp"],  "GPU Temp",  "rgb(34,197,94)",  "°C"), use_container_width=True)
        with col2: st.plotly_chart(chart(h["ts"][-len(h["gpu_usage"]):], h["gpu_usage"], "GPU Usage", "rgb(59,130,246)", "%"),  use_container_width=True)
    st.markdown("---")

    st.header("💾 RAM Monitoring")
    c1, c2, c3 = st.columns(3)
    with c1: st.metric("Used",      f"{ram['used']:.2f} / {ram['total']:.2f} GB")
    with c2: st.metric("Usage",     f"{ram['pct']:.1f}%")
    with c3: st.metric("Available", f"{ram['avail']:.2f} GB")
    st.progress(ram["pct"]/100)
    st.plotly_chart(chart(h["ts"], h["ram"], "RAM", "rgb(168,85,247)", "%"), use_container_width=True)
    st.markdown("---")

    st.header("💿 Disk Monitoring")
    for d in disk:
        st.subheader(f"📁 {d['dev']} ({d['mp']})")
        c1, c2, c3 = st.columns(3)
        with c1: st.metric("Total", f"{d['total']:.2f} GB")
        with c2: st.metric("Used",  f"{d['used']:.2f} GB ({d['pct']:.1f}%)")
        with c3: st.metric("Free",  f"{d['free']:.2f} GB")
        st.progress(d["pct"]/100)

    with st.sidebar:
        st.header("⚙️ Controls")
        refresh = st.slider("Refresh interval (s)", 2, 30, 3)
        if st.button("🔄 Refresh Now"): st.rerun()
        st.markdown("---")
        status = fetch("status")
        if status:
            st.markdown(f'<span class="{"ok" if status["connected"] else "warn"}">{"● Connected" if status["connected"] else "● Disconnected"}</span>', unsafe_allow_html=True)
            st.caption(f"Port: {status['com_port']}")
            st.caption(f"Readings: {status['readings']}")
        else:
            st.markdown('<span class="crit">● server.py not running</span>', unsafe_allow_html=True)

    time.sleep(refresh)
    st.rerun()


# --- MINOR PROJECT CORE LOGIC ---
def detect_zscore_mask(df, sensors, threshold=3.0):
    mask = np.zeros(len(df), dtype=bool)
    for s in sensors:
        vals = df[s].values
        z = np.abs((vals - np.nanmean(vals)) / (np.nanstd(vals) + 1e-9))
        mask[z > threshold] = True
    return np.where(mask)[0]

def detect_mad_mask(df, sensors, threshold=3.5):
    mask = np.zeros(len(df), dtype=bool)
    for s in sensors:
        vals = df[s].values
        med = np.nanmedian(vals)
        mad = np.nanmedian(np.abs(vals - med)) + 1e-9
        modified_z = 0.6745 * (vals - med) / mad
        mask[np.abs(modified_z) > threshold] = True
    return np.where(mask)[0]

def detect_isolationforest_mask(df, sensors, contamination=0.03):
    X = (df[sensors] - df[sensors].mean()) / (df[sensors].std() + 1e-9)
    model = IsolationForest(contamination=contamination, random_state=42)
    model.fit(X.values)
    preds = model.predict(X.values)
    return np.where(preds == -1)[0]

def plot_sensors_with_anomalies(df, sensors, anomalies_mask):
    fig, axes = plt.subplots(len(sensors), 1, figsize=(10, 3 * len(sensors)), sharex=True)
    if len(sensors) == 1: axes = [axes]
    for i, s in enumerate(sensors):
        axes[i].plot(df.index, df[s], label=s)
        if anomalies_mask.any():
            axes[i].scatter(df.index[anomalies_mask], df[s].iloc[anomalies_mask], color='red', s=10, label='Anomaly')
        axes[i].legend(loc='upper right')
        axes[i].grid(True)
    return fig

# --- COMPONENT PM RENDERING ---
def render_pm_tab(label, sensors, default_data_path=None):
    st.header(f"🔍 {label} Predictive Maintenance")
    upload = st.file_uploader(f"Upload {label} History CSV", type=["csv"])
    
    if upload:
        df = pd.read_csv(upload)
        st.dataframe(df.head())
        
        if st.button(f"🚀 Run {label} Fault Detection"):
            idxs = detect_isolationforest_mask(df, sensors)
            mask = np.zeros(len(df), dtype=bool)
            mask[idxs] = True
            
            st.pyplot(plot_sensors_with_anomalies(df, sensors, mask))
            
            # Health Score
            health = 100 - (len(idxs)/len(df)*100)
            st.metric("Machine Health", f"{health:.1f}%")
            st.progress(int(health))
            
            if "fault_label" in df.columns:
                p, r, f1, _ = precision_recall_fscore_support(df["fault_label"], mask, average='binary', zero_division=0)
                st.write(f"**Model Accuracy vs Ground Truth:** F1-Score: {f1:.2f} | Precision: {p:.2f}")


# --- MAIN DASHBOARD ---
st.set_page_config(page_title="PC Monitoring & PM Dashboard", layout="wide")
tabs = st.tabs(["📊 Live Monitor", "💻 CPU PM", "🎮 GPU PM"])

with tabs[0]:
    st.title("Live PC Component Dashboard")
    st.info("Ensure the ESP32 is connected to monitor PSU rails.")

with tabs[1]:
    render_pm_tab("CPU", ["cpu_temp_c", "cpu_usage_pct", "temp_rolling_std"])

with tabs[2]:
    render_pm_tab("GPU", ["gpu_temp_c", "gpu_usage_pct", "gpu_power_w"])

# ── PM TABS ───────────────────────────────────────────────────────────────────
with tab_psu_pm:
    render_pm_tab("psu", ["current_amps","rolling_std","delta_current","power_watts"], "PSU 12V Rail")

with tab_cpu_pm:
    render_pm_tab("cpu", ["cpu_temp_c","cpu_usage_pct","temp_rolling_std","usage_delta"], "CPU")

with tab_gpu_pm:
    render_pm_tab("gpu", ["gpu_temp_c","gpu_usage_pct","gpu_power_w","temp_rolling_std"], "GPU")