import streamlit as st
import psutil
import time
import threading
from datetime import datetime
import plotly.graph_objects as go
import paho.mqtt.client as mqtt

# ── NVIDIA GPU ──────────────────────────────────────────────────────────────
try:
    from pynvml import (
        nvmlInit, nvmlDeviceGetHandleByIndex, nvmlDeviceGetName,
        nvmlDeviceGetTemperature, NVML_TEMPERATURE_GPU,
        nvmlDeviceGetPowerUsage, nvmlDeviceGetPowerManagementLimit,
        nvmlDeviceGetUtilizationRates, nvmlDeviceGetMemoryInfo,
        nvmlDeviceGetClockInfo, NVML_CLOCK_GRAPHICS, NVML_CLOCK_MEM,
        nvmlDeviceGetFanSpeed, NVMLError
    )
    nvmlInit()
    gpu_handle = nvmlDeviceGetHandleByIndex(0)
    NVIDIA_AVAILABLE = True
except Exception as e:
    NVIDIA_AVAILABLE = False
    _gpu_init_error = str(e)

# ── HiveMQ MQTT config ───────────────────────────────────────────────────────
MQTT_BROKER   = "c632b120313644baa933a62876879ca1.s1.eu.hivemq.cloud"   # e.g. xxxxxx.s1.eu.hivemq.cloud
MQTT_PORT     = 8883
MQTT_USER     = "superbro"
MQTT_PASS     = "Schooler@123"
MQTT_TOPIC    = "psu/current"

# ── Shared MQTT state (thread-safe via list) ─────────────────────────────────
if "mqtt_current" not in st.session_state:
    st.session_state.mqtt_current = 0.0
if "mqtt_history" not in st.session_state:
    st.session_state.mqtt_history = []
if "mqtt_connected" not in st.session_state:
    st.session_state.mqtt_connected = False
if "mqtt_started" not in st.session_state:
    st.session_state.mqtt_started = False

_mqtt_buffer = {"value": 0.0, "connected": False}

def _on_connect(client, userdata, flags, rc, props=None):
    if rc == 0:
        _mqtt_buffer["connected"] = True
        client.subscribe(MQTT_TOPIC)

def _on_message(client, userdata, msg):
    try:
        _mqtt_buffer["value"] = float(msg.payload.decode())
    except:
        pass

def _on_disconnect(client, userdata, rc, props=None):
    _mqtt_buffer["connected"] = False

def start_mqtt():
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    client.username_pw_set(MQTT_USER, MQTT_PASS)
    client.tls_set()
    client.on_connect    = _on_connect
    client.on_message    = _on_message
    client.on_disconnect = _on_disconnect
    try:
        client.connect(MQTT_BROKER, MQTT_PORT, 60)
        client.loop_forever()
    except:
        pass

if not st.session_state.mqtt_started:
    t = threading.Thread(target=start_mqtt, daemon=True)
    t.start()
    st.session_state.mqtt_started = True

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PSU & System Monitor",
    page_icon="⚡",
    layout="wide"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Barlow:wght@400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Barlow', sans-serif;
    background-color: #0d0f14;
    color: #e2e8f0;
}
h1, h2, h3 { font-family: 'Share Tech Mono', monospace; color: #00f5c4; }
.stMetric { background: #161b27; border: 1px solid #1e2a3a; border-radius: 8px; padding: 12px; }
.stMetric label { color: #64748b !important; font-size: 0.75rem !important; letter-spacing: 0.1em; text-transform: uppercase; }
.stMetric [data-testid="metric-container"] > div:nth-child(2) { color: #e2e8f0 !important; font-family: 'Share Tech Mono', monospace; font-size: 1.6rem !important; }
div[data-testid="stHorizontalBlock"] { gap: 12px; }
.block-container { padding: 2rem 2.5rem; }
hr { border-color: #1e2a3a !important; }
.status-ok   { color: #00f5c4; font-family: 'Share Tech Mono', monospace; font-size: 0.8rem; }
.status-warn { color: #f59e0b; font-family: 'Share Tech Mono', monospace; font-size: 0.8rem; }
.status-crit { color: #ef4444; font-family: 'Share Tech Mono', monospace; font-size: 0.8rem; }
</style>
""", unsafe_allow_html=True)

# ── Pull live MQTT value into session state ───────────────────────────────────
current_amps = _mqtt_buffer["value"]
st.session_state.mqtt_connected = _mqtt_buffer["connected"]
st.session_state.mqtt_current = current_amps

now_str = datetime.now().strftime("%H:%M:%S")
st.session_state.mqtt_history.append({"t": now_str, "a": current_amps})
if len(st.session_state.mqtt_history) > 60:
    st.session_state.mqtt_history = st.session_state.mqtt_history[-60:]

# ── History init ──────────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = {
        "ts": [], "cpu_temp": [], "cpu_usage": [],
        "ram": [], "gpu_temp": [], "gpu_usage": []
    }

# ── Data fetchers ─────────────────────────────────────────────────────────────
def get_cpu():
    data = {}
    try:
        temps = psutil.sensors_temperatures()
        for key in ("coretemp", "cpu_thermal", "k10temp", "acpitz"):
            if key in temps and temps[key]:
                data["temp"] = temps[key][0].current
                break
        else:
            data["temp"] = None
    except:
        data["temp"] = None
    freq = psutil.cpu_freq()
    data["freq"]    = freq.current if freq else None
    data["usage"]   = psutil.cpu_percent(interval=0.3)
    data["cores"]   = psutil.cpu_count(logical=False)
    data["threads"] = psutil.cpu_count(logical=True)
    data["per_core"]= psutil.cpu_percent(interval=0.3, percpu=True)
    return data

def get_gpu():
    if not NVIDIA_AVAILABLE:
        return None
    try:
        d = {}
        d["name"]       = nvmlDeviceGetName(gpu_handle)
        d["temp"]       = nvmlDeviceGetTemperature(gpu_handle, NVML_TEMPERATURE_GPU)
        d["power"]      = nvmlDeviceGetPowerUsage(gpu_handle) / 1000
        d["power_cap"]  = nvmlDeviceGetPowerManagementLimit(gpu_handle) / 1000
        util            = nvmlDeviceGetUtilizationRates(gpu_handle)
        d["usage"]      = util.gpu
        d["mem_usage"]  = util.memory
        mem             = nvmlDeviceGetMemoryInfo(gpu_handle)
        d["vram_used"]  = mem.used / (1024**3)
        d["vram_total"] = mem.total / (1024**3)
        d["vram_pct"]   = (mem.used / mem.total) * 100
        d["gfx_clk"]    = nvmlDeviceGetClockInfo(gpu_handle, NVML_CLOCK_GRAPHICS)
        d["mem_clk"]    = nvmlDeviceGetClockInfo(gpu_handle, NVML_CLOCK_MEM)
        try:    d["fan"] = nvmlDeviceGetFanSpeed(gpu_handle)
        except: d["fan"] = None
        return d
    except Exception as e:
        return None

def get_ram():
    m = psutil.virtual_memory()
    return {"total": m.total/(1024**3), "used": m.used/(1024**3),
            "avail": m.available/(1024**3), "pct": m.percent}

def get_disk():
    out = []
    for p in psutil.disk_partitions():
        try:
            u = psutil.disk_usage(p.mountpoint)
            out.append({"dev": p.device, "mp": p.mountpoint,
                        "total": u.total/(1024**3), "used": u.used/(1024**3),
                        "free": u.free/(1024**3), "pct": u.percent})
        except: continue
    return out

def temp_status(t):
    if t is None: return ""
    if t >= 85: return '<span class="status-crit">● CRITICAL</span>'
    if t >= 70: return '<span class="status-warn">● WARM</span>'
    return '<span class="status-ok">● NORMAL</span>'

def make_chart(x, y, name, color, ylabel, height=220):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=name,
                             line=dict(color=color, width=2),
                             fill="tozeroy",
                             fillcolor=color.replace(")", ",0.1)").replace("rgb", "rgba")))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#64748b", family="Share Tech Mono"),
        xaxis=dict(showgrid=False, tickfont=dict(size=9)),
        yaxis=dict(showgrid=True, gridcolor="#1e2a3a", title=ylabel,
                   tickfont=dict(size=9)),
        margin=dict(l=40, r=10, t=10, b=30),
        height=height,
        showlegend=False
    )
    return fig

# ── Fetch all data ────────────────────────────────────────────────────────────
cpu  = get_cpu()
gpu  = get_gpu()
ram  = get_ram()
disk = get_disk()

h = st.session_state.history
h["ts"].append(now_str)
h["cpu_usage"].append(cpu["usage"])
h["cpu_temp"].append(cpu["temp"] or 0)
h["ram"].append(ram["pct"])
if gpu:
    h["gpu_temp"].append(gpu["temp"])
    h["gpu_usage"].append(gpu["usage"])
for k in h:
    if len(h[k]) > 60:
        h[k] = h[k][-60:]

# ═══════════════════════════════════════════════════════════════════════════════
# HEADER
# ═══════════════════════════════════════════════════════════════════════════════
col_title, col_status = st.columns([3, 1])
with col_title:
    st.title("⚡ PSU & System Monitor")
with col_status:
    st.markdown("<br>", unsafe_allow_html=True)
    if st.session_state.mqtt_connected:
        st.markdown('<span class="status-ok">● ESP32 CONNECTED</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-warn">● ESP32 CONNECTING...</span>', unsafe_allow_html=True)
    st.caption(f"Last updated: {now_str}")

st.markdown("---")

# ═══════════════════════════════════════════════════════════════════════════════
# PSU CURRENT (MQTT)
# ═══════════════════════════════════════════════════════════════════════════════
st.header("⚡ PSU 12V Rail — Live Current")

c1, c2, c3 = st.columns(3)
with c1:
    st.metric("Current Draw", f"{current_amps:.2f} A")
with c2:
    power_w = abs(current_amps) * 12
    st.metric("Estimated Power (12V)", f"{power_w:.2f} W")
with c3:
    if len(st.session_state.mqtt_history) > 1:
        avg = sum(x["a"] for x in st.session_state.mqtt_history) / len(st.session_state.mqtt_history)
        st.metric("Session Average", f"{avg:.2f} A")
    else:
        st.metric("Session Average", "—")

if len(st.session_state.mqtt_history) > 2:
    xs = [x["t"] for x in st.session_state.mqtt_history]
    ys = [x["a"] for x in st.session_state.mqtt_history]
    fig_psu = make_chart(xs, ys, "Current (A)", "rgb(0,245,196)", "Amps", height=200)
    st.plotly_chart(fig_psu, use_container_width=True)
else:
    st.info("Waiting for ESP32 data...")

st.markdown("---")

# ═══════════════════════════════════════════════════════════════════════════════
# CPU
# ═══════════════════════════════════════════════════════════════════════════════
st.header("🔧 CPU Monitoring")

c1, c2, c3, c4 = st.columns(4)
with c1:
    label = f"{cpu['temp']:.1f}°C" if cpu["temp"] else "N/A"
    st.metric("Temperature", label)
    if cpu["temp"]:
        st.markdown(temp_status(cpu["temp"]), unsafe_allow_html=True)
with c2:
    prev = h["cpu_usage"][-2] if len(h["cpu_usage"]) > 1 else None
    delta = f"{cpu['usage'] - prev:.1f}%" if prev else None
    st.metric("Usage", f"{cpu['usage']:.1f}%", delta=delta)
with c3:
    st.metric("Frequency", f"{cpu['freq']:.0f} MHz" if cpu["freq"] else "N/A")
with c4:
    st.metric("Cores / Threads", f"{cpu['cores']} / {cpu['threads']}")

if cpu["per_core"]:
    st.subheader("Core Breakdown")
    cols = st.columns(min(8, len(cpu["per_core"])))
    for i, (col, u) in enumerate(zip(cols, cpu["per_core"])):
        col.metric(f"Core {i}", f"{u:.0f}%")

if cpu["temp"]:
    st.plotly_chart(
        make_chart(h["ts"], h["cpu_temp"], "CPU Temp", "rgb(239,68,68)", "°C"),
        use_container_width=True
    )

st.markdown("---")

# ═══════════════════════════════════════════════════════════════════════════════
# GPU
# ═══════════════════════════════════════════════════════════════════════════════
st.header("🎮 GPU Monitoring")

if gpu:
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Temperature", f"{gpu['temp']}°C")
        st.markdown(temp_status(gpu["temp"]), unsafe_allow_html=True)
    with c2:
        st.metric("GPU Usage", f"{gpu['usage']}%")
    with c3:
        st.metric("Power", f"{gpu['power']:.1f}W / {gpu['power_cap']:.1f}W")
    with c4:
        st.metric("Fan Speed", f"{gpu['fan']}%" if gpu["fan"] else "N/A")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("VRAM", f"{gpu['vram_used']:.2f} / {gpu['vram_total']:.2f} GB")
    with c2:
        st.metric("Graphics Clock", f"{gpu['gfx_clk']} MHz")
    with c3:
        st.metric("Memory Clock", f"{gpu['mem_clk']} MHz")

    st.progress(gpu["vram_pct"] / 100)

    if len(h["gpu_temp"]) > 1:
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(
                make_chart(h["ts"][-len(h["gpu_temp"]):], h["gpu_temp"],
                           "GPU Temp", "rgb(34,197,94)", "°C"),
                use_container_width=True
            )
        with col2:
            st.plotly_chart(
                make_chart(h["ts"][-len(h["gpu_usage"]):], h["gpu_usage"],
                           "GPU Usage", "rgb(59,130,246)", "%"),
                use_container_width=True
            )
else:
    st.warning("⚠️ GPU data unavailable. Make sure you ran Streamlit as Administrator and nvidia-ml-py is installed.")

st.markdown("---")

# ═══════════════════════════════════════════════════════════════════════════════
# RAM
# ═══════════════════════════════════════════════════════════════════════════════
st.header("💾 RAM Monitoring")

c1, c2, c3 = st.columns(3)
with c1:
    st.metric("Used", f"{ram['used']:.2f} / {ram['total']:.2f} GB")
with c2:
    st.metric("Usage", f"{ram['pct']:.1f}%")
with c3:
    st.metric("Available", f"{ram['avail']:.2f} GB")

st.progress(ram["pct"] / 100)
st.plotly_chart(
    make_chart(h["ts"], h["ram"], "RAM", "rgb(168,85,247)", "%"),
    use_container_width=True
)

st.markdown("---")

# ═══════════════════════════════════════════════════════════════════════════════
# DISK
# ═══════════════════════════════════════════════════════════════════════════════
st.header("💿 Disk Monitoring")

for d in disk:
    st.subheader(f"📁 {d['dev']} ({d['mp']})")
    c1, c2, c3 = st.columns(3)
    with c1: st.metric("Total", f"{d['total']:.2f} GB")
    with c2: st.metric("Used", f"{d['used']:.2f} GB ({d['pct']:.1f}%)")
    with c3: st.metric("Free", f"{d['free']:.2f} GB")
    st.progress(d["pct"] / 100)

st.markdown("---")

# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.header("⚙️ Controls")
    refresh = st.slider("Refresh interval (s)", 2, 30, 5)
    if st.button("🔄 Refresh Now"):
        st.rerun()
    st.markdown("---")
    st.markdown("**ESP32 Status**")
    st.markdown(
        f'<span class="{"status-ok" if st.session_state.mqtt_connected else "status-warn"}">'
        f'{"● Connected" if st.session_state.mqtt_connected else "● Connecting..."}</span>',
        unsafe_allow_html=True
    )
    st.markdown(f"Topic: `{MQTT_TOPIC}`")
    st.markdown(f"Last value: `{current_amps:.2f} A`")

# ── Auto refresh ──────────────────────────────────────────────────────────────
time.sleep(refresh)
st.rerun()