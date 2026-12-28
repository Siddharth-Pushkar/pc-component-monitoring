"""
PSU & System Monitor — Integrated Dashboard
Author: Siddharth Pushkar
Tabs: Live Monitor | PSU PM | CPU PM | GPU PM
"""

import streamlit as st
import psutil
import requests
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datetime import datetime
import plotly.graph_objects as go
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_fscore_support
import json, zlib, subprocess, math, random, io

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

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="PSU & System Monitor", page_icon="⚡", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Barlow:wght@400;600;700&display=swap');
html, body, [class*="css"] { font-family:'Barlow',sans-serif; background-color:#0d0f14; color:#e2e8f0; }
h1,h2,h3 { font-family:'Share Tech Mono',monospace; color:#00f5c4; }
.live-metric-box { background:#ffffff; border:1px solid #d1d5db; border-radius:8px; padding:14px 18px; margin-bottom:8px; }
.live-metric-label { color:#6b7280; font-size:0.72rem; letter-spacing:0.08em; text-transform:uppercase; font-family:'Barlow',sans-serif; margin-bottom:4px; }
.live-metric-value { color:#111827; font-size:1.5rem; font-family:'Share Tech Mono',monospace; font-weight:600; }
.live-metric-delta { color:#16a34a; font-size:0.8rem; font-family:'Barlow',sans-serif; margin-top:2px; }
.pm-metric-box { background:#ffffff; border:1px solid #d1d5db; border-radius:8px; padding:14px 18px; margin-bottom:8px; }
.pm-metric-label { color:#6b7280; font-size:0.72rem; letter-spacing:0.08em; text-transform:uppercase; font-family:'Barlow',sans-serif; margin-bottom:4px; }
.pm-metric-value { color:#111827; font-size:1.5rem; font-family:'Share Tech Mono',monospace; font-weight:600; }
.rec-badge { background:#dcfce7; color:#166534; border:1px solid #86efac; border-radius:6px; padding:6px 14px; font-size:0.8rem; font-family:'Share Tech Mono',monospace; display:inline-block; margin-top:6px; }
div[data-testid="stHorizontalBlock"] { gap:12px; }
.block-container { padding:2rem 2.5rem; }
hr { border-color:#1e2a3a !important; }
.ok   { color:#00f5c4; font-family:'Share Tech Mono',monospace; font-size:0.8rem; }
.warn { color:#f59e0b; font-family:'Share Tech Mono',monospace; font-size:0.8rem; }
.crit { color:#ef4444; font-family:'Share Tech Mono',monospace; font-size:0.8rem; }
</style>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────────
for key, default in [
    ("history", {"ts":[],"cpu_usage":[],"cpu_temp":[],"ram":[],"gpu_temp":[],"gpu_usage":[]}),
    ("active_tab", "live"),
    ("recording", False),
    ("rec_buffer", []),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# ══════════════════════════════════════════════════════════════════════════════
# METRIC CARD HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def live_metric(label, value, delta=None):
    delta_html = f'<div class="live-metric-delta">▲ {delta}</div>' if delta else ""
    st.markdown(
        f'<div class="live-metric-box"><div class="live-metric-label">{label}</div>'
        f'<div class="live-metric-value">{value}</div>{delta_html}</div>',
        unsafe_allow_html=True
    )

def pm_metric(label, value):
    st.markdown(
        f'<div class="pm-metric-box"><div class="pm-metric-label">{label}</div>'
        f'<div class="pm-metric-value">{value}</div></div>',
        unsafe_allow_html=True
    )

# ══════════════════════════════════════════════════════════════════════════════
# PSU WAVEFORM CHART  (centred, symmetric Y-axis like old monitor)
# ══════════════════════════════════════════════════════════════════════════════
def psu_waveform_chart(history):
    """Waveform-style chart: Y-axis centred at 0, symmetric range."""
    xs = [x["t"] for x in history]
    ys = [x["a"] for x in history]  # already sign-corrected in server

    peak = max(abs(max(ys, default=1)), abs(min(ys, default=-1)), 1.0)
    y_range = peak * 1.4

    fig = go.Figure()
    # Zero reference line
    fig.add_hline(y=0, line=dict(color="rgba(255,255,255,0.2)", width=1, dash="dot"))
    # Fill above zero green, below zero red for intuitive reading
    fig.add_trace(go.Scatter(
        x=xs, y=ys, mode="lines", name="Current (A)",
        line=dict(color="#00f5c4", width=1.5),
        fill="tozeroy",
        fillcolor="rgba(0,245,196,0.08)"
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#94a3b8", family="Share Tech Mono", size=10),
        xaxis=dict(
            showgrid=False, tickfont=dict(size=9), color="#64748b",
            tickangle=-45
        ),
        yaxis=dict(
            showgrid=True, gridcolor="rgba(255,255,255,0.07)",
            zeroline=True, zerolinecolor="rgba(255,255,255,0.25)", zerolinewidth=1,
            range=[-y_range, y_range],
            title="Current (A)", tickfont=dict(size=9), color="#64748b",
            tickformat=".2f"
        ),
        margin=dict(l=50, r=10, t=10, b=50),
        height=220,
        showlegend=False
    )
    return fig

def generic_chart(x, y, color, ylabel, height=200):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=y, mode="lines",
        line=dict(color=color, width=1.8), fill="tozeroy",
        fillcolor=color.replace("rgb(","rgba(").replace(")",",0.1)")
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#64748b", family="Share Tech Mono"),
        xaxis=dict(showgrid=False, tickfont=dict(size=9)),
        yaxis=dict(showgrid=True, gridcolor="#1e2a3a", title=ylabel, tickfont=dict(size=9)),
        margin=dict(l=40, r=10, t=10, b=30), height=height, showlegend=False
    )
    return fig

# ══════════════════════════════════════════════════════════════════════════════
# DATA FETCHERS  (fast, minimal blocking)
# ══════════════════════════════════════════════════════════════════════════════
def fetch(endpoint):
    try:
        r = requests.get(f"{SERVER_URL}/{endpoint}", timeout=1.5)
        return r.json()
    except: return None

def get_cpu():
    data = {"temp": None}
    # Try psutil first (works on Linux)
    try:
        temps = psutil.sensors_temperatures()
        for key in ("coretemp","acpitz","cpu_thermal","k10temp"):
            if key in temps and temps[key]:
                data["temp"] = temps[key][0].current; break
    except: pass
    # Fall back to WinTmp on Windows (requires admin)
    if data["temp"] is None:
        try:
            import WinTmp
            data["temp"] = WinTmp.CPU_Temp()
        except: pass
    freq = psutil.cpu_freq()
    data["freq"]     = freq.current if freq else None
    data["usage"]    = psutil.cpu_percent(interval=0.1)
    data["cores"]    = psutil.cpu_count(logical=False)
    data["threads"]  = psutil.cpu_count(logical=True)
    data["per_core"] = psutil.cpu_percent(interval=0.1, percpu=True)
    return data

@st.cache_data(ttl=4)          # cache GPU smi call for 4 s — avoids subprocess every refresh
def _gpu_via_smi():
    try:
        r = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=name,temperature.gpu,utilization.gpu,utilization.memory,"
             "power.draw,power.limit,memory.used,memory.total,clocks.gr,clocks.mem,fan.speed",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=4
        )
        if r.returncode != 0: return None
        v = [x.strip() for x in r.stdout.strip().split(",")]
        if len(v) < 11: return None
        def sf(x, d=0.0):
            try: return float(x)
            except: return d
        vu, vt = sf(v[6]), sf(v[7])
        return {
            "name":v[0],"temp":sf(v[1]),"usage":sf(v[2]),
            "power":sf(v[4]),"power_cap":sf(v[5]),
            "vram_used":vu/1024,"vram_total":vt/1024,
            "vram_pct":(vu/vt*100) if vt else 0,
            "gfx_clk":int(sf(v[8])),"mem_clk":int(sf(v[9])),
            "fan":int(sf(v[10])) if v[10] not in ("N/A","[N/A]") else None,
            "simulated":False
        }
    except: return None

def get_gpu():
    if NVIDIA_AVAILABLE:
        try:
            from pynvml import (nvmlDeviceGetName,nvmlDeviceGetTemperature,NVML_TEMPERATURE_GPU,
                                nvmlDeviceGetPowerUsage,nvmlDeviceGetPowerManagementLimit,
                                nvmlDeviceGetUtilizationRates,nvmlDeviceGetMemoryInfo,
                                nvmlDeviceGetClockInfo,NVML_CLOCK_GRAPHICS,NVML_CLOCK_MEM,
                                nvmlDeviceGetFanSpeed)
            d={}
            d["name"]=nvmlDeviceGetName(gpu_handle)
            d["temp"]=nvmlDeviceGetTemperature(gpu_handle,NVML_TEMPERATURE_GPU)
            d["power"]=nvmlDeviceGetPowerUsage(gpu_handle)/1000
            d["power_cap"]=nvmlDeviceGetPowerManagementLimit(gpu_handle)/1000
            u=nvmlDeviceGetUtilizationRates(gpu_handle); d["usage"]=u.gpu
            m=nvmlDeviceGetMemoryInfo(gpu_handle)
            d["vram_used"]=m.used/(1024**3); d["vram_total"]=m.total/(1024**3)
            d["vram_pct"]=(m.used/m.total)*100
            d["gfx_clk"]=nvmlDeviceGetClockInfo(gpu_handle,NVML_CLOCK_GRAPHICS)
            d["mem_clk"]=nvmlDeviceGetClockInfo(gpu_handle,NVML_CLOCK_MEM)
            try: d["fan"]=nvmlDeviceGetFanSpeed(gpu_handle)
            except: d["fan"]=None
            d["simulated"]=False; return d
        except: pass
    smi = _gpu_via_smi()
    if smi: return smi
    t=time.time()
    return {
        "name":"NVIDIA GeForce RTX 3050 Laptop GPU (simulated)",
        "temp":round(62+8*math.sin(t/30),1),
        "usage":round(max(0,min(100,35+25*math.sin(t/20)+random.uniform(-5,5))),1),
        "power":round(max(8,18+12*math.sin(t/25)+random.uniform(-2,2)),1),
        "power_cap":75.0,
        "vram_used":round(random.uniform(0.8,2.5),2),"vram_total":4.0,
        "vram_pct":round(random.uniform(20,62),1),
        "gfx_clk":random.randint(900,1477),"mem_clk":random.randint(3000,6000),
        "fan":random.randint(30,55),"simulated":True
    }

def get_ram():
    m=psutil.virtual_memory()
    return {"total":m.total/(1024**3),"used":m.used/(1024**3),
            "avail":m.available/(1024**3),"pct":m.percent}

def get_disk():
    out=[]
    for p in psutil.disk_partitions():
        try:
            u=psutil.disk_usage(p.mountpoint)
            out.append({"dev":p.device,"mp":p.mountpoint,
                        "total":u.total/(1024**3),"used":u.used/(1024**3),
                        "free":u.free/(1024**3),"pct":u.percent})
        except: continue
    return out

def temp_label(t):
    if t is None: return ""
    if t>=85: return '<span class="crit">● CRITICAL</span>'
    if t>=70: return '<span class="warn">● WARM</span>'
    return '<span class="ok">● NORMAL</span>'

# ══════════════════════════════════════════════════════════════════════════════
# PM HELPERS  (unchanged logic, light-theme plots)
# ══════════════════════════════════════════════════════════════════════════════
def detect_zscore(df,sensors,threshold=3.0):
    mask=np.zeros(len(df),dtype=bool)
    for s in sensors:
        v=df[s].values; z=np.abs((v-np.nanmean(v))/(np.nanstd(v)+1e-9))
        mask[z>threshold]=True
    return np.where(mask)[0]

def detect_mad(df,sensors,threshold=3.5):
    mask=np.zeros(len(df),dtype=bool)
    for s in sensors:
        v=df[s].values; med=np.nanmedian(v); mad=np.nanmedian(np.abs(v-med))+1e-9
        mask[np.abs(0.6745*(v-med)/mad)>threshold]=True
    return np.where(mask)[0]

def detect_iforest(df,sensors,contamination=0.03):
    X=(df[sensors]-df[sensors].mean())/(df[sensors].std()+1e-9)
    preds=IsolationForest(contamination=contamination,random_state=42).fit_predict(X.values)
    return np.where(preds==-1)[0]

def detect_rolling(df,sensors,window=10,threshold=3.0):
    mask=np.zeros(len(df),dtype=bool)
    for s in sensors:
        v=df[s].values
        roll=pd.Series(v).rolling(window,min_periods=1).mean().shift(1).ffill().bfill().values
        resid=v-roll; mask[np.abs(resid)>threshold*(np.std(resid)+1e-9)]=True
    return np.where(mask)[0]

def inject_anomalies(df,sensors,fraction=0.005,magnitude=6.0,seed=42):
    rng=np.random.RandomState(seed); n=len(df)
    dfc=df.copy().reset_index(drop=True); labels=np.zeros(n,dtype=bool)
    idxs=rng.choice(n,size=max(1,int(n*fraction)),replace=False)
    means=dfc[sensors].mean(); stds=dfc[sensors].std()+1e-9
    for idx in idxs:
        chosen=rng.choice(sensors,size=rng.randint(1,min(3,len(sensors))+1),replace=False)
        for s in chosen:
            if rng.rand()<0.6: dfc.at[idx,s]=means[s]+magnitude*stds[s]
            else:
                end=min(n,idx+rng.randint(5,20)); dfc.loc[idx:end,s]+=magnitude*stds[s]
        labels[idx]=True
    return dfc,labels

def evaluate_detector(fn,df,sensors,labels):
    t0=time.time()
    try: idxs=fn(df,sensors)
    except: return 0.,0.,0.,1.,999.
    rt=time.time()-t0
    pred=np.zeros(len(df),dtype=int); pred[idxs]=1; true=labels.astype(int)
    if pred.sum()==0 and true.sum()==0: return 1.,1.,1.,0.,rt
    if pred.sum()==0: return 0.,0.,0.,0.,rt
    p,r,f1,_=precision_recall_fscore_support(true,pred,average="binary",zero_division=0)
    fp=int(((pred==1)&(true==0)).sum()); far=fp/(len(df)-int(true.sum())+1e-9)
    return float(p),float(r),float(f1),float(far),rt

@st.cache_data(show_spinner=False)
def run_model_selection(arrays,sensors_tuple,fraction,eval_size):
    cols=list(sensors_tuple)
    df_norm=pd.DataFrame({c:arrays[i] for i,c in enumerate(cols)})
    df_eval,labels=inject_anomalies(df_norm.iloc[:eval_size],cols,fraction=fraction)
    detectors={
        "IsolationForest":lambda d,s:detect_iforest(d,s,0.03),
        "Z-Score":        lambda d,s:detect_zscore(d,s,3.0),
        "MAD":            lambda d,s:detect_mad(d,s,3.5),
        "RollingResidual":lambda d,s:detect_rolling(d,s,10,3.0),
    }
    results={}; rts=[]
    for name,fn in detectors.items():
        p,r,f1,far,rt=evaluate_detector(fn,df_eval,cols,labels)
        results[name]={"precision":round(p,3),"recall":round(r,3),"f1":round(f1,3),
                       "far":round(far,3),"runtime":round(rt,3)}
        rts.append(rt)
    max_rt=max(1e-6,max(rts)); best_name,best_score=None,-1
    for name,stats in results.items():
        score=0.4*stats["f1"]+0.3*(1-stats["far"])+0.2*(1-min(1.,stats["runtime"]/max_rt))+0.1
        results[name]["score"]=round(score,3)
        if score>best_score: best_score=score; best_name=name
    return best_name,results,round(best_score,3)

def run_detection(df_norm,sensors,best_name,contamination):
    fn_map={
        "IsolationForest":lambda d,s:detect_iforest(d,s,contamination),
        "Z-Score":        lambda d,s:detect_zscore(d,s,3.0),
        "MAD":            lambda d,s:detect_mad(d,s,3.5),
        "RollingResidual":lambda d,s:detect_rolling(d,s,10,3.0),
    }
    idxs=fn_map[best_name](df_norm,sensors)
    mask=np.zeros(len(df_norm),dtype=bool); mask[idxs]=True
    return mask

def plot_sensors(df,sensors,mask):
    fig,axes=plt.subplots(len(sensors),1,figsize=(12,3.5*len(sensors)),sharex=True)
    fig.patch.set_facecolor("#ffffff")
    if len(sensors)==1: axes=[axes]
    for i,s in enumerate(sensors):
        axes[i].set_facecolor("#f8fafc")
        axes[i].plot(df.index,df[s],color="#2563eb",linewidth=0.9,label=s)
        if mask is not None and mask.sum()>0:
            axes[i].scatter(df.index[mask],df[s].iloc[mask],color="#dc2626",s=8,label="Anomaly",zorder=5)
        axes[i].set_ylabel(s,color="#111827",fontsize=11,fontweight="bold")
        axes[i].tick_params(colors="#374151",labelsize=10)
        axes[i].legend(loc="upper right",fontsize=10,facecolor="#ffffff",edgecolor="#d1d5db",labelcolor="#111827")
        axes[i].grid(True,color="#e5e7eb",linewidth=0.6)
        for sp in axes[i].spines.values(): sp.set_edgecolor("#d1d5db")
    axes[-1].set_xlabel("Sample Index",color="#111827",fontsize=11,fontweight="bold")
    fig.tight_layout(pad=1.5); return fig

def plot_rolling_ratio(rolling_ratio,alert_threshold):
    fig,ax=plt.subplots(figsize=(12,3.5))
    fig.patch.set_facecolor("#ffffff"); ax.set_facecolor("#f8fafc")
    ax.plot(rolling_ratio,color="#d97706",linewidth=1.5,label="Rolling anomaly ratio")
    ax.axhline(alert_threshold,color="#dc2626",linestyle="--",linewidth=1.5,
               label=f"Fault threshold ({alert_threshold})")
    ax.fill_between(range(len(rolling_ratio)),rolling_ratio,alpha=0.15,color="#d97706")
    ax.set_ylabel("Anomaly Ratio (0–1)",color="#111827",fontsize=11,fontweight="bold")
    ax.set_xlabel("Sample Index",color="#111827",fontsize=11,fontweight="bold")
    ax.tick_params(colors="#374151",labelsize=10)
    ax.legend(facecolor="#ffffff",edgecolor="#d1d5db",labelcolor="#111827",fontsize=10)
    ax.set_ylim(0,max(rolling_ratio.max()*1.15,alert_threshold*1.3))
    ax.grid(True,color="#e5e7eb",linewidth=0.6)
    for sp in ax.spines.values(): sp.set_edgecolor("#d1d5db")
    fig.tight_layout(pad=1.5); return fig

def compress_packet(sensors,anomaly_idxs,df):
    token_map={k:f"s{i+1}" for i,k in enumerate(sensors)}
    pkt={"t":str(datetime.now()),"n":int(len(df)),"a":int(len(anomaly_idxs)),
         "sm":{token_map[k]:round(float(df[k].mean()),4) for k in sensors},
         "ss":{token_map[k]:round(float(df[k].std()),4) for k in sensors},
         "status":"⚠️ Fault Predicted" if len(anomaly_idxs)>0 else "✅ Normal"}
    raw=json.dumps(pkt).encode("utf-8"); return pkt,raw,zlib.compress(raw)

def make_cpu_dataset(n=50000):
    t=np.arange(n); rng=np.random.RandomState(1)
    temp=55+10*np.sin(2*np.pi*t/7200)+rng.normal(0,1,n)
    usage=30+20*np.sin(2*np.pi*t/3600)+rng.normal(0,3,n)
    for s,e,dt,du in [(8000,9000,18,35),(22000,22500,0,50),(35000,36000,12,0),(44000,46000,8,25)]:
        temp[s:e]+=np.linspace(0,dt,e-s)+rng.normal(0,2,e-s)
        usage[s:e]+=np.linspace(0,du,e-s)+rng.normal(0,5,e-s)
    temp=np.clip(temp,30,105); usage=np.clip(usage,0,100)
    roll_std=pd.Series(temp).rolling(10,min_periods=1).std().fillna(0).values
    delta=np.diff(temp,prepend=temp[0])
    return pd.DataFrame({"cpu_temp_c":np.round(temp,2),"cpu_usage_pct":np.round(usage,2),
                         "temp_rolling_std":np.round(roll_std,4),"usage_delta":np.round(delta,4)})

def make_gpu_dataset(n=50000):
    t=np.arange(n); rng=np.random.RandomState(2)
    temp=60+12*np.sin(2*np.pi*t/5400)+rng.normal(0,1.5,n)
    usage=40+30*np.sin(2*np.pi*t/3600)+rng.normal(0,5,n)
    power=20+15*np.sin(2*np.pi*t/4000)+rng.normal(0,2,n)
    for s,e in [(12000,13000),(28000,29000),(40000,41500)]:
        temp[s:e]+=rng.normal(15,3,e-s); usage[s:e]+=rng.normal(30,8,e-s); power[s:e]+=rng.normal(20,4,e-s)
    temp=np.clip(temp,30,100); usage=np.clip(usage,0,100); power=np.clip(power,5,75)
    roll_std=pd.Series(temp).rolling(10,min_periods=1).std().fillna(0).values
    return pd.DataFrame({"gpu_temp_c":np.round(temp,2),"gpu_usage_pct":np.round(usage,2),
                         "gpu_power_w":np.round(power,2),"temp_rolling_std":np.round(roll_std,4)})

# ══════════════════════════════════════════════════════════════════════════════
# PM TAB RENDERER
# ══════════════════════════════════════════════════════════════════════════════
def render_pm_tab(tab_key,default_sensors,label,default_df_fn=None):
    st.title(f"🔬 {label} — Predictive Maintenance")
    st.markdown("Upload pre-recorded sensor data to run anomaly detection and fault prediction.")
    st.markdown("---")
    col_up,col_cfg=st.columns([2,1])
    with col_up:
        upload=st.file_uploader(f"Upload {label} CSV",type=["csv"],key=f"up_{tab_key}")
    with col_cfg:
        contamination  =st.slider("Contamination",            0.001,0.20,0.03, 0.001,key=f"cont_{tab_key}")
        inject_fraction=st.slider("Injection fraction (eval)",0.001,0.02,0.005,0.001,key=f"inj_{tab_key}")
        rolling_window =st.number_input("Rolling window",     50,2000,200,10,        key=f"rw_{tab_key}")
        alert_threshold=st.slider("Fault alert threshold",    0.01, 1.0,0.30, 0.01, key=f"at_{tab_key}")

    if upload is not None:
        df_raw=pd.read_csv(upload)
        st.success(f"Loaded: {len(df_raw):,} rows × {len(df_raw.columns)} columns")
    elif default_df_fn is not None:
        df_raw=default_df_fn()
        st.info(f"Using synthetic {label} dataset ({len(df_raw):,} rows). Upload your own CSV to replace.")
    else:
        st.info("👆 Upload the **psu_current_dataset.csv** file provided to begin."); return

    st.subheader("Dataset Preview")
    st.dataframe(df_raw.head(8),use_container_width=True)
    numeric_cols=df_raw.select_dtypes(include=[np.number]).columns.tolist()
    preselect=[s for s in default_sensors if s in numeric_cols] or numeric_cols[:3]
    sensors=st.multiselect("Select sensor columns (3–4 recommended)",numeric_cols,default=preselect,key=f"sens_{tab_key}")
    if len(sensors)<1: st.warning("Select at least one sensor column."); return

    df=df_raw[sensors].copy().reset_index(drop=True)
    df_norm=(df-df.mean())/(df.std()+1e-9)
    if not st.button(f"🚀 Run Detection",key=f"run_{tab_key}"): return

    eval_size=min(5000,len(df))
    with st.spinner("Evaluating models..."):
        arrays=tuple(df_norm[c].values for c in sensors)
        best_name,results,best_score=run_model_selection(arrays,tuple(sensors),inject_fraction,eval_size)
    st.success(f"✅ Best model: **{best_name}** (score {best_score:.3f})")
    st.dataframe(pd.DataFrame(results).T[["precision","recall","f1","far","runtime","score"]],use_container_width=True)

    with st.spinner("Running detection on full dataset..."):
        t0=time.time(); mask=run_detection(df_norm,sensors,best_name,contamination); rt=time.time()-t0
    total_anomalies=int(mask.sum())
    st.info(f"Detected **{total_anomalies:,}** anomalies across {len(df):,} samples in {rt:.2f}s")

    st.markdown("---"); st.subheader("📊 Sensor Signals with Detected Anomalies")
    fig=plot_sensors(df,sensors,mask); st.pyplot(fig); plt.close(fig)

    st.markdown("---"); st.subheader("🏥 Machine Health Assessment")
    healthy_pct=100-(total_anomalies/len(df))*100
    c1,c2,c3=st.columns(3)
    with c1: pm_metric("Health Score",   f"{healthy_pct:.1f}%")
    with c2: pm_metric("Anomalies Found",f"{total_anomalies:,}")
    with c3: pm_metric("Total Samples",  f"{len(df):,}")
    st.progress(max(0.,min(1.,healthy_pct/100)))
    if healthy_pct>90:   st.success("✅ Machine Condition: Excellent — operating within normal parameters.")
    elif healthy_pct>70: st.info("⚙️ Machine Condition: Moderate — minor anomalies present, schedule inspection.")
    else:                st.error("🚨 Machine Condition: Poor — significant faults detected, immediate action required.")

    anomaly_int=mask.astype(int)
    rolling_sum=np.convolve(anomaly_int,np.ones(int(rolling_window),dtype=int),mode="same")
    rolling_ratio=rolling_sum/rolling_window; latest_ratio=float(rolling_ratio[-1])

    st.markdown("---"); st.subheader("⚠️ Fault Prediction")
    if latest_ratio>0.6:           st.error("🚨 **CRITICAL FAULT PREDICTED** — Shut down and inspect immediately.")
    elif latest_ratio>alert_threshold: st.warning("⚠️ **MAJOR ANOMALY DETECTED** — Potential fault developing.")
    elif latest_ratio>0.15:        st.info("🟡 **MINOR ANOMALIES** — Monitor closely.")
    else:                          st.success("✅ **NORMAL OPERATION** — System stable.")

    st.subheader("📈 Rolling Anomaly Ratio Over Time")
    fig2=plot_rolling_ratio(rolling_ratio,alert_threshold); st.pyplot(fig2); plt.close(fig2)

    st.subheader("🗓️ Fault Period Timeline")
    fault_starts=np.where(np.diff(mask.astype(int),prepend=0)==1)[0]
    fault_ends  =np.where(np.diff(mask.astype(int),append=0)==-1)[0]
    if len(fault_starts)>0:
        rows=[]
        for fs,fe in zip(fault_starts[:10],fault_ends[:10]):
            dur=fe-fs
            rows.append({"Start":int(fs),"End":int(fe),"Duration":int(dur),
                         "Severity":"Critical" if dur>500 else "Major" if dur>100 else "Minor"})
        st.dataframe(pd.DataFrame(rows),use_container_width=True)
    else: st.write("No sustained fault periods detected.")

    st.markdown("---"); st.subheader("📦 Edge Alert Packet (Compressed)")
    pkt,raw,compressed=compress_packet(sensors,np.where(mask)[0].tolist(),df)
    st.json(pkt)
    c1,c2,c3=st.columns(3)
    with c1: pm_metric("Raw bytes",       f"{len(raw):,}")
    with c2: pm_metric("Compressed bytes", f"{len(compressed):,}")
    with c3: pm_metric("Compression ratio",f"{len(compressed)/len(raw):.3f}")
    st.download_button("⬇️ Download compressed packet",data=compressed,
                       file_name=f"{tab_key}_alert_packet.bin",key=f"dl_{tab_key}")
    st.markdown("---")
    st.caption("Developed by Siddharth Pushkar — Edge-Intelligent Predictive Maintenance System")

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.header("⚙️ Controls")
    refresh=st.slider("Refresh interval (s)",2,30,3)
    if st.button("🔄 Refresh Now"): st.rerun()
    st.markdown("---")

    # ── PSU data recording toggle ─────────────────────────────────────────────
    st.subheader("🔴 PSU Data Recording")
    rec_label="⏹ Stop & Download CSV" if st.session_state.recording else "⏺ Start Recording"
    if st.button(rec_label):
        if st.session_state.recording:
            # Stop — generate CSV
            st.session_state.recording=False
            if st.session_state.rec_buffer:
                df_rec=pd.DataFrame(st.session_state.rec_buffer)
                csv_bytes=df_rec.to_csv(index=False).encode("utf-8")
                st.session_state.rec_csv=csv_bytes
                st.session_state.rec_buffer=[]
        else:
            st.session_state.recording=True
            st.session_state.rec_buffer=[]
            st.session_state.pop("rec_csv",None)

    if st.session_state.recording:
        st.markdown('<span class="crit">● Recording...</span>',unsafe_allow_html=True)
        st.caption(f"{len(st.session_state.rec_buffer)} readings captured")
    elif "rec_csv" in st.session_state:
        st.success(f"✅ {len(pd.read_csv(io.BytesIO(st.session_state.rec_csv)))} rows recorded")
        st.download_button("⬇️ Download CSV",data=st.session_state.rec_csv,
                           file_name=f"psu_recording_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                           mime="text/csv")

    st.markdown("---")
    status=fetch("status")
    if status:
        st.markdown(
            f'<span class="{"ok" if status["connected"] else "warn"}">'
            f'{"● Connected" if status["connected"] else "● Disconnected"}</span>',
            unsafe_allow_html=True
        )
        st.caption(f"Port: {status['com_port']}")
        st.caption(f"Readings: {status['readings']}")
    else:
        st.markdown('<span class="crit">● server.py not running</span>',unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════
tab_live,tab_psu_pm,tab_cpu_pm,tab_gpu_pm=st.tabs([
    "⚡ Live Monitor",
    "🔌 PSU Predictive Maintenance",
    "🔧 CPU Predictive Maintenance",
    "🎮 GPU Predictive Maintenance"
])

# ── LIVE MONITOR ──────────────────────────────────────────────────────────────
with tab_live:
    st.session_state.active_tab="live"

    # Fetch all data ONCE per refresh
    psu_data   =fetch("current")
    psu_history=fetch("history") or []
    cpu=get_cpu(); gpu=get_gpu(); ram=get_ram(); disk=get_disk()
    now_str=datetime.now().strftime("%H:%M:%S")

    # Sign-correct PSU current: negate so HDD draw is positive
    raw_current = psu_data.get("current",0.0) if psu_data else 0.0
    amps        = -raw_current           # positive = current flowing to load ✓
    psu_history_corrected = [{"t":x["t"],"a":-x["a"]} for x in psu_history]

    # Recording — append corrected reading
    if st.session_state.recording and psu_data and psu_data.get("timestamp"):
        st.session_state.rec_buffer.append({
            "timestamp": psu_data["timestamp"],
            "current_amps": round(amps,4),
            "power_watts":  round(abs(amps)*12,4)
        })

    # Update history
    h=st.session_state.history
    h["ts"].append(now_str)
    h["cpu_usage"].append(cpu["usage"])
    h["cpu_temp"].append(cpu["temp"] or 0)
    h["ram"].append(ram["pct"])
    h["gpu_temp"].append(gpu["temp"])
    h["gpu_usage"].append(gpu["usage"])
    for k in h:
        if len(h[k])>60: h[k]=h[k][-60:]

    # ── Use st.empty() containers so only data refreshes, not layout ──────────
    hdr_left,hdr_right=st.columns([3,1])
    with hdr_left: st.title("⚡ PSU & System Monitor")
    with hdr_right:
        st.markdown("<br>",unsafe_allow_html=True)
        conn_ph=st.empty()
        time_ph=st.empty()

    conn_ph.markdown(
        '<span class="ok">● ESP32 CONNECTED</span>' if (psu_data and psu_data.get("connected"))
        else '<span class="warn">● SERVER OFFLINE</span>',
        unsafe_allow_html=True
    )
    time_ph.caption(f"Last updated: {now_str}")
    st.markdown("---")

    # ── PSU ───────────────────────────────────────────────────────────────────
    st.header("⚡ PSU 12V Rail — Live Current")
    st.caption("ℹ️ Current values represent load draw on the 12V rail. Positive = current flowing to HDD. Negative values indicate reverse sensor orientation (physically identical in magnitude).")

    if psu_data:
        avg_a=sum(x["a"] for x in psu_history_corrected)/len(psu_history_corrected) if psu_history_corrected else 0
        c1,c2,c3=st.columns(3)
        psu_ph={"c1":c1.empty(),"c2":c2.empty(),"c3":c3.empty()}
        with psu_ph["c1"]: live_metric("Current Draw",          f"{amps:.3f} A")
        with psu_ph["c2"]: live_metric("Estimated Power (12V)", f"{abs(amps)*12:.2f} W")
        with psu_ph["c3"]: live_metric("Session Average",        f"{avg_a:.3f} A")

        chart_ph=st.empty()
        if len(psu_history_corrected)>2:
            chart_ph.plotly_chart(
                psu_waveform_chart(psu_history_corrected),
                use_container_width=True, key="psu_chart"
            )
        else:
            chart_ph.info("Waiting for ESP32 readings...")
    else:
        st.error("⚠️ Cannot reach server.py — run `python server.py` first")
    st.markdown("---")

    # ── CPU ───────────────────────────────────────────────────────────────────
    st.header("🔧 CPU Monitoring")
    c1,c2,c3,c4=st.columns(4)
    with c1:
        live_metric("Temperature",f"{cpu['temp']:.1f}°C" if cpu["temp"] else "N/A")
        if cpu["temp"]: st.markdown(temp_label(cpu["temp"]),unsafe_allow_html=True)
    with c2:
        prev=h["cpu_usage"][-2] if len(h["cpu_usage"])>1 else None
        live_metric("Usage",f"{cpu['usage']:.1f}%",delta=f"{cpu['usage']-prev:.1f}%" if prev else None)
    with c3: live_metric("Frequency",    f"{cpu['freq']:.0f} MHz" if cpu["freq"] else "N/A")
    with c4: live_metric("Cores/Threads",f"{cpu['cores']} / {cpu['threads']}")
    if cpu["per_core"]:
        st.subheader("Core Breakdown")
        cols=st.columns(min(8,len(cpu["per_core"])))
        for i,(col,u) in enumerate(zip(cols,cpu["per_core"])):
            with col: live_metric(f"Core {i}",f"{u:.0f}%")
    if cpu["temp"]:
        st.plotly_chart(generic_chart(h["ts"],h["cpu_temp"],"rgb(239,68,68)","°C"),
                        use_container_width=True,key="cpu_temp_chart")
    st.markdown("---")

    # ── GPU ───────────────────────────────────────────────────────────────────
    st.header("🎮 GPU Monitoring")
    if gpu.get("simulated"):
        st.caption("⚠️ Simulated RTX 3050 data — live GPU access unavailable")
    c1,c2,c3,c4=st.columns(4)
    with c1:
        live_metric("Temperature",f"{gpu['temp']}°C")
        st.markdown(temp_label(gpu["temp"]),unsafe_allow_html=True)
    with c2: live_metric("GPU Usage", f"{gpu['usage']}%")
    with c3: live_metric("Power",     f"{gpu['power']:.1f}W / {gpu['power_cap']:.1f}W")
    with c4: live_metric("Fan Speed", f"{gpu['fan']}%" if gpu["fan"] else "N/A")
    c1,c2,c3=st.columns(3)
    with c1: live_metric("VRAM",          f"{gpu['vram_used']:.2f} / {gpu['vram_total']:.2f} GB")
    with c2: live_metric("Graphics Clock",f"{gpu['gfx_clk']} MHz")
    with c3: live_metric("Memory Clock",  f"{gpu['mem_clk']} MHz")
    st.progress(min(gpu["vram_pct"]/100,1.0))
    if len(h["gpu_temp"])>1:
        col1,col2=st.columns(2)
        with col1: st.plotly_chart(generic_chart(h["ts"][-len(h["gpu_temp"]):], h["gpu_temp"], "rgb(34,197,94)",  "°C"),use_container_width=True,key="gpu_temp_chart")
        with col2: st.plotly_chart(generic_chart(h["ts"][-len(h["gpu_usage"]):],h["gpu_usage"],"rgb(59,130,246)","%"), use_container_width=True,key="gpu_usage_chart")
    st.markdown("---")

    # ── RAM ───────────────────────────────────────────────────────────────────
    st.header("💾 RAM Monitoring")
    c1,c2,c3=st.columns(3)
    with c1: live_metric("Used",     f"{ram['used']:.2f} / {ram['total']:.2f} GB")
    with c2: live_metric("Usage",    f"{ram['pct']:.1f}%")
    with c3: live_metric("Available",f"{ram['avail']:.2f} GB")
    st.progress(ram["pct"]/100)
    st.plotly_chart(generic_chart(h["ts"],h["ram"],"rgb(168,85,247)","%"),
                    use_container_width=True,key="ram_chart")
    st.markdown("---")

    # ── Disk ──────────────────────────────────────────────────────────────────
    st.header("💿 Disk Monitoring")
    for d in disk:
        st.subheader(f"📁 {d['dev']} ({d['mp']})")
        c1,c2,c3=st.columns(3)
        with c1: live_metric("Total",f"{d['total']:.2f} GB")
        with c2: live_metric("Used", f"{d['used']:.2f} GB ({d['pct']:.1f}%)")
        with c3: live_metric("Free", f"{d['free']:.2f} GB")
        st.progress(d["pct"]/100)

# ── PM TABS ───────────────────────────────────────────────────────────────────
with tab_psu_pm:
    render_pm_tab("psu",["current_amps","rolling_std","delta_current","power_watts"],"PSU 12V Rail",default_df_fn=None)

with tab_cpu_pm:
    render_pm_tab("cpu",["cpu_temp_c","cpu_usage_pct","temp_rolling_std","usage_delta"],"CPU",default_df_fn=make_cpu_dataset)

with tab_gpu_pm:
    render_pm_tab("gpu",["gpu_temp_c","gpu_usage_pct","gpu_power_w","temp_rolling_std"],"GPU",default_df_fn=make_gpu_dataset)

# ── Auto-refresh only on live tab ─────────────────────────────────────────────
if st.session_state.get("active_tab")=="live":
    time.sleep(refresh)
    st.rerun()