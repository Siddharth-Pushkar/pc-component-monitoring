import streamlit as st
import psutil
import time
import pandas as pd
from datetime import datetime
import plotly.graph_objects as go

# Try to import NVIDIA monitoring
try:
    import pynvml
    pynvml.nvmlInit()
    NVIDIA_AVAILABLE = True
    gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
except:
    NVIDIA_AVAILABLE = False

# Page config
st.set_page_config(
    page_title="PC Component Monitor",
    page_icon="🖥️",
    layout="wide"
)

st.title("🖥️ Real-Time PC Component Monitor")
st.markdown("---")

# Initialize session state for historical data
if 'history' not in st.session_state:
    st.session_state.history = {
        'timestamps': [],
        'cpu_temp': [],
        'cpu_usage': [],
        'ram_usage': [],
        'gpu_temp': [],
        'gpu_usage': []
    }

# Function to get CPU data
def get_cpu_data():
    """Get CPU temperature, frequency, and usage"""
    
    cpu_data = {}
    
    # CPU Temperature
    try:
        temps = psutil.sensors_temperatures()
        if 'coretemp' in temps:  # Intel
            cpu_data['temperature'] = temps['coretemp'][0].current
        elif 'k10temp' in temps:  # AMD Ryzen
            cpu_data['temperature'] = temps['k10temp'][0].current
        elif 'cpu_thermal' in temps:  # Some laptops
            cpu_data['temperature'] = temps['cpu_thermal'][0].current
        else:
            cpu_data['temperature'] = None
    except:
        cpu_data['temperature'] = None
    
    # CPU Frequency
    freq = psutil.cpu_freq()
    cpu_data['frequency_current'] = freq.current if freq else None
    cpu_data['frequency_max'] = freq.max if freq else None
    
    # CPU Usage
    cpu_data['usage_percent'] = psutil.cpu_percent(interval=0.5)
    cpu_data['usage_per_core'] = psutil.cpu_percent(interval=0.5, percpu=True)
    
    # CPU Count
    cpu_data['cores'] = psutil.cpu_count(logical=False)
    cpu_data['threads'] = psutil.cpu_count(logical=True)
    
    return cpu_data

# Function to get GPU data (NVIDIA only for now)
def get_gpu_data():
    """Get NVIDIA GPU data"""
    
    if not NVIDIA_AVAILABLE:
        return None
    
    try:
        gpu_data = {}
        
        # GPU Name
        gpu_data['name'] = pynvml.nvmlDeviceGetName(gpu_handle)
        
        # Temperature
        gpu_data['temperature'] = pynvml.nvmlDeviceGetTemperature(
            gpu_handle, pynvml.NVML_TEMPERATURE_GPU
        )
        
        # Power
        gpu_data['power_draw'] = pynvml.nvmlDeviceGetPowerUsage(gpu_handle) / 1000
        gpu_data['power_limit'] = pynvml.nvmlDeviceGetPowerManagementLimit(gpu_handle) / 1000
        
        # Utilization
        util = pynvml.nvmlDeviceGetUtilizationRates(gpu_handle)
        gpu_data['gpu_usage'] = util.gpu
        gpu_data['memory_usage'] = util.memory
        
        # Memory
        mem = pynvml.nvmlDeviceGetMemoryInfo(gpu_handle)
        gpu_data['vram_used_gb'] = mem.used / (1024**3)
        gpu_data['vram_total_gb'] = mem.total / (1024**3)
        gpu_data['vram_percent'] = (mem.used / mem.total) * 100
        
        # Clock speeds
        gpu_data['graphics_clock'] = pynvml.nvmlDeviceGetClockInfo(
            gpu_handle, pynvml.NVML_CLOCK_GRAPHICS
        )
        gpu_data['memory_clock'] = pynvml.nvmlDeviceGetClockInfo(
            gpu_handle, pynvml.NVML_CLOCK_MEM
        )
        
        # Fan speed
        try:
            gpu_data['fan_speed'] = pynvml.nvmlDeviceGetFanSpeed(gpu_handle)
        except:
            gpu_data['fan_speed'] = None
        
        return gpu_data
    
    except Exception as e:
        st.error(f"GPU Error: {e}")
        return None

# Function to get RAM data
def get_ram_data():
    """Get RAM usage"""
    
    mem = psutil.virtual_memory()
    
    return {
        'total_gb': mem.total / (1024**3),
        'used_gb': mem.used / (1024**3),
        'available_gb': mem.available / (1024**3),
        'percent': mem.percent
    }

# Function to get disk data
def get_disk_data():
    """Get disk usage for all partitions"""
    
    partitions = psutil.disk_partitions()
    disk_data = []
    
    for partition in partitions:
        try:
            usage = psutil.disk_usage(partition.mountpoint)
            disk_data.append({
                'device': partition.device,
                'mountpoint': partition.mountpoint,
                'total_gb': usage.total / (1024**3),
                'used_gb': usage.used / (1024**3),
                'free_gb': usage.free / (1024**3),
                'percent': usage.percent
            })
        except:
            continue
    
    return disk_data

# Create placeholder for auto-refresh
placeholder = st.empty()

# Auto-refresh toggle
auto_refresh = st.sidebar.checkbox("Auto Refresh (5s)", value=True)

# Manual refresh button
if st.sidebar.button("🔄 Refresh Now"):
    st.rerun()

# Main monitoring loop
with placeholder.container():
    
    # Get all data
    cpu_data = get_cpu_data()
    gpu_data = get_gpu_data()
    ram_data = get_ram_data()
    disk_data = get_disk_data()
    
    # Current timestamp
    current_time = datetime.now().strftime("%H:%M:%S")
    
    # Update history
    st.session_state.history['timestamps'].append(current_time)
    st.session_state.history['cpu_temp'].append(cpu_data['temperature'] or 0)
    st.session_state.history['cpu_usage'].append(cpu_data['usage_percent'])
    st.session_state.history['ram_usage'].append(ram_data['percent'])
    
    if gpu_data:
        st.session_state.history['gpu_temp'].append(gpu_data['temperature'])
        st.session_state.history['gpu_usage'].append(gpu_data['gpu_usage'])
    
    # Keep only last 20 data points
    if len(st.session_state.history['timestamps']) > 20:
        for key in st.session_state.history:
            st.session_state.history[key] = st.session_state.history[key][-20:]
    
    # ============ CPU SECTION ============
    st.header("🔧 CPU Monitoring")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        if cpu_data['temperature']:
            temp_color = "normal"
            if cpu_data['temperature'] > 80:
                temp_color = "inverse"
            elif cpu_data['temperature'] > 70:
                temp_color = "off"
            
            st.metric(
                "CPU Temperature", 
                f"{cpu_data['temperature']:.1f}°C",
                delta=None
            )
        else:
            st.metric("CPU Temperature", "N/A")
    
    with col2:
        usage_delta = None
        if len(st.session_state.history['cpu_usage']) > 1:
            usage_delta = cpu_data['usage_percent'] - st.session_state.history['cpu_usage'][-2]
        
        st.metric(
            "CPU Usage", 
            f"{cpu_data['usage_percent']:.1f}%",
            delta=f"{usage_delta:.1f}%" if usage_delta else None
        )
    
    with col3:
        if cpu_data['frequency_current']:
            st.metric(
                "CPU Frequency", 
                f"{cpu_data['frequency_current']:.0f} MHz"
            )
        else:
            st.metric("CPU Frequency", "N/A")
    
    with col4:
        st.metric(
            "CPU Cores/Threads", 
            f"{cpu_data['cores']} / {cpu_data['threads']}"
        )
    
    # CPU Usage per core
    if cpu_data['usage_per_core']:
        st.subheader("CPU Core Usage")
        core_cols = st.columns(min(8, len(cpu_data['usage_per_core'])))
        for i, (col, usage) in enumerate(zip(core_cols, cpu_data['usage_per_core'])):
            with col:
                st.metric(f"Core {i}", f"{usage:.0f}%")
    
    # CPU Temperature Chart
    if cpu_data['temperature']:
        fig_cpu_temp = go.Figure()
        fig_cpu_temp.add_trace(go.Scatter(
            x=st.session_state.history['timestamps'],
            y=st.session_state.history['cpu_temp'],
            mode='lines+markers',
            name='CPU Temp',
            line=dict(color='red', width=2)
        ))
        fig_cpu_temp.update_layout(
            title="CPU Temperature History",
            xaxis_title="Time",
            yaxis_title="Temperature (°C)",
            height=250
        )
        st.plotly_chart(fig_cpu_temp, use_container_width=True)
    
    st.markdown("---")
    
    # ============ GPU SECTION ============
    if gpu_data:
        st.header("🎮 GPU Monitoring")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            temp_color = "normal"
            if gpu_data['temperature'] > 80:
                temp_color = "inverse"
            elif gpu_data['temperature'] > 70:
                temp_color = "off"
            
            st.metric("GPU Temperature", f"{gpu_data['temperature']}°C")
        
        with col2:
            st.metric("GPU Usage", f"{gpu_data['gpu_usage']}%")
        
        with col3:
            st.metric(
                "Power Draw", 
                f"{gpu_data['power_draw']:.1f}W / {gpu_data['power_limit']:.1f}W"
            )
        
        with col4:
            if gpu_data['fan_speed']:
                st.metric("Fan Speed", f"{gpu_data['fan_speed']}%")
            else:
                st.metric("Fan Speed", "N/A")
        
        # VRAM Usage
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(
                "VRAM Usage", 
                f"{gpu_data['vram_used_gb']:.2f}GB / {gpu_data['vram_total_gb']:.2f}GB"
            )
        
        with col2:
            st.metric("Graphics Clock", f"{gpu_data['graphics_clock']} MHz")
        
        with col3:
            st.metric("Memory Clock", f"{gpu_data['memory_clock']} MHz")
        
        # VRAM Progress Bar
        st.progress(gpu_data['vram_percent'] / 100)
        
        # GPU Charts
        col1, col2 = st.columns(2)
        
        with col1:
            fig_gpu_temp = go.Figure()
            fig_gpu_temp.add_trace(go.Scatter(
                x=st.session_state.history['timestamps'],
                y=st.session_state.history['gpu_temp'],
                mode='lines+markers',
                name='GPU Temp',
                line=dict(color='green', width=2)
            ))
            fig_gpu_temp.update_layout(
                title="GPU Temperature History",
                xaxis_title="Time",
                yaxis_title="Temperature (°C)",
                height=250
            )
            st.plotly_chart(fig_gpu_temp, use_container_width=True)
        
        with col2:
            fig_gpu_usage = go.Figure()
            fig_gpu_usage.add_trace(go.Scatter(
                x=st.session_state.history['timestamps'],
                y=st.session_state.history['gpu_usage'],
                mode='lines+markers',
                name='GPU Usage',
                line=dict(color='blue', width=2)
            ))
            fig_gpu_usage.update_layout(
                title="GPU Usage History",
                xaxis_title="Time",
                yaxis_title="Usage (%)",
                height=250
            )
            st.plotly_chart(fig_gpu_usage, use_container_width=True)
        
        st.markdown("---")
    
    else:
        st.info("⚠️ No NVIDIA GPU detected. GPU monitoring not available.")
        st.markdown("---")
    
    # ============ RAM SECTION ============
    st.header("💾 RAM Monitoring")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(
            "RAM Usage", 
            f"{ram_data['used_gb']:.2f}GB / {ram_data['total_gb']:.2f}GB"
        )
    
    with col2:
        st.metric("RAM Percentage", f"{ram_data['percent']:.1f}%")
    
    with col3:
        st.metric("Available RAM", f"{ram_data['available_gb']:.2f}GB")
    
    # RAM Progress Bar
    st.progress(ram_data['percent'] / 100)
    
    # RAM Usage Chart
    fig_ram = go.Figure()
    fig_ram.add_trace(go.Scatter(
        x=st.session_state.history['timestamps'],
        y=st.session_state.history['ram_usage'],
        mode='lines+markers',
        name='RAM Usage',
        line=dict(color='purple', width=2),
        fill='tozeroy'
    ))
    fig_ram.update_layout(
        title="RAM Usage History",
        xaxis_title="Time",
        yaxis_title="Usage (%)",
        height=250
    )
    st.plotly_chart(fig_ram, use_container_width=True)
    
    st.markdown("---")
    
    # ============ DISK SECTION ============
    st.header("💿 Disk Monitoring")
    
    for disk in disk_data:
        st.subheader(f"📁 {disk['device']} ({disk['mountpoint']})")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(
                "Total Space", 
                f"{disk['total_gb']:.2f}GB"
            )
        
        with col2:
            st.metric(
                "Used Space", 
                f"{disk['used_gb']:.2f}GB ({disk['percent']:.1f}%)"
            )
        
        with col3:
            st.metric(
                "Free Space", 
                f"{disk['free_gb']:.2f}GB"
            )
        
        # Disk usage progress bar
        st.progress(disk['percent'] / 100)
    
    st.markdown("---")
    
    # ============ SYSTEM INFO ============
    st.header("ℹ️ System Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write(f"**Platform:** {psutil.os.name}")
        st.write(f"**Boot Time:** {datetime.fromtimestamp(psutil.boot_time()).strftime('%Y-%m-%d %H:%M:%S')}")
    
    with col2:
        if gpu_data:
            st.write(f"**GPU:** {gpu_data['name']}")
        st.write(f"**CPU Cores:** {cpu_data['cores']} physical, {cpu_data['threads']} logical")
    
    st.markdown("---")
    st.caption(f"Last updated: {current_time}")

# Auto-refresh
if auto_refresh:
    time.sleep(5)
    st.rerun()