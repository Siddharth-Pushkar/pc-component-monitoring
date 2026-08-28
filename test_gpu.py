import pynvml

try:
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    
    gpu_name = pynvml.nvmlDeviceGetName(handle)
    temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
    
    print(f"✅ GPU Detected: {gpu_name}")
    print(f"✅ Temperature: {temp}°C")
    
    pynvml.nvmlShutdown()
    
except Exception as e:
    print(f"❌ Error: {e}")