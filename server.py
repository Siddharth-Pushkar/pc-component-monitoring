import serial
import serial.tools.list_ports
import threading
import time
from flask import Flask, jsonify
from flask_cors import CORS
from datetime import datetime
import re

app = Flask(__name__)
CORS(app)

# ── Config ────────────────────────────────────────────────────────────────────
COM_PORT  = "COM3"     # Change this to your ESP32 COM port
BAUD_RATE = 115200

# ── Shared state ──────────────────────────────────────────────────────────────
data_store = {
    "current":   0.0,
    "timestamp": None,
    "history":   [],   # last 200 readings
    "connected": False,
    "error":     None
}
lock = threading.Lock()

# ── Serial reader thread ──────────────────────────────────────────────────────
def read_serial():
    while True:
        try:
            print(f"[server] Connecting to {COM_PORT} at {BAUD_RATE} baud...")
            with serial.Serial(COM_PORT, BAUD_RATE, timeout=2) as ser:
                with lock:
                    data_store["connected"] = True
                    data_store["error"]     = None
                print(f"[server] Connected to {COM_PORT}")

                while True:
                    line = ser.readline().decode("utf-8", errors="ignore").strip()
                    if not line:
                        continue

                    # Parse "Current: 0.23 A" or just a raw float
                    match = re.search(r"[-+]?\d*\.?\d+", line)
                    if match:
                        value = float(match.group())
                        ts    = datetime.now().strftime("%H:%M:%S")
                        with lock:
                            data_store["current"]   = value
                            data_store["timestamp"] = ts
                            data_store["history"].append({"t": ts, "a": value})
                            if len(data_store["history"]) > 200:
                                data_store["history"] = data_store["history"][-200:]
                        print(f"[server] {ts}  {value:.3f} A")

        except serial.SerialException as e:
            with lock:
                data_store["connected"] = False
                data_store["error"]     = str(e)
            print(f"[server] Serial error: {e} — retrying in 3s...")
            time.sleep(3)

        except Exception as e:
            with lock:
                data_store["connected"] = False
                data_store["error"]     = str(e)
            print(f"[server] Unexpected error: {e} — retrying in 3s...")
            time.sleep(3)

# ── API routes ────────────────────────────────────────────────────────────────
@app.route("/current")
def get_current():
    with lock:
        return jsonify({
            "current":   data_store["current"],
            "timestamp": data_store["timestamp"],
            "connected": data_store["connected"],
            "error":     data_store["error"]
        })

@app.route("/history")
def get_history():
    with lock:
        return jsonify(data_store["history"])

@app.route("/status")
def get_status():
    with lock:
        return jsonify({
            "connected": data_store["connected"],
            "com_port":  COM_PORT,
            "baud_rate": BAUD_RATE,
            "error":     data_store["error"],
            "readings":  len(data_store["history"])
        })

@app.route("/ports")
def list_ports():
    ports = [p.device for p in serial.tools.list_ports.comports()]
    return jsonify(ports)

# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # List available ports on startup
    ports = [p.device for p in serial.tools.list_ports.comports()]
    print(f"[server] Available COM ports: {ports}")
    print(f"[server] Using: {COM_PORT}")

    # Start serial reader in background thread
    t = threading.Thread(target=read_serial, daemon=True)
    t.start()

    # Start Flask
    print("[server] API running at http://localhost:5050")
    app.run(host="0.0.0.0", port=5050, debug=False)
