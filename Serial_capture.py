"""
Run this ONCE before launching the dashboard.
It listens to the ESP32-C3 over USB serial, captures the CSV data,
and saves it as  esp32_signal.csv  in the same folder.
Usage:
    python serial_capture.py COM5     # Windows — specify port
    python serial_capture.py /dev/ttyUSB0  # Linux/Mac
"""
import serial
import serial.tools.list_ports
import sys
import os
import time
BAUD_RATE   = 115200
OUTPUT_FILE = "esp32_signal.csv"
#Auto-detect ESP32 port
def find_esp32_port():
    ports = serial.tools.list_ports.comports()
    for p in ports:
        desc = (p.description or "").lower()
        if any(k in desc for k in ["cp210", "ch340", "ftdi", "usb serial", "uart"]):
            return p.device
    if ports:
        return ports[0].device
    return None
def main():
    port = sys.argv[1] if len(sys.argv) > 1 else find_esp32_port()
    if not port:
        print("[ERROR] No serial port found. Connect your ESP32-C3 via USB.")
        input("Press Enter to exit...")
        return
    print(f"[INFO]  Connecting to {port} at {BAUD_RATE} baud...")
    try:
        ser = serial.Serial(port, BAUD_RATE, timeout=10)
        time.sleep(2)  # wait for ESP32 to reboot after connect
    except Exception as e:
        print(f"[ERROR] Could not open port {port}: {e}")
        input("Press Enter to exit...")
        return
    print(f"[INFO]  Waiting for ESP32 signal...")
    lines       = []
    header_seen = False
    started     = False
    while True:
        try:
            raw = ser.readline().decode("utf-8", errors="ignore").strip()
        except Exception:
            break
        if not raw:
            continue
        print(f"[SERIAL] {raw}")
        if raw == "STATUS:CONNECTED":
            print("[INFO]  ESP32 connected. Waiting for sampling to start...")
            continue
        if raw == "STATUS:SAMPLING":
            print("[INFO]  ESP32 is sampling... capturing data...")
            started = True
            continue
        if raw == "STATUS:DONE":
            print("[INFO]  Sampling complete.")
            break
        if started:
            if not header_seen and raw.startswith("time"):
                lines.append(raw)
                header_seen = True
            elif header_seen and "," in raw:
                lines.append(raw)
    ser.close()
    if len(lines) < 2:
        print("[ERROR] Not enough data captured. Check ESP32 wiring and code.")
        input("Press Enter to exit...")
        return
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), OUTPUT_FILE)
    with open(out_path, "w") as f:
        f.write("\n".join(lines))
    print(f"\n[DONE]  Saved {len(lines)-1} samples → {out_path}")
    print("[DONE]  Now launch the dashboard:  streamlit run app.py")
    input("Press Enter to exit...")
if __name__ == "__main__":
    main()