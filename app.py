import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import os
import sys
import time as _time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from emi_simulator import (load_signal,generate_time,compute_fft,emi_metric,detect_emi,analyze,apply_mitigation,compute_reduction,ai_optimize,add_parasitics,
    MITIGATION_METHODS,
    METHOD_DETAILS,
)
st.set_page_config(page_title="EMI Digital Twin", page_icon="⚡", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');
html, body, [class*="css"] { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; background: #0b1120; color: #FFFFFF; font-size: 15px; }
.stMainBlockContainer .stMarkdown p, .stMainBlockContainer .stMarkdown span, .stMainBlockContainer .stMarkdown li,
.stMainBlockContainer .stMarkdown ol, .stMainBlockContainer .stMarkdown ul, .stMainBlockContainer .stMarkdown label,
.stMainBlockContainer .stMarkdown strong, .stMainBlockContainer .stMarkdown b, .stMainBlockContainer .stMarkdown em,
.stMainBlockContainer .stMarkdown i, .stMainBlockContainer .stCaption p, .stMainBlockContainer .stRadio label,
.stMainBlockContainer .stRadio p, .stMainBlockContainer .stRadio span, .stMainBlockContainer .stCheckbox label,
.stMainBlockContainer .stCheckbox span, .stMainBlockContainer .stSelectbox label, .stMainBlockContainer .stSlider label,
.stMainBlockContainer .stProgress p, .stMainBlockContainer .stProgress span,
section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] label { color: #FFFFFF !important; }
div[data-testid="stFileUploader"] p, div[data-testid="stFileUploader"] span,
div[data-testid="stFileUploader"] label, div[data-testid="stFileUploader"] small,
div[data-testid="stFileUploader"] section, div[data-testid="stFileUploader"] button { color: #0b1120 !important; }
div[data-testid="stFileUploader"] button[kind="secondary"] { color: #0b1120 !important; }
code { background: rgba(255,255,255,0.1) !important; color: #38bdf8 !important; padding: 2px 5px !important; border-radius: 4px !important; font-size: 0.9em !important; }
.stCodeBlock, .stCodeBlock p, .stCodeBlock span, .stCodeBlock code { color: #e2e8f0 !important; background: #1e293b !important; }
.stAlert p, .stAlert span, .stAlert div, .stAlert li { color: #FFFFFF !important; }
.stApp { background: linear-gradient(145deg, #0b1120 0%, #111827 50%, #0f172a 100%); }
section[data-testid="stSidebar"] { background: linear-gradient(180deg, #111827 0%, #0f172a 100%) !important; border-right: 1px solid rgba(56,189,248,0.08) !important; }
section[data-testid="stSidebar"] .stMarkdown h2, section[data-testid="stSidebar"] .stMarkdown h3,
section[data-testid="stSidebar"] header { color: #FFFFFF !important; font-family: 'Inter', sans-serif !important; font-weight: 600 !important; }
section[data-testid="stSidebar"] .stSlider label, section[data-testid="stSidebar"] .stCheckbox label,
section[data-testid="stSidebar"] .stSelectSlider label { color: #FFFFFF !important; font-size: 15px !important; font-weight: 500 !important; }
section[data-testid="stSidebar"] .stCaption p, section[data-testid="stSidebar"] small { color: #FFFFFF !important; font-size: 14px !important; }
section[data-testid="stSidebar"] hr { border-color: rgba(56,189,248,0.08) !important; margin: 1.2rem 0 !important; }
.metric-card { background: linear-gradient(135deg, rgba(30,41,59,0.85) 0%, rgba(15,23,42,0.95) 100%); border: 1px solid rgba(56,189,248,0.1); border-radius: 16px; padding: 22px 20px 18px 20px; text-align: center; margin-bottom: 8px; backdrop-filter: blur(12px); transition: all 0.3s cubic-bezier(0.4,0,0.2,1); position: relative; overflow: hidden; }
.metric-card::before { content: ''; position: absolute; top: 0; left: 0; right: 0; height: 3px; border-radius: 16px 16px 0 0; }
.metric-card:hover { transform: translateY(-3px); border-color: rgba(56,189,248,0.25); box-shadow: 0 8px 32px rgba(0,0,0,0.3), 0 0 20px rgba(56,189,248,0.08); }
.metric-card.severity-high::before { background: linear-gradient(90deg, #ef4444, #f87171); }
.metric-card.severity-medium::before { background: linear-gradient(90deg, #f59e0b, #fbbf24); }
.metric-card.severity-low::before { background: linear-gradient(90deg, #10b981, #34d399); }
.metric-card.severity-blue::before { background: linear-gradient(90deg, #3b82f6, #60a5fa); }
.metric-card.severity-high { border-color: rgba(239,68,68,0.2); background: linear-gradient(135deg, rgba(127,29,29,0.15) 0%, rgba(15,23,42,0.95) 100%); }
.metric-card.severity-medium { border-color: rgba(245,158,11,0.2); background: linear-gradient(135deg, rgba(120,53,15,0.15) 0%, rgba(15,23,42,0.95) 100%); }
.metric-card.severity-low { border-color: rgba(16,185,129,0.2); background: linear-gradient(135deg, rgba(6,78,59,0.15) 0%, rgba(15,23,42,0.95) 100%); }
.card-icon { font-size: 1.5rem; margin-bottom: 4px; filter: drop-shadow(0 0 8px rgba(56,189,248,0.3)); }
.card-label { font-size: 14px; color: #FFFFFF; text-transform: uppercase; letter-spacing: 2px; font-weight: 600; margin-top: 4px; }
.card-value { font-family: 'JetBrains Mono', monospace; font-size: 1.8rem; font-weight: 700; margin-top: 6px; text-shadow: 0 0 20px rgba(56,189,248,0.15); }
.card-sub { font-size: 13px; color: #ffffff; margin-top: 4px; font-weight: 400; }
.high { color: #f87171; } .medium { color: #fbbf24; } .low { color: #34d399; } .blue { color: #60a5fa; } .white { color: #FFFFFF; }
.sec { font-family: 'JetBrains Mono', monospace; font-size: 32px; color: #38bdf8; text-transform: uppercase; letter-spacing: 3px; border-bottom: 2px solid rgba(56,189,248,0.2); padding-bottom: 12px; margin: 40px 0 24px 0; font-weight: 700; }
.gcap { font-size: 15px; color: #FFFFFF; margin-top: 6px; margin-bottom: 14px; font-style: italic; line-height: 1.5; padding: 10px 16px; background: rgba(30,41,59,0.5); border-radius: 8px; border-left: 3px solid rgba(56,189,248,0.2); }
.ai-block { background: linear-gradient(135deg, rgba(30,58,95,0.3) 0%, rgba(15,23,42,0.6) 100%); border: 1px solid rgba(56,189,248,0.12); border-radius: 14px; padding: 20px 24px; margin: 14px 0; backdrop-filter: blur(8px); }
.ai-block h4 { color: #38bdf8; font-family: 'JetBrains Mono', monospace; margin: 0 0 10px 0; font-size: 20px; font-weight: 600; }
.ai-block p { color: #FFFFFF; font-size: 15px; line-height: 1.7; margin: 0 0 8px 0; }
.rank-row { display: flex; justify-content: space-between; align-items: center; padding: 10px 16px; border-bottom: 1px solid rgba(56,189,248,0.06); transition: background 0.2s ease; }
.rank-row:hover { background: rgba(56,189,248,0.04); }
.rank-row:last-child { border-bottom: none; }
.sev-banner { border-radius: 12px; padding: 14px 22px; margin: 10px 0 18px 0; display: flex; align-items: center; gap: 14px; font-weight: 600; font-size: 15px; backdrop-filter: blur(8px); }
.sev-banner.sev-high { background: linear-gradient(135deg, rgba(127,29,29,0.3) 0%, rgba(153,27,27,0.1) 100%); border: 1px solid rgba(239,68,68,0.25); color: #fca5a5; }
.sev-banner.sev-medium { background: linear-gradient(135deg, rgba(120,53,15,0.3) 0%, rgba(146,64,14,0.1) 100%); border: 1px solid rgba(245,158,11,0.25); color: #fde68a; }
.sev-banner.sev-low { background: linear-gradient(135deg, rgba(6,78,59,0.3) 0%, rgba(4,120,87,0.1) 100%); border: 1px solid rgba(16,185,129,0.25); color: #6ee7b7; }
.sev-banner-icon { font-size: 1.4rem; } .sev-banner-text { flex: 1; }
.stButton>button { background: linear-gradient(135deg, #2563eb 0%, #3b82f6 100%) !important; color: #ffffff !important; border: 1px solid rgba(59,130,246,0.3) !important; border-radius: 10px !important; font-family: 'Inter', sans-serif !important; font-weight: 600 !important; padding: 0.55rem 1.5rem !important; transition: all 0.3s ease !important; box-shadow: 0 4px 14px rgba(37,99,235,0.2) !important; }
.stButton>button:hover { transform: translateY(-1px) !important; box-shadow: 0 6px 20px rgba(37,99,235,0.35) !important; background: linear-gradient(135deg, #3b82f6 0%, #60a5fa 100%) !important; }
div[data-testid="stFileUploader"] { background: rgba(30,41,59,0.4) !important; border: 2px dashed rgba(56,189,248,0.2) !important; border-radius: 14px !important; transition: border-color 0.3s ease !important; }
div[data-testid="stFileUploader"]:hover { border-color: rgba(56,189,248,0.4) !important; }
.stTabs [data-baseweb="tab-list"] { gap: 0px; background: rgba(30,41,59,0.5); border-radius: 12px; padding: 4px; border: 1px solid rgba(56,189,248,0.08); }
.stTabs [data-baseweb="tab"] { height: 44px; background: transparent; border-radius: 10px; color: #FFFFFF; font-weight: 500; font-size: 15px; padding: 0 20px; transition: all 0.2s ease; }
.stTabs [data-baseweb="tab"]:hover { color: #ffffff; background: rgba(56,189,248,0.06); }
.stTabs [aria-selected="true"] { background: linear-gradient(135deg, rgba(37,99,235,0.2) 0%, rgba(56,189,248,0.1) 100%) !important; color: #ffffff !important; font-weight: 600; }
.stTabs [data-baseweb="tab-highlight"] { background-color: transparent !important; }
.stTabs [data-baseweb="tab-border"] { display: none; }
.stProgress > div > div > div { background: linear-gradient(90deg, #10b981, #fbbf24, #ef4444) !important; border-radius: 6px !important; }
.emi-table { border-collapse: collapse; background: rgba(30,41,59,0.6); border: 1px solid rgba(56,189,248,0.1); border-radius: 12px; width: 65%; overflow: hidden; }
.emi-table thead tr { background: rgba(15,23,42,0.8); }
.emi-table th { padding: 12px 18px; color: #FFFFFF; font-size: 13px; text-align: left; text-transform: uppercase; letter-spacing: 1.5px; font-weight: 600; }
.emi-table td { padding: 10px 18px; border-bottom: 1px solid rgba(56,189,248,0.05); }
.emi-table tr:last-child td { border-bottom: none; }
.emi-table tr:hover td { background: rgba(56,189,248,0.03); }
.stAlert { border-radius: 10px !important; }
.stDownloadButton > button { background: linear-gradient(135deg, rgba(30,41,59,0.8) 0%, rgba(15,23,42,0.9) 100%) !important; color: #38bdf8 !important; border: 1px solid rgba(56,189,248,0.2) !important; border-radius: 10px !important; font-weight: 600 !important; transition: all 0.3s ease !important; }
.stDownloadButton > button:hover { border-color: rgba(56,189,248,0.4) !important; box-shadow: 0 4px 14px rgba(56,189,248,0.15) !important; }
.stRadio > div { gap: 0.5rem; }
.stSelectbox label { color: #FFFFFF !important; font-size: 15px !important; }
[data-testid="stMetric"] { background: linear-gradient(135deg, rgba(30,41,59,0.7) 0%, rgba(15,23,42,0.85) 100%); border: 1px solid rgba(56,189,248,0.1); border-radius: 14px; padding: 16px 20px; }
[data-testid="stMetricLabel"] { color: #FFFFFF !important; font-size: 14px !important; text-transform: uppercase; letter-spacing: 1.5px; font-weight: 600 !important; }
[data-testid="stMetricValue"] { color: #FFFFFF !important; font-family: 'JetBrains Mono', monospace !important; font-weight: 700 !important; }
[data-testid="stMetricDelta"] { font-size: 0.72rem !important; }
.header-banner { background: linear-gradient(135deg, rgba(30,58,95,0.4) 0%, rgba(15,23,42,0.8) 100%); border: 1px solid rgba(56,189,248,0.12); border-left: 4px solid #3b82f6; padding: 24px 32px; margin-bottom: 24px; border-radius: 16px; backdrop-filter: blur(12px); position: relative; overflow: hidden; }
.header-banner::after { content: ''; position: absolute; top: -50%; right: -20%; width: 300px; height: 300px; background: radial-gradient(circle, rgba(56,189,248,0.04) 0%, transparent 70%); pointer-events: none; }
.header-title { font-family: 'JetBrains Mono', monospace; color: #38bdf8; font-size: 42px; font-weight: 800; letter-spacing: 1.5px; }
.header-subtitle { color: #FFFFFF; font-size: 20px; margin-top: 8px; font-weight: 400; line-height: 1.5; }
.sidebar-section { display: flex; align-items: center; gap: 8px; color: #FFFFFF; font-family: 'Inter', sans-serif; font-weight: 600; font-size: 16px; margin-bottom: 6px; padding: 8px 0; }
.sidebar-section-icon { font-size: 1.1rem; filter: drop-shadow(0 0 6px rgba(56,189,248,0.3)); }
.sidebar-helper { font-size: 14px; color: #FFFFFF; margin-top: -4px; margin-bottom: 10px; line-height: 1.4; font-style: italic; }
code { font-family: 'JetBrains Mono', monospace !important; }

/* Hardware banner styles */
.hw-banner-connected { background: linear-gradient(135deg, rgba(6,78,59,0.4) 0%, rgba(4,120,87,0.2) 100%); border: 1px solid rgba(16,185,129,0.35); border-left: 4px solid #10b981; border-radius: 14px; padding: 18px 26px; margin: 12px 0 20px 0; display: flex; align-items: center; gap: 16px; }
.hw-banner-sampling { background: linear-gradient(135deg, rgba(30,58,95,0.5) 0%, rgba(15,23,42,0.8) 100%); border: 1px solid rgba(56,189,248,0.3); border-left: 4px solid #38bdf8; border-radius: 14px; padding: 18px 26px; margin: 12px 0 20px 0; }
.hw-banner-done { background: linear-gradient(135deg, rgba(6,78,59,0.4) 0%, rgba(4,120,87,0.15) 100%); border: 1px solid rgba(16,185,129,0.3); border-left: 4px solid #34d399; border-radius: 14px; padding: 18px 26px; margin: 12px 0 20px 0; }
.hw-title { font-family: 'JetBrains Mono', monospace; font-size: 18px; font-weight: 700; color: #34d399; }
.hw-sub { font-size: 14px; color: #FFFFFF; margin-top: 4px; }
</style>
""", unsafe_allow_html=True)

# ── COLOUR PALETTE
BG    = "#0B1220"
PANEL = "#0B1220"
GRID  = "#1e293b"
CR    = "#f87171"
CG    = "#34d399"
CY    = "#fbbf24"
CP    = "#a78bfa"

def sax(ax, title="", xl="", yl=""):
    ax.set_facecolor(PANEL)
    ax.tick_params(colors="#FFFFFF", labelsize=15)
    for s in ax.spines.values(): s.set_edgecolor(GRID)
    ax.grid(True, color=GRID, linewidth=0.5, alpha=0.5)
    if title: ax.set_title(title, color="#38bdf8", fontsize=22, pad=15, fontfamily="monospace", fontweight='bold')
    if xl:    ax.set_xlabel(xl, color="#FFFFFF", fontsize=18, labelpad=10)
    if yl:    ax.set_ylabel(yl, color="#FFFFFF", fontsize=18, labelpad=10)

# HARDWARE DETECTION
ESP32_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "esp32_signal.csv")
def check_esp32_file():
    """Returns (exists: bool, mtime: float or None)"""
    if os.path.exists(ESP32_CSV):
        return True, os.path.getmtime(ESP32_CSV)
    return False, None
with st.container():
    st.markdown("""
    <div class="header-banner">
    <div class="header-title">⚡ EMI Digital Twin — Simulation & Prediction</div>
    <div class="header-subtitle">
    Upload your circuit signal — or connect the ESP32-C3 hardware for live capture.
    </div></div>""", unsafe_allow_html=True)

hw_file_exists, hw_mtime = check_esp32_file()
# Session state — track if we already loaded this file
if "hw_loaded_mtime" not in st.session_state:
    st.session_state.hw_loaded_mtime = None
if "hw_signal_ready" not in st.session_state:
    st.session_state.hw_signal_ready = False

hw_is_fresh = (
    hw_file_exists and
    hw_mtime != st.session_state.hw_loaded_mtime
)

if hw_file_exists:
    if hw_is_fresh:
        st.markdown("""
        <div class='hw-banner-done'>
          <div>
            <div class='hw-title'>🟢 ESP32 Hardware Signal Detected</div>
            <div class='hw-sub'>
              A captured signal file from your ESP32-C3 has been found —
              <strong>esp32_signal.csv</strong>. Click the button below to load it directly.
            </div>
          </div>
        </div>""", unsafe_allow_html=True)
        if st.button("⚡ Load ESP32 Hardware Signal", type="primary"):
            st.session_state.hw_loaded_mtime = hw_mtime
            st.session_state.hw_signal_ready = True
            st.rerun()
    else:
        st.markdown("""
        <div class='hw-banner-connected'>
          <div>
            <div class='hw-title'>✅ Hardware Signal Loaded</div>
            <div class='hw-sub'>Analysing live capture from ESP32-C3 — <strong>esp32_signal.csv</strong></div>
          </div>
        </div>""", unsafe_allow_html=True)
else:
    st.markdown("""
    <div class='hw-banner-sampling'>
      <div>
        <div class='hw-title'>🔌 Hardware Not Connected</div>
        <div class='hw-sub'>
          To use ESP32-C3 hardware capture: run <code>python serial_capture.py</code> first,
          then reload this page. Or upload a CSV file manually below.
        </div>
      </div>
    </div>""", unsafe_allow_html=True)

#SIGNAL UPLOAD
with st.container():
    st.markdown('<div class="sec">Load Your Signal</div>', unsafe_allow_html=True)
    # If hardware signal was loaded via button, skip uploader
    if st.session_state.hw_signal_ready and hw_file_exists:
        st.info("📡 Using live ESP32 hardware capture. To switch to a file upload, click **Clear Hardware Signal** below.")
        if st.button("🗑 Clear Hardware Signal"):
            st.session_state.hw_signal_ready = False
            st.session_state.hw_loaded_mtime = None
            st.rerun()
        uploaded_file = None
        use_hw_signal = True
    else:
        use_hw_signal = False
        st.markdown(
            "Upload a CSV or TXT file exported from your circuit simulator (LTspice) or oscilloscope. "
            "The file should have two columns — time and voltage. Single-column voltage data is also accepted."
        )
        up_col, fmt_col = st.columns([1.6, 1])
        with up_col:
            uploaded_file = st.file_uploader("", type=["csv", "txt"], label_visibility="collapsed")
        with fmt_col:
            st.code("# Example format\ntime_us,voltage\n0.0,0.00\n0.5,1.12\n1.0,0.98", language="text")

#SIDEBAR
with st.sidebar:
    if hw_file_exists:
        st.markdown(
            "<div style='background:rgba(6,78,59,0.3);border:1px solid rgba(16,185,129,0.3);"
            "border-radius:8px;padding:8px 14px;margin-bottom:12px;text-align:center;"
            "font-size:13px;color:#34d399;font-weight:600;'>🟢 ESP32 Signal Available</div>",
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            "<div style='background:rgba(30,41,59,0.4);border:1px solid rgba(56,189,248,0.1);"
            "border-radius:8px;padding:8px 14px;margin-bottom:12px;text-align:center;"
            "font-size:13px;color:#94a3b8;font-weight:500;'>⚪ No Hardware Connected</div>",
            unsafe_allow_html=True
        )
    st.markdown('<div class="sidebar-section"><span class="sidebar-section-icon">⚙️</span> Sampling Rate</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-helper">Set this to match the sampling rate of your signal file.</div>', unsafe_allow_html=True)
    # If using ESP32 hardware, default to 1000 Hz
    default_sr = 1000 if use_hw_signal else 5000
    sampling_rate = st.slider("Sampling Rate (Hz)", 1000, 100000, default_sr, step=500)
    st.markdown("---")
    st.markdown('<div class="sidebar-section"><span class="sidebar-section-icon">🔬</span> Parasitic Injection</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-helper">Enable this to add simulated PCB parasitic effects — ringing, trace inductance, and noise.</div>', unsafe_allow_html=True)
    enable_p = st.checkbox("Inject Parasitic EMI", value=False)
    if enable_p:
        para_L = st.select_slider("Trace Inductance (µH)", [0.1, 0.5, 1.0, 2.0, 5.0], value=1.0)
        para_C = st.select_slider("Pad Capacitance (pF)", [10, 50, 100, 200, 500], value=100)
        noise  = st.slider("Background Noise Level", 0.01, 0.20, 0.04, step=0.01)
    else:
        para_L, para_C, noise = 1.0, 100, 0.04

    st.markdown("---")
    st.markdown('<div class="sidebar-section"><span class="sidebar-section-icon">🛡️</span> Filter Parameters</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-helper">These values are used in the Mitigation tab. Adjust them to tune your filter response.</div>', unsafe_allow_html=True)
    r_snubber = st.slider("Snubber R (Ω)", 1, 500, 10)
    c_snubber = st.slider("Snubber C (nF)", 1, 1000, 10)
    cutoff_hz = st.slider("LP Filter Cutoff (Hz)", 100, max(200, int(sampling_rate * 0.45)), int(sampling_rate * 0.2), step=50)
    st.caption(f"RC time constant: τ = {r_snubber * c_snubber * 1e-9 * 1e6:.2f} µs")

if not use_hw_signal and not uploaded_file:
    st.markdown("---")
    st.info("Upload a signal file above — or connect your ESP32-C3 and run serial_capture.py to get started.")
    st.stop()
with st.spinner("Reading signal file..."):
    try:
        if use_hw_signal:
            time_data, signal, non_uniform = load_signal(ESP32_CSV)
        else:
            time_data, signal, non_uniform = load_signal(uploaded_file)
    except Exception as e:
        st.error(f"Could not read file: {e}")
        st.stop()
if use_hw_signal:
    st.success("Live hardware signal loaded successfully")
else:
    st.success("File uploaded successfully")
if time_data is not None and non_uniform:
    st.warning(
        "The time column in your file has uneven spacing between samples. "
        "FFT results may be slightly inaccurate. For the best results, export your data "
        "with a fixed time step."
    )

t = time_data if time_data is not None else generate_time(signal, sampling_rate)
if enable_p:
    signal = add_parasitics(signal, t, para_L * 1e-6, para_C * 1e-12, noise)

#CORE ANALYSIS
xf, yf, yf_db = compute_fft(signal, sampling_rate)
peaks, _       = detect_emi(yf)
analysis       = analyze(xf, yf, peaks)
sev            = analysis['severity']
dom            = analysis['dominant_freq']
fstr           = f"{dom/1e3:.2f} kHz" if dom >= 1000 else f"{dom:.1f} Hz"
max_amp        = np.max(np.abs(signal))
#METRICS BAR
with st.container():
    st.markdown('<div class="sec">Signal Overview</div>', unsafe_allow_html=True)
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Dominant Frequency", fstr)
    m2.metric("Peak Amplitude",     f"{max_amp:.4f} V")
    m3.metric("EMI Energy",         f"{analysis['emi_energy']:.6f}")
    m4.metric("Peaks Found",        str(analysis['num_peaks']))
    m5.metric("Severity",           sev, delta=f"SNR: {analysis['snr_ratio']:.1f}x", delta_color="inverse")
st.markdown("---")

with st.container():
    st.markdown("### Signal Diagnostic Summary")
    sev_cls  = {"CRITICAL": "high",          "HIGH": "high",          "MEDIUM": "medium",         "LOW": "low"}[sev]
    sev_card = {"CRITICAL": "severity-high", "HIGH": "severity-high", "MEDIUM": "severity-medium", "LOW": "severity-low"}[sev]
    sev_icon = {"CRITICAL": "🛑",             "HIGH": "🔴",            "MEDIUM": "🟡",             "LOW": "🟢"}[sev]
    c1, c2, c3, c4 = st.columns(4)
    for col, (lbl, val, sub, cls, icon, card_cls) in zip([c1, c2, c3, c4], [
        ("EMI Severity", f"{sev_icon} {sev}",   "overall rating",     sev_cls, "⚠️", sev_card),
        ("Peak Power",   f"{np.max(yf):.4f}",    "strongest frequency","blue",  "📡", "severity-blue"),
        ("Noise Floor",  f"{np.mean(yf):.4f}",   "average noise level","blue",  "📊", "severity-blue"),
        ("Risk Level",   f"{'HIGH' if sev in ['CRITICAL','HIGH'] else sev}", "action required", sev_cls, "⚡", sev_card),
    ]):
        col.markdown(f"""<div class='metric-card {card_cls}'>
        <div class='card-icon'>{icon}</div><div class='card-label'>{lbl}</div>
        <div class='card-value {cls}'>{val}</div><div class='card-sub'>{sub}</div></div>""", unsafe_allow_html=True)


sev_msg = {
    "CRITICAL": "The EMI levels in this signal are severe. Immediate action is needed — consider shielding, filtering, or layout changes.",
    "HIGH":     "EMI levels are above acceptable limits. Mitigation should be applied before this circuit goes into use.",
    "MEDIUM":   "Some interference is present. It may not cause immediate problems, but mitigation is worth considering.",
    "LOW":      "The signal looks clean. EMI levels are within acceptable limits.",
}
sev_banner_cls = {"CRITICAL": "sev-high", "HIGH": "sev-high", "MEDIUM": "sev-medium", "LOW": "sev-low"}[sev]
st.markdown(f"""<div class='sev-banner {sev_banner_cls}'>
    <span class='sev-banner-icon'>{sev_icon}</span>
    <span class='sev-banner-text'><strong>{sev}</strong> — {sev_msg[sev]}</span>
</div>""", unsafe_allow_html=True)

prog_val = {"CRITICAL": 1.0, "HIGH": 0.85, "MEDIUM": 0.55, "LOW": 0.2}[sev]
st.progress(prog_val, text=f"EMI Level: {sev}")

tab1, tab2, tab3, tab4 = st.tabs(["📈Time Domain", "📡FFT Spectrum", "🛡️ Mitigation", "🤖 AI Optimization"])
n = min(1000, len(signal))
with tab1:
    st.markdown('<div class="sec">Time Domain View</div>', unsafe_allow_html=True)
    st.markdown(
        "This tab shows your signal as it would appear on an oscilloscope. "
        "Sharp spikes and ringing at the switching edges are the main sources of EMI. "
        "The second graph shows how often these fast transitions occur."
    )
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor(BG)

    sax(a1, "VOLTAGE WAVEFORM", "Time (s)", "Amplitude (V)")
    a1.plot(t[:n], signal[:n], color="#22D3EE", linewidth=2.2, alpha=0.95)
    a1.fill_between(t[:n], signal[:n], alpha=0.15, color="#22D3EE")

    sig_clean    = signal[np.isfinite(signal)]
    dvdt         = np.abs(np.diff(sig_clean, prepend=sig_clean[0]))
    spike_thresh = np.mean(dvdt) + 2 * np.std(dvdt)
    n_spikes     = int(np.sum(dvdt > spike_thresh))
    sax(a2, f"SWITCHING TRANSIENTS  —  {n_spikes} spike(s) detected", "|dV/dt| per sample", "Count")
    a2.hist(dvdt, bins=50, color="#3B82F6", alpha=0.85, edgecolor="#1E3A5F", linewidth=0.5)
    a2.axvline(spike_thresh, color=CR, linestyle='--', linewidth=1.5, alpha=0.9, label=f'EMI threshold: {spike_thresh:.3f}')
    a2.axvline(np.mean(dvdt), color=CY, linestyle=':', linewidth=1.2, alpha=0.8, label=f'Average: {np.mean(dvdt):.3f}')
    a2.legend(facecolor=PANEL, labelcolor="#FFFFFF", fontsize=12, edgecolor=GRID, loc='upper right')

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()
    st.markdown("<div class='gcap'>Left: the raw waveform from your circuit. Right: how often fast voltage transitions happen — every sample above the red line is a switching event that contributes to EMI radiation.</div>", unsafe_allow_html=True)

# ── TAB 2
with tab2:
    st.markdown('<div class="sec">Frequency Spectrum</div>', unsafe_allow_html=True)
    st.markdown(
        "The FFT breaks your signal down into its individual frequency components. "
        "Each peak in the spectrum corresponds to a source of interference — "
        "the switching frequency, its harmonics, or parasitic resonances."
    )
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor(BG)

    sax(a1, "FREQUENCY SPECTRUM (LINEAR)", "Frequency (Hz)", "Amplitude (V)")
    a1.plot(xf, yf, color=CR, linewidth=0.9, alpha=0.9)
    a1.fill_between(xf, yf, alpha=0.06, color=CR)
    if len(peaks):
        a1.plot(xf[peaks], yf[peaks], 'x', color=CY, markersize=8, markeredgewidth=2.5, label="Interference peaks", zorder=5)
        for px, py in zip(xf[peaks][:5], yf[peaks][:5]):
            lbl = f"{px/1e3:.1f}k" if px >= 1000 else f"{px:.0f}"
            a1.annotate(lbl, (px, py), xytext=(5, 9), textcoords="offset points",
                        color=CY, fontsize=7.5, fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.2', facecolor=PANEL, edgecolor=CY, alpha=0.7))
    a1.legend(facecolor=PANEL, labelcolor="#FFFFFF", fontsize=12, edgecolor=GRID)

    sax(a2, "SPECTRUM IN dB", "Frequency (Hz)", "Magnitude (dB)")
    a2.plot(xf, yf_db, color=CR, linewidth=0.9, alpha=0.9, label="Signal")
    a2.axhline(-40, color=CY, linestyle='--', linewidth=1.0, alpha=0.8, label="–40 dB compliance limit")
    a2.fill_between(xf, yf_db, -120, where=yf_db > -40, alpha=0.08, color=CR)
    a2.legend(facecolor=PANEL, labelcolor="#FFFFFF", fontsize=12, edgecolor=GRID)

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()
    st.markdown("<div class='gcap'>Left: linear amplitude spectrum — taller peaks are stronger interference sources. Right: the same data in dB scale. Anything above the yellow –40 dB line exceeds the standard EMC compliance limit and needs to be reduced.</div>", unsafe_allow_html=True)

    if len(peaks):
        st.markdown('<div class="sec">Detected Interference Peaks</div>', unsafe_allow_html=True)
        peak_max = float(np.max(yf[peaks])) + 1e-12
        rows = ""
        for i, (f, a) in enumerate(zip(xf[peaks], yf[peaks])):
            fl  = f"{f/1e3:.2f} kHz" if f >= 1000 else f"{f:.1f} Hz"
            rel = a / peak_max
            ac  = "#f87171" if rel > 0.6 else "#fbbf24" if rel > 0.25 else "#34d399"
            sl  = "HIGH"    if rel > 0.6 else "MED"     if rel > 0.25 else "LOW"
            dot = "🔴"      if rel > 0.6 else "🟡"      if rel > 0.25 else "🟢"
            rows += (f"<tr><td style='padding:10px 18px;color:#FFFFFF;'>{dot} #{i+1}</td>"
                     f"<td style='padding:10px 18px;color:#60a5fa;font-family:\"JetBrains Mono\",monospace;font-size:0.85rem;'>{fl}</td>"
                     f"<td style='padding:10px 18px;color:{ac};font-family:\"JetBrains Mono\",monospace;font-size:0.85rem;'>{a:.5f}</td>"
                     f"<td style='padding:10px 18px;color:{ac};font-weight:600;'>{sl}</td></tr>")
        st.markdown(f"<table class='emi-table'><thead><tr><th>#</th><th>Frequency</th><th>Amplitude</th><th>Severity</th></tr></thead><tbody>{rows}</tbody></table>", unsafe_allow_html=True)

# ── TAB 3
with tab3:
    st.markdown('<div class="sec">Mitigation</div>', unsafe_allow_html=True)
    st.markdown(
        "Select a mitigation method from the list below and see how it affects your signal. "
        "Use the R, C, and cutoff sliders in the sidebar to fine-tune the filter parameters. "
        "If you're not sure which method to use, run the AI Optimization tab first — "
        "it will tell you the best option for your signal."
    )

    method = st.selectbox("Choose a mitigation method", MITIGATION_METHODS)

    if method != "None":
        d = METHOD_DETAILS[method]
        st.markdown(f"#### About: {method}")
        pc1, pc2, pc3 = st.columns(3)
        with pc1:
            st.success(f"What it does well\n\n{d['pros']}")
        with pc2:
            st.error(f"What to watch out for\n\n{d['cons']}")
        with pc3:
            st.warning(f"When to use this\n\n{d['best_when']}")

    filtered    = apply_mitigation(signal, method, sampling_rate, R=r_snubber, C=c_snubber * 1e-9, cutoff=cutoff_hz)
    xf2, yf2, _ = compute_fft(filtered, sampling_rate)
    _, red_pct  = compute_reduction(yf, yf2)

    fig = plt.figure(figsize=(14, 9), facecolor=BG)
    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.55, wspace=0.35)
    a1  = fig.add_subplot(gs[0, 0])
    a2  = fig.add_subplot(gs[0, 1])
    a3  = fig.add_subplot(gs[1, :])

    sax(a1, "BEFORE MITIGATION", "Time (s)", "Amplitude")
    a1.plot(t[:n], signal[:n], color=CR, linewidth=0.8, alpha=0.9)
    a1.fill_between(t[:n], signal[:n], alpha=0.05, color=CR)

    sax(a2, f"AFTER  —  {method}", "Time (s)", "Amplitude")
    a2.plot(t[:n], filtered[:n], color=CG, linewidth=0.9, alpha=0.95)
    a2.fill_between(t[:n], filtered[:n], alpha=0.06, color=CG)

    sax(a3, "SPECTRUM — BEFORE vs AFTER", "Frequency (Hz)", "Amplitude")
    a3.plot(xf,  yf,  color=CR, linewidth=0.9, alpha=0.8, label="Before")
    a3.plot(xf2, yf2, color=CG, linewidth=1.0,             label="After")
    a3.fill_between(xf, yf, yf2, where=yf > yf2, color=CG, alpha=0.12, label="EMI removed")
    a3.legend(facecolor=PANEL, labelcolor="#FFFFFF", fontsize=12, edgecolor=GRID)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()
    st.markdown("<div class='gcap'>The green shaded area in the spectrum shows the EMI that was successfully removed. A larger green area means better mitigation. The time-domain plots show how the waveform shape changes before and after.</div>", unsafe_allow_html=True)

    if red_pct >= 20:
        st.success(f"Good result — EMI reduced by {red_pct:.1f}% using {method}.")
    elif red_pct > 5:
        st.warning(f"Partial reduction of {red_pct:.1f}%. Try adjusting the sidebar sliders or run AI Optimization for better parameters.")
    elif red_pct >= 0:
        st.error(f"⚠️ This method only achieved {red_pct:.1f}% reduction on your signal. It may not be the right choice — try AI Optimization to find a better fit.")
    else:
        st.error(f"⚠️ This method actually increased EMI by {abs(red_pct):.1f}% on this signal. It is not suitable here — use AI Optimization to find what works.")

    report_tab3 = (
        f"EMI DIGITAL TWIN — MITIGATION REPORT\n"
        f"{'='*50}\n"
        f"Signal Source      : {'ESP32-C3 Hardware Capture' if use_hw_signal else 'Uploaded CSV'}\n"
        f"Sampling Rate      : {sampling_rate} Hz\n"
        f"Dominant Frequency : {analysis['dominant_freq']:.2f} Hz\n"
        f"EMI Severity       : {sev}\n"
        f"SNR Ratio          : {analysis['snr_ratio']:.2f}x\n"
        f"EMI Energy (before): {analysis['emi_energy']:.6f}\n"
        f"Peaks Detected     : {analysis['num_peaks']}\n"
        f"{'='*50}\n"
        f"Method Applied     : {method}\n"
        f"Snubber R          : {r_snubber} Ohm\n"
        f"Snubber C          : {c_snubber} nF\n"
        f"LP Cutoff          : {cutoff_hz} Hz\n"
        f"EMI Energy (after) : {emi_metric(yf2):.6f}\n"
        f"EMI Reduction      : {red_pct:.2f}%\n"
    )
    st.download_button("📄 Download Report", data=report_tab3, file_name="emi_mitigation_report.txt")

# ── TAB 4
with tab4:
    st.markdown('<div class="sec">AI Optimization</div>', unsafe_allow_html=True)
    st.markdown(
        "This tool automatically finds the best possible combination of R, C, and filter cutoff "
        "for your signal. It uses a search algorithm called Differential Evolution, which tests "
        "thousands of parameter combinations and converges on the values that give the lowest EMI. "
        "You do not need to adjust anything in the sidebar — just click the button below."
    )

    st.markdown("""<div class='ai-block'>
    <h4>How the search works</h4>
    <p>The optimizer runs a global search across the full range of R (1–1000 Ω), C (0.1–1000 nF),
    and filter cutoff (1% to 90% of sampling rate). It applies a Snubber + LC Filter combination
    at each candidate point and measures the resulting EMI energy. After convergence, it also tests
    all 9 individual mitigation methods at the optimal parameters and ranks them so you can see
    which approach works best for your specific signal.</p>
    </div>""", unsafe_allow_html=True)

    if st.button("▶ Run Optimization", type="primary"):
        prog = st.progress(0, text="Starting search...")
        prog.progress(20, text="Exploring parameter space...")
        with st.spinner("This usually takes 5–15 seconds depending on signal length..."):
            result = ai_optimize(signal, sampling_rate)
        prog.progress(100, text="Done.")

        st.success(f"Optimization finished —{result['reduction_pct']}% EMI reduction** achieved with optimal parameters.")

        st.markdown("### Optimal Component Values")
        oc1, oc2, oc3, oc4, oc5 = st.columns(5)
        oc1.metric("Best R",        f"{result['R_opt']} Ω")
        oc2.metric("Best C",        f"{result['C_opt_nF']} nF")
        oc3.metric("Best Cutoff",   f"{result['cutoff_opt']:.0f} Hz")
        oc4.metric("EMI Reduction", f"{result['reduction_pct']}%")
        oc5.metric("Final EMI",     f"{result['final_emi']:.6f}")

        st.info(
            f"To check this manually: set R = {result['R_opt']} Ω, C = {result['C_opt_nF']} nF, "
            f"and Cutoff = {result['cutoff_opt']:.0f} Hz in the sidebar, "
            f"then go to the Mitigation tab and select Snubber + LC Filter."
        )
        #Ranking
        st.markdown('<div class="sec">How Each Method Performed</div>', unsafe_allow_html=True)
        st.markdown(
            "Every mitigation method was tested using the optimal R, C, and cutoff values found above. "
            "Methods shown in grey with ✗ actually made the EMI worse — they are not suitable for this signal."
        )
        ranking_html = "<div style='background:rgba(30,41,59,0.6);border:1px solid rgba(56,189,248,0.1);border-radius:14px;overflow:hidden;'>"
        for i, (m, pct, _) in enumerate(result['method_ranking']):
            if pct >= 20:   bar_col = "#34d399"
            elif pct > 5:   bar_col = "#fbbf24"
            elif pct >= 0:  bar_col = "#f87171"
            else:           bar_col = "#6b7280"
            bar_w     = max(int(np.clip(pct, 0, 100)), 0) if pct > 0 else 0
            medal     = ["🥇", "🥈", "🥉"][i] if i < 3 else f"#{i+1}"
            pct_label = f"{pct:.1f}%" if pct >= 0 else f"✗ {pct:.1f}% (worse)"
            ranking_html += f"""
            <div class='rank-row'>
              <span style='color:#FFFFFF;font-family:"JetBrains Mono",monospace;font-size:0.85rem;width:40px;'>{medal}</span>
              <span style='color:#FFFFFF;font-size:0.88rem;flex:1;font-weight:500;'>{m}</span>
              <div style='flex:2;margin:0 16px;'>
                <div style='background:rgba(30,41,59,0.8);border-radius:6px;height:8px;'>
                  <div style='background:{bar_col};width:{bar_w}%;height:8px;border-radius:6px;'></div>
                </div>
              </div>
              <span style='color:{bar_col};font-family:"JetBrains Mono",monospace;font-size:0.88rem;width:110px;text-align:right;font-weight:600;'>{pct_label}</span>
            </div>"""
        ranking_html += "</div>"
        st.markdown(ranking_html, unsafe_allow_html=True)

        st.markdown('<div class="sec">Top 3 Methods — Explained</div>', unsafe_allow_html=True)
        positive_methods = [(m, pct, e) for m, pct, e in result['method_ranking'] if pct > 0][:3]
        for i, (m, pct, _) in enumerate(positive_methods):
            d     = METHOD_DETAILS.get(m, {})
            medal = ["🥇", "🥈", "🥉"][i]
            st.markdown(f"""<div class='ai-block'>
            <h4>{medal} {m} — {pct:.1f}% reduction</h4>
            <p><b style='color:#34d399;'>Why it suits this signal:</b> {d.get('best_when','—')}</p>
            <p><b style='color:#34d399;'>What it does:</b> {d.get('pros','—')}</p>
            <p><b style='color:#fbbf24;'>Trade-off:</b> {d.get('cons','—')}</p>
            </div>""", unsafe_allow_html=True)
        #Before vs After
        st.markdown('<div class="sec">Before vs After — AI Result</div>', unsafe_allow_html=True)
        xf_ai, yf_ai, _ = compute_fft(result['optimized_signal'], sampling_rate)
        _, ai_red        = compute_reduction(yf, yf_ai)
        fig = plt.figure(figsize=(14, 9), facecolor=BG)
        gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.55, wspace=0.35)
        b1  = fig.add_subplot(gs[0, 0])
        b2  = fig.add_subplot(gs[0, 1])
        b3  = fig.add_subplot(gs[1, :])
        sax(b1, "ORIGINAL SIGNAL", "Time (s)", "Amplitude")
        b1.plot(t[:n], signal[:n], color=CR, linewidth=0.8, alpha=0.9)
        b1.fill_between(t[:n], signal[:n], alpha=0.05, color=CR)

        sax(b2, "AFTER AI OPTIMISATION", "Time (s)", "Amplitude")
        b2.plot(t[:n], result['optimized_signal'][:n], color=CP, linewidth=0.9, alpha=0.95)
        b2.fill_between(t[:n], result['optimized_signal'][:n], alpha=0.06, color=CP)

        sax(b3, "SPECTRUM — ORIGINAL vs OPTIMISED", "Frequency (Hz)", "Amplitude")
        b3.plot(xf,    yf,     color=CR, linewidth=0.9, alpha=0.8, label=f"Original  (EMI: {result['baseline_emi']:.4f})")
        b3.plot(xf_ai, yf_ai,  color=CP, linewidth=1.0,             label=f"Optimised  (EMI: {result['final_emi']:.4f})")
        b3.fill_between(xf, yf, yf_ai, where=yf > yf_ai, color=CP, alpha=0.12, label=f"Removed — {ai_red:.1f}%")
        b3.legend(facecolor=PANEL, labelcolor="#FFFFFF", fontsize=12, edgecolor=GRID)

        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()
        st.markdown(
            "<div class='gcap'>"
            "The time plot on the right shows the signal after the AI-optimised Snubber + LC Filter has been applied. "
            "The rounded shape is expected and correct — it means the sharp switching spikes and harmonics have been removed. "
            "The purple area in the spectrum shows exactly how much interference energy was eliminated."
            "</div>", unsafe_allow_html=True
        )

#Download
        ranking_text = "\n".join(
            [f"  {i+1:2}. {m:30s} {pct:+.2f}%" for i, (m, pct, _) in enumerate(result['method_ranking'])]
        )
        report_tab4 = (
            f"EMI DIGITAL TWIN — AI OPTIMIZATION REPORT\n"
            f"{'='*50}\n"
            f"Signal Source      : {'ESP32-C3 Hardware Capture' if use_hw_signal else 'Uploaded CSV'}\n"
            f"Sampling Rate      : {sampling_rate} Hz\n"
            f"Dominant Frequency : {analysis['dominant_freq']:.2f} Hz\n"
            f"EMI Severity       : {sev}\n"
            f"SNR Ratio          : {analysis['snr_ratio']:.2f}x\n"
            f"Baseline EMI Energy: {result['baseline_emi']:.6f}\n"
            f"{'='*50}\n"
            f"OPTIMAL PARAMETERS FOUND\n"
            f"  R (Snubber)      : {result['R_opt']} Ohm\n"
            f"  C (Snubber)      : {result['C_opt_nF']} nF\n"
            f"  LP Cutoff        : {result['cutoff_opt']:.1f} Hz\n"
            f"  Final EMI Energy : {result['final_emi']:.6f}\n"
            f"  Total Reduction  : {result['reduction_pct']:.2f}%\n"
            f"{'='*50}\n"
            f"METHOD RANKING (at optimal parameters)\n"
            f"{ranking_text}\n"
        )
        st.download_button("Download AI Report", data=report_tab4, file_name="emi_ai_report.txt")

    else:
        st.markdown("""<div class='ai-block'>
        <h4>What you will get after running</h4>
        <p>Once you click Run Optimization, the tool will return the following:</p>
        <p>
        • The best values of R, C, and filter cutoff for your signal<br>
        • All 9 mitigation methods ranked by how much EMI reduction they achieve<br>
        • Methods that made things worse are clearly marked with ✗<br>
        • A full before vs after comparison — both time domain and frequency spectrum<br>
        • A downloadable report with all parameters and results
        </p>
        </div>""", unsafe_allow_html=True)