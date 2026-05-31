import numpy as np
import pandas as pd
from scipy.fft import fft, fftfreq
from scipy.signal import find_peaks, butter, filtfilt, iirnotch
from scipy.optimize import differential_evolution

def load_signal(file):
    df = pd.read_csv(file, sep=None, engine='python', comment='#')
    df = df.apply(pd.to_numeric, errors='coerce').dropna()
    if df.shape[1] >= 2:
        time    = df.iloc[:, 0].values.astype(float)
        signal  = df.iloc[:, 1].values.astype(float)
        t_range = time[-1] - time[0]
        if t_range > 1e6:   time = time * 1e-9
        elif t_range > 1e3: time = time * 1e-6
        elif t_range > 1:   time = time * 1e-3
        dt_arr      = np.diff(time)
        dt_cv       = np.std(dt_arr) / (np.mean(dt_arr) + 1e-30)
        non_uniform = dt_cv > 0.05
        return time, signal, non_uniform
    signal = df.iloc[:, 0].values.astype(float)
    return None, signal, False
def generate_time(signal, fs):
    return np.arange(len(signal)) / fs
#FFT
def compute_fft(signal, fs):
    N      = len(signal)
    yf     = fft(signal - np.mean(signal))
    xf     = fftfreq(N, 1.0 / fs)[:N // 2]
    yf_lin = (2.0 / N) * np.abs(yf[:N // 2])
    yf_db  = 20.0 * np.log10(yf_lin + 1e-12)
    return xf, yf_lin, yf_db
#EMI METRIC
def emi_metric(yf_lin):
    threshold = np.percentile(yf_lin, 90)
    above     = yf_lin[yf_lin > threshold]
    if len(above) == 0:
        return 0.0
    return float(np.sum(above**2))
#DETECT PEAKS
def detect_emi(yf):
    if np.max(yf) == 0:
        return np.array([]), {}
    peaks, props = find_peaks(yf, height=np.max(yf) * 0.15, distance=5)
    return peaks, props
#ANALYZE SNR-based severity
def analyze(xf, yf, peaks):
    max_amp   = float(np.max(yf))
    mean_amp  = float(np.mean(yf)) + 1e-12
    snr_ratio = max_amp / mean_amp
    if snr_ratio > 50:   severity = "CRITICAL"
    elif snr_ratio > 15: severity = "HIGH"
    elif snr_ratio > 5:  severity = "MEDIUM"
    else:                severity = "LOW"
    return {
        "dominant_freq": float(xf[np.argmax(yf)]),
        "peak_freqs":    xf[peaks] if len(peaks) > 0 else np.array([]),
        "peak_amps":     yf[peaks] if len(peaks) > 0 else np.array([]),
        "num_peaks":     len(peaks),
        "max_amplitude": max_amp,
        "snr_ratio":     round(snr_ratio, 2),
        "emi_energy":    emi_metric(yf),
        "severity":      severity,
    }

#SAFE FILTFILT
def _ff(b, a, sig):
    pad = 3 * max(len(a), len(b))
    return filtfilt(b, a, sig) if len(sig) > pad else sig.copy()

#MITIGATION FUNCTIONS
def snubber_circuit(signal, fs, R, C):
    tau   = float(R) * float(C)
    dt    = 1.0 / fs
    alpha = min(dt / (tau + dt), 0.25)
    out   = signal.copy().astype(float)
    for i in range(1, len(out)):
        out[i] = out[i-1] + alpha * (signal[i] - out[i-1])
    diff   = np.diff(signal, prepend=signal[0])
    spikes = np.where(np.abs(diff) > np.std(signal) * 1.5)[0]
    ring_w = max(int(tau * fs * 15) + 3, 8)
    for idx in spikes:
        end   = min(idx + ring_w, len(out))
        n_pts = end - idx
        decay = np.exp(-np.arange(n_pts) * alpha * 5)
        out[idx:end] -= 0.35 * diff[idx] * decay
    return out

def lc_filter(signal, fs, cutoff):
    cutoff = float(np.clip(cutoff, fs * 0.01, fs * 0.45))
    b, a   = butter(4, cutoff / (0.5 * fs), btype='low')
    return _ff(b, a, signal)

def high_pass_filter(signal, fs, cutoff=10.0):
    b, a = butter(4, max(cutoff, 1.0) / (0.5 * fs), btype='high')
    return _ff(b, a, signal)

def band_stop_filter(signal, fs, lo=45.0, hi=65.0):
    b, a = butter(4, [max(lo, 1) / (0.5 * fs), min(hi, fs * 0.45) / (0.5 * fs)], btype='bandstop')
    return _ff(b, a, signal)

def notch_filter(signal, fs, freq=50.0, Q=30):
    b, a = iirnotch(min(freq, fs * 0.45) / (0.5 * fs), Q)
    return _ff(b, a, signal)

def moving_average(signal, window=7):
    return np.convolve(signal, np.ones(window) / window, mode='same')

def median_filter_fn(signal, window=5):
    from scipy.signal import medfilt
    w = window if window % 2 == 1 else window + 1
    return medfilt(signal, w)

def savgol(signal, window=11, poly=3):
    from scipy.signal import savgol_filter
    w = max(poly + 2, window if window % 2 == 1 else window + 1)
    return savgol_filter(signal, w, poly) if len(signal) >= w else signal.copy()
def apply_mitigation(signal, method, fs, R=10.0, C=1e-8, cutoff=None):
    if cutoff is None:
        cutoff = fs * 0.2
    if   method == "Snubber Circuit (RC)": return snubber_circuit(signal, fs, R, C)
    elif method == "LC Low-pass Filter":   return lc_filter(signal, fs, cutoff)
    elif method == "Snubber + LC Filter":
        s = snubber_circuit(signal, fs, R, C)
        return lc_filter(s, fs, cutoff)
    elif method == "High-pass Filter":     return high_pass_filter(signal, fs)
    elif method == "Band-stop Filter":     return band_stop_filter(signal, fs)
    elif method == "Notch Filter (50Hz)":  return notch_filter(signal, fs)
    elif method == "Moving Average":       return moving_average(signal)
    elif method == "Median Filter":        return median_filter_fn(signal)
    elif method == "Savitzky-Golay":       return savgol(signal)
    return signal.copy()
MITIGATION_METHODS = ["None","Snubber Circuit (RC)","LC Low-pass Filter","Snubber + LC Filter","High-pass Filter","Band-stop Filter","Notch Filter (50Hz)","Moving Average","Median Filter","Savitzky-Golay",]
METHOD_DETAILS = {
    "None": {
        "pros": "The signal is kept exactly as it was recorded — no changes are made.",
        "cons": "No interference is reduced. This option is only useful when you want to study the raw signal before deciding on a mitigation approach.",
        "best_when": "Use this when you first load a signal and want to understand what you're dealing with, before applying any filter or technique."
    },
    "Snubber Circuit (RC)": {
        "pros": "An RC snubber directly targets the sharp voltage spikes that appear at every switching transition. By adjusting R and C in the sidebar, you can control how aggressively the spikes are damped in real time. This closely mirrors what a physical snubber component does on a PCB.",
        "cons": "While it handles spikes well, it does not remove high-frequency harmonics that exist between transitions. The signal edges also become slightly rounded, which is acceptable for most circuits but worth monitoring.",
        "best_when": "This works best for switching circuits like SMPS converters or MCU GPIO lines, where the main EMI problem comes from ringing and overshoot at the moment of switching."
    },
    "LC Low-pass Filter": {
        "pros": "This filter removes everything above a chosen cutoff frequency, which makes it very effective at eliminating the higher harmonics produced by switching circuits. The cutoff slider in the sidebar lets you set exactly where the filter begins to cut.",
        "cons": "Setting the cutoff too low will start to blur the signal edges and distort the fundamental waveform. There is a trade-off between how much noise is removed and how much signal shape is preserved.",
        "best_when": "Best suited when the FFT spectrum shows strong harmonic peaks at multiples of the switching frequency — for example at 1.5 kHz, 2.5 kHz, 3.5 kHz above a 500 Hz fundamental."
    },
    "Snubber + LC Filter": {
        "pros": "This combines both techniques — the snubber handles the time-domain spikes at switching edges, while the LC filter cleans up the frequency-domain harmonics. Together they address EMI at both levels, giving the highest overall reduction.",
        "cons": "Because two operations are applied, the signal shape changes more than with either technique alone. This is generally fine for EMI purposes, but should be noted if signal edge timing matters for your circuit.",
        "best_when": "This is the recommended choice for severe EMI cases, particularly SMPS and motor drive circuits where both transient spikes and harmonic content are present simultaneously."
    },
    "High-pass Filter": {
        "pros": "Removes slow, low-frequency variations and DC drift from the signal baseline, keeping the fast switching content intact.",
        "cons": "This filter preserves high-frequency noise rather than removing it. It will not help with harmonics or switching spikes — in fact, it may make the EMI spectrum look worse.",
        "best_when": "Only useful when the signal has an unwanted baseline drift or DC offset problem. Not appropriate as a primary EMI mitigation technique for switching circuits."
    },
    "Band-stop Filter": {
        "pros": "Removes a specific band of frequencies — in this case the 45 to 65 Hz range — without touching anything above or below it. Very targeted.",
        "cons": "Only one frequency band is addressed. If EMI exists at other frequencies, this filter will have no effect on them.",
        "best_when": "Ideal when the FFT spectrum shows a clear interference band around 50 Hz, which typically indicates mains power line coupling into the circuit — common in motor drive systems."
    },
    "Notch Filter (50Hz)": {
        "pros": "Removes exactly 50 Hz and nothing else. It is the most precise tool available for eliminating mains hum, and it leaves the rest of the signal completely untouched.",
        "cons": "It only targets one frequency. If the interference is at 60 Hz, or spread across multiple frequencies, this filter will not help.",
        "best_when": "Use this when the FFT shows a sharp, isolated peak at exactly 50 Hz. This is the classic signature of mains power line interference being picked up by the circuit."
    },
    "Moving Average": {
        "pros": "A simple and reliable smoothing technique that reduces broadband noise across the whole signal. It works quickly and does not require any parameter tuning.",
        "cons": "It smooths everything equally, which means sharp switching edges become smeared. The signal transitions lose their sharpness, and this can affect how the circuit behaves if edge timing is important.",
        "best_when": "Works well when the signal has general random noise spread across all frequencies, rather than specific harmonic peaks. Not the best choice for sharp switching signals."
    },
    "Median Filter": {
        "pros": "Very good at removing sudden isolated spikes — the kind caused by electromagnetic impulses or electrostatic discharge events. It replaces each sample with the median of its neighbours, which naturally rejects outliers.",
        "cons": "It is less effective against continuous noise or harmonics. If the EMI is sustained rather than impulsive, this filter will not do much.",
        "best_when": "Best when the time-domain waveform shows occasional tall, narrow spikes that stand out sharply from the rest of the signal — typical of impulse noise from nearby switching events."
    },
    "Savitzky-Golay": {
        "pros": "Smooths the signal while doing a better job than most filters of preserving the shape of peaks and transitions. It fits a polynomial to each section of the signal, which makes it more intelligent than simple averaging.",
        "cons": "It is the gentlest of all the techniques and produces the smallest EMI reduction. For signals with strong interference, it may not be enough on its own.",
        "best_when": "A good option when the signal shape needs to be preserved as closely as possible — for example when presenting waveforms for analysis — while still applying a light level of smoothing."
    },
}
def compute_reduction(yf_before, yf_after):
    eb = emi_metric(yf_before)
    ea = emi_metric(yf_after)
    if eb == 0:
        return 0.0, 0.0
    pct = (eb - ea) / eb * 100
    return eb - ea, pct
#AI OPTIMIZATION
def ai_optimize(signal, fs):
    baseline_yf  = compute_fft(signal, fs)[1]
    baseline_emi = emi_metric(baseline_yf)
    call_count   = [0]
    def objective(params):
        R, C_nF, cutoff_ratio = params
        C      = C_nF * 1e-9
        cutoff = cutoff_ratio * fs * 0.45
        call_count[0] += 1
        try:
            s = snubber_circuit(signal, fs, R, C)
            s = lc_filter(s, fs, cutoff)
            filtered_energy = np.sum(s**2)
            original_energy = np.sum(signal**2)
            if original_energy > 0 and filtered_energy < 0.2 * original_energy:
                return baseline_emi * 5
            return emi_metric(compute_fft(s, fs)[1])
        except:
            return baseline_emi * 10
    bounds = [(1.0, 1000.0), (0.1, 1000.0), (0.15, 0.60)]
    result = differential_evolution(
        objective, bounds,
        maxiter=40, popsize=12, polish=True,
        tol=1e-6, seed=42,
        mutation=(0.5, 1.5), recombination=0.7
    )
    R_opt, C_nF_opt, co_opt = result.x
    C_opt      = C_nF_opt * 1e-9
    cutoff_opt = co_opt * fs * 0.45
    s_opt        = snubber_circuit(signal, fs, R_opt, C_opt)
    s_opt        = lc_filter(s_opt, fs, cutoff_opt)
    _, yf_opt, _ = compute_fft(s_opt, fs)
    _, pct       = compute_reduction(baseline_yf, yf_opt)
    method_scores = []
    for m in MITIGATION_METHODS[1:]:
        try:
            s          = apply_mitigation(signal, m, fs, R_opt, C_opt, cutoff_opt)
            _, yf_m, _ = compute_fft(s, fs)
            _, mp      = compute_reduction(baseline_yf, yf_m)
            method_scores.append((m, mp, emi_metric(yf_m)))
        except:
            pass
    method_scores.sort(key=lambda x: -x[1])
    return {
        "R_opt":            round(R_opt, 1),
        "C_opt_nF":         round(C_nF_opt, 2),
        "cutoff_opt":       round(cutoff_opt, 1),
        "optimized_signal": s_opt,
        "reduction_pct":    round(pct, 1),
        "baseline_emi":     round(baseline_emi, 6),
        "final_emi":        round(emi_metric(yf_opt), 6),
        "method_ranking":   method_scores,
        "iterations":       call_count[0],
    }
#PARASITIC EMI
def add_parasitics(signal, t, L=1e-6, C=100e-12, noise=0.02):
    dt      = t[1] - t[0]
    out     = signal.copy().astype(float)
    omega   = 1.0 / np.sqrt(max(L * C, 1e-22))
    damping = 5e4
    diff    = np.diff(signal, prepend=signal[0])
    edges   = np.where(np.abs(diff) > 0.25)[0]
    ring_w  = max(int(1e-6 / dt), 10)
    for e in edges:
        end = min(e + ring_w, len(t))
        tau = t[e:end] - t[e]
        out[e:end] += 0.3 * np.exp(-damping * tau) * np.cos(omega * tau)
    out += np.random.normal(0, noise, len(signal))
    return out