Digital Twin–Based EMI Behaviour Simulation:

A software-based digital twin that simulates, predicts, and mitigates Electromagnetic Interference (EMI) in embedded switching circuits  no hardware or lab equipment required.

Problem Statement:

EMI in embedded systems is usually discovered only after hardware is built — requiring expensive lab equipment, repeated testing, and costly redesigns. This project eliminates that bottleneck by virtualizing the entire EMI analysis and mitigation workflow.

Screenshots:
Dashboard — Signal Input
![Dashboard Home](dashboard_home.png)
Result
![Result](result.png)

Time Domain Analysis
![Time Domain](time_domain.png)

FFT Frequency Spectrum
![FFT Spectrum](fft_spectrum.png)

Mitigation Result
![Mitigation](mitigation.png)

AI Optimization
![AI Optimization](ai_optimization.png)

Features

- Upload a real CSV signal or generate a synthetic switching signal
- Adds parasitic inductance and capacitance to simulate real embedded circuit noise
- Time-domain analysis — visualize voltage spikes, switching transients, and ringing
- FFT frequency analysis — identify dominant EMI frequencies and harmonic peaks
- Auto EMI severity rating — Low / Medium / High / Critical based on SNR
- 9 mitigation techniques including RC Snubber, LC Filter, Notch Filter, and more
- Before vs after comparison with % EMI energy reduction

How to Run

```bash
git clone https://github.com/YOURUSERNAME/emi-digital-twin.git
cd emi-digital-twin
pip install -r requirements.txt
python -m streamlit run app.py
```

Hardware Mode (Optional)
If you have an ESP32-C3 connected via USB, you can capture live signals instead of using synthetic ones. Run this separately in a second terminal before starting the dashboard:
```bash
python serial_capture.py
```
Not required for normal use.