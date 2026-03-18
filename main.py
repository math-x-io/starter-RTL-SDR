import numpy as np
from rtlsdr import RtlSdr
import matplotlib.pyplot as plt

sdr = RtlSdr()
sdr.sample_rate = 2.4e6
sdr.center_freq = 433.92e6
sdr.gain = 40

# Save before closing
sample_rate = sdr.sample_rate
center_freq = sdr.center_freq

samples = sdr.read_samples(1024 * 256)
sdr.close()  # Now safe to close

# Compute FFT
fft = np.fft.fftshift(np.fft.fft(samples, n=4096))
power_db = 20 * np.log10(np.abs(fft) + 1e-12)

# Frequency axis — using saved variables
freqs = np.fft.fftshift(np.fft.fftfreq(4096, 1 / sample_rate))
freqs_mhz = (freqs + center_freq) / 1e6

# Plot
plt.figure(figsize=(12, 4))
plt.plot(freqs_mhz, power_db, linewidth=0.5)
plt.xlabel("Frequency (MHz)")
plt.ylabel("Power (dB)")
plt.title(f"RTL-SDR Spectrum — {center_freq / 1e6:.2f} MHz band")
plt.grid(True)
plt.tight_layout()
plt.savefig("spectrum.png", dpi=150)
plt.show()