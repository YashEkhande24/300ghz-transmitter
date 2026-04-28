import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfilt

# Sampling frequency and time
Fs = 2e12            # 2 THz sample rate
T = 2e-9             # 2 ns total time
t = np.arange(0, T, 1/Fs)

# Frequencies
f_base = 100e6       # Base oscillator freq: 100 MHz
f_target = 300e9     # Target harmonic: 300 GHz
mod_freq = 10e6      # OOK modulation frequency: 10 MHz

# Generate base VCO output (sinusoid)
def vco(freq, time):
    return np.sin(2 * np.pi * freq * time)

# Nonlinear multiplier (simulate diodes)
def frequency_multiplier(signal):
    # Creating harmonics using nonlinear polynomial
    return signal**2 + 0.3*signal**3 + 0.1*signal**5

# Butterworth Bandpass Filter for target freq
def bandpass_filter(lowcut, highcut, fs, order=6):
    sos = butter(order, [lowcut, highcut], fs=fs, btype='bandpass', output='sos')
    return sos

# OOK Modulation
def ook_mod(t, mod_freq):
    return (np.sign(np.sin(2 * np.pi * mod_freq * t)) + 1) / 2

# Generate base VCO signal
vco_signal = vco(f_base, t)

# Generate OOK modulation signal
mod_signal = ook_mod(t, mod_freq)

# Apply modulation (amplitude modulation)
modulated_signal = vco_signal * mod_signal

# Pass through frequency multiplier (nonlinear device)
multiplied_signal = frequency_multiplier(modulated_signal)

# Filter to isolate 300 GHz component
sos = bandpass_filter(f_target - 10e9, f_target + 10e9, Fs, order=8)
filtered_signal = sosfilt(sos, multiplied_signal)

# Plotting waveforms
time_ns = t * 1e9   # Convert to nanoseconds for plotting

plt.figure(figsize=(15, 10))

# 1. Base VCO + modulation signal zoomed
plt.subplot(4,1,1)
plt.plot(time_ns[:1000], modulated_signal[:1000])
plt.title('Base VCO Signal with OOK Modulation (zoomed)')
plt.xlabel('Time (ns)')
plt.ylabel('Amplitude')

# 2. Nonlinear output (frequency multiplier stage)
plt.subplot(4,1,2)
plt.plot(time_ns[:1000], multiplied_signal[:1000])
plt.title('Output After Frequency Multiplier (Nonlinear Distortion)')
plt.xlabel('Time (ns)')
plt.ylabel('Amplitude')

# 3. Filtered 300 GHz component (zoomed)
plt.subplot(4,1,3)
plt.plot(time_ns[:1000], filtered_signal[:1000])
plt.title('Filtered 300 GHz Harmonic (zoomed)')
plt.xlabel('Time (ns)')
plt.ylabel('Amplitude')

# 4. Frequency Spectrum of filtered output
freqs = np.fft.fftfreq(len(filtered_signal), 1/Fs)
spectrum = np.abs(np.fft.fft(filtered_signal))
plt.subplot(4,1,4)
plt.plot(freqs[:len(freqs)//2]*1e-9, spectrum[:len(spectrum)//2])
plt.title('Frequency Spectrum of Filtered Signal')
plt.xlabel('Frequency (GHz)')
plt.ylabel('Magnitude')
plt.xlim([0, 500])

plt.tight_layout()
plt.show()
