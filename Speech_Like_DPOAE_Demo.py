"""Speech-like DPOAE stimulus generation
Install: pip install numpy scipy matplotlib praat-parselmouth

The method are based on
Saiz-Alía et al. (2021), https://doi.org/10.1523/ENEURO.0428-20.2021
Steinebach and Reichenbach (2026), https://doi.org/10.3389/fnins.2026.1756386

Adapted from https://github.com/janna-stb/speechlike_dpoae_followup
(original PSOLA helper files, unmodified; fundamental extraction and
harmonic synthesis adapted into a sequential script; MIT license below).

Digital signals only, not calibrated sound pressure levels. Do not play
the DP template: it represents a predicted waveform for analysis, not an
actual otoacoustic emission.

MIT License

Copyright (c) 2026 janna-stb

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from pathlib import Path
import numpy as np
from scipy import signal
from scipy.io import wavfile
import parselmouth
from functions_f0_shift import shift_f0_psola
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb

# -------------------- Settings --------------------
FOLDER = Path(__file__).resolve().parent
SOURCE_WAV = FOLDER / "speech_reference.wav"
OUTPUT_DIR = FOLDER / "Speech_Like_DPOAE_WAV"
TARGET_F0 = 120.0               # Hz
BANDWIDTH = 15.0                # Hz (full bandwidth)
N1, N2 = 15, 18                 # primary harmonic numbers
N_DP = 2 * N1 - N2              # predicted DP harmonic
PRIMARY_PEAK = 0.055            # common digital peak limit, NOT dB SPL
START, STOP = 5.0, 6.5           # plot excerpt (seconds)
SPEECH_YLIM = (0, 1.6)           # kHz
F0_YLIM = (80, 160)              # Hz
HARMONIC_YLIM = (1.0, 2.6)        # kHz
# --------------------------------------------------

# 1. Original speech
fs, speech = wavfile.read(SOURCE_WAV)
speech = speech.astype(np.float64)
speech = speech / np.max(np.abs(speech)) 
sound = parselmouth.Sound(speech, sampling_frequency=fs)
pitch = sound.to_pitch(time_step=0.01)
f0 = pitch.selected_array["frequency"]
original_f0 = np.median(f0[f0 > 0])  # Praat pitch estimate

# 2. Pitch adjustment (PSOLA)
# Call the original authors' unmodified PSOLA implementation.
# It runs three iterations, corrects the median pitch, and low-pass filters
# the adjusted speech at 15 kHz. The function returns a (1, N) waveform.
speech_shifted, psola_f0 = shift_f0_psola(speech, TARGET_F0, sr=fs)
speech_shifted = np.asarray(speech_shifted, dtype=np.float64).reshape(-1)

# Preserve the original number of samples (for alignment with speech).
speech_shifted = np.pad(speech_shifted, (0, max(0, len(speech) - len(speech_shifted))))
speech_shifted = speech_shifted[:len(speech)]

# Measure the achieved median F0.
pitch = parselmouth.Sound(speech_shifted, sampling_frequency=fs).to_pitch(time_step=0.01)
f0 = pitch.selected_array["frequency"]
adjusted_f0 = np.median(f0[f0 > 0])

# 3. Fundamental extraction
low = np.round(adjusted_f0 - BANDWIDTH / 2, 1)
high = np.round(adjusted_f0 + BANDWIDTH / 2, 1)
sos = signal.butter(3, [low, high], btype="bandpass", fs=fs, output="sos")
w0 = signal.sosfiltfilt(sos, speech_shifted)
w0 = (w0 - np.mean(w0)) / np.std(w0)

# Hilbert transform: extend with a reversed copy to reduce edge effects.
extended = np.concatenate((w0[::-1], w0))
z0 = signal.hilbert(extended)[len(w0):]
a = np.abs(z0)                            # amplitude envelope
phi = np.unwrap(np.angle(z0))             # instantaneous phase
f0_t = np.gradient(phi) * fs / (2*np.pi)  # instantaneous frequency

# 4. Harmonic generation: w_n(t) = a(t) * cos(n * phi(t))
harmonics = []
sos = signal.butter(3, 7500, btype="lowpass", fs=fs, output="sos")
for n in (N1, N2, N_DP):
    wn = a * np.cos(n * phi)
    wn = signal.sosfiltfilt(sos, wn)
    harmonics.append(wn - np.mean(wn))

primary1, primary2, dp_template = harmonics

# Common gain for the two primaries; unit RMS for the analysis template.
gain = PRIMARY_PEAK / max(np.max(np.abs(primary1)), np.max(np.abs(primary2)))
primary1 = primary1 * gain
primary2 = primary2 * gain
dp_template = dp_template / np.sqrt(np.mean(dp_template**2))

# 5. Save the generated signals (32-bit floating-point WAV).
OUTPUT_DIR.mkdir(exist_ok=True)
for name, x in zip(
        ["speech_pitch_shifted.wav", "primary1.wav", "primary2.wav",
         "dp_template_NOT_OAE.wav"],
        [0.5 * speech_shifted, primary1, primary2, dp_template]):
    wavfile.write(OUTPUT_DIR / name, fs, x.astype(np.float32))

print(f"Original median F0 (Praat): {original_f0:.2f} Hz")
print(f"Adjusted median F0: {adjusted_f0:.2f} Hz")
print(f"Fundamental filter: {low:.1f}–{high:.1f} Hz")
print(f"Nominal frequencies: {N1*adjusted_f0:.1f}, "
      f"{N2*adjusted_f0:.1f}, {N_DP*adjusted_f0:.1f} Hz")
print(f"Saved WAV files to {OUTPUT_DIR}")
print("DP template: analysis only, not for playback. No calibrated SPL.")

# 6. Visualize the four steps
# For the spectrograms, plot relative dB; all waveforms are peak-normalized
# independently for visualization only (this does not change saved WAVs).
samples = np.arange(int(START*fs), int(STOP*fs))
t = samples / fs
colors = ["#265ca8", "#c67d2e", "#368349"]
fig, ax = plt.subplots(2, 3, figsize=(12, 6), layout="constrained")

for axis, x, title in zip(ax[0, :2], [speech, speech_shifted],
                          ["1. Original speech", "2. Pitch-adjusted speech"]):
    f, ts, Z = signal.stft(x[samples], fs, nperseg=1764, noverlap=1544,
                           nfft=4096)
    S = 20 * np.log10(np.maximum(np.abs(Z), 1e-12))
    S -= S.max()
    axis.pcolormesh(ts+START, f/1000, S, cmap="gray_r",
                    vmin=-50, vmax=0, shading="auto")
    axis.set(title=title, xlim=(START, STOP), ylim=SPEECH_YLIM,
             xlabel="Time [s]", ylabel="Frequency [kHz]")
ax[0, 1].axhspan(low/1000, high/1000, color="#e2bd35", alpha=0.8)

ax[0, 2].plot(t, w0[samples] / np.max(np.abs(w0[samples])), color=colors[0])
ax[0, 2].set(title="3. Extracted fundamental", xlabel="Time [s]",
              ylabel="Norm. amplitude", xlim=(START, STOP))

# The frequency trace is masked at low amplitude for display only.
f0_plot = f0_t[samples].copy()
f0_plot[a[samples] < 0.04*np.max(a)] = np.nan
ax[1, 0].plot(t, f0_plot, color=colors[0], lw=1)
ax[1, 0].set(title="Instantaneous frequency", xlabel="Time [s]",
              ylabel="Frequency [Hz]", xlim=(START, STOP), ylim=F0_YLIM)

# STFT of the actual generated primary and DP-reference waveforms.
for x, color in zip((primary1, primary2, dp_template), colors):
    f, ts, Z = signal.stft(x[samples], fs, nperseg=1536, noverlap=1316,
                           nfft=4096)
    S = 20 * np.log10(np.maximum(np.abs(Z), 1e-12))
    S -= S.max()
    cmap = LinearSegmentedColormap.from_list("harmonic",
                  [(1, 1, 1, 0), (*to_rgb(color), 1)])
    ax[1, 1].pcolormesh(ts+START, f/1000, np.ma.masked_less(S, -40),
                       cmap=cmap, vmin=-40, vmax=0, shading="auto")
ax[1, 1].set(title="4. Harmonic spectrograms", xlabel="Time [s]",
              ylabel="Frequency [kHz]", xlim=(START, STOP), ylim=HARMONIC_YLIM)

for x, color, offset in zip((primary1, primary2, dp_template), colors, (2, 0, -2)):
    segment = x[samples]
    ax[1, 2].plot(t, 0.8*segment/np.max(np.abs(segment)) + offset,
                  color=color, lw=0.5)
ax[1, 2].set(title="Generated waveforms", xlabel="Time [s]",
              yticks=[-2, 0, 2], yticklabels=["DP ref.", "Second", "First"],
              xlim=(START, STOP), ylim=(-3, 3))
fig.savefig(OUTPUT_DIR / "Stimulus_Generation.png", dpi=180)
plt.show()
