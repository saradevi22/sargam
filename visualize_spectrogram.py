import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks

# 1. Load the audio file
file_path = 'd1s.wav'
y, sr = librosa.load(file_path)

# 2. Compute the Short-Time Fourier Transform (STFT)
# We use a log scale for frequency to better visualize musical intervals
D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)

# 3. Plot the Spectrogram
plt.figure(figsize=(10, 6))
librosa.display.specshow(D, sr=sr, x_axis='time', y_axis='log')
plt.colorbar(format='%+2.0f dB')
plt.title('Log-frequency Power Spectrogram (Note: Re)')
plt.ylim(0, 2000) # Zoom in on the audible range of Swaras
plt.savefig("re_test_piano.png")
#plt.show()



def get_precise_fundamental(file_path):
    y, sr = librosa.load(file_path)

    # Use a Short-Time Fourier Transform (STFT) on a stable middle section
    D = np.abs(librosa.stft(y))
    mean_spectrum = np.mean(D, axis=1)  # Average over time to get a clean spectrum
    freqs = librosa.fft_frequencies(sr=sr)

    # Find peaks in the spectrum
    # 'height' filters out background noise seen in image_d83048.png
    peaks, _ = find_peaks(mean_spectrum, height=np.max(mean_spectrum) * 0.05)

    # The first peak is usually the fundamental (Sa or Re)
    f0_precise = freqs[peaks[0]]
    return f0_precise, freqs, mean_spectrum, peaks



def get_ultra_precise_f0(file_path):
    y, sr = librosa.load(file_path)

    # 1. Use a much larger n_fft for finer frequency 'bins'
    # 16384 bins provides ~1.3 Hz resolution at 22kHz
    n_fft = 16384
    D = np.abs(librosa.stft(y, n_fft=n_fft))
    mean_spec = np.mean(D, axis=1)

    # 2. Find the bin with the highest magnitude
    bin_idx = np.argmax(mean_spec)

    # 3. Parabolic Interpolation:
    # Use the neighbor bins to find the 'true' peak between the points
    if 0 < bin_idx < len(mean_spec) - 1:
        y0, y1, y2 = np.log(mean_spec[bin_idx - 1:bin_idx + 2] + 1e-10)
        p = (y0 - y2) / (2 * (y0 - 2 * y1 + y2))
        refined_bin = bin_idx + p
    else:
        refined_bin = bin_idx

    f0 = refined_bin * (sr / n_fft)
    return f0


# Recalculate with the new method
f_sa = get_ultra_precise_f0('c1s.wav')
f_re = get_ultra_precise_f0('d1.wav')

print(f"Refined Sa: {f_sa:.2f} Hz")
print(f"Refined Re: {f_re:.2f} Hz")
print(f"Refined Ratio: {f_re / f_sa:.4f}")

# Calculate for both files
f_sa, freqs_sa, spec_sa, p_sa = get_precise_fundamental('c1s.wav')
f_re, _, _, _ = get_precise_fundamental('d1s.wav')

print(f"Precise Sa: {f_sa:.2f} Hz")
print(f"Precise Re: {f_re:.2f} Hz")
print(f"Precise Ratio: {f_re / f_sa:.4f}")


