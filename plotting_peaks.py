import librosa
import numpy as np


def extract_raw_hz_data(file_path):
    # Load audio
    y, sr = librosa.load(file_path)

    # Use a very high n_fft for maximum frequency resolution
    # 32768 bins = ~0.67 Hz resolution at 22050Hz
    n_fft = 32768

    # Perform STFT to get complex values, then take the absolute for magnitude
    stft_raw = np.abs(librosa.stft(y, n_fft=n_fft))

    # Get the corresponding Hz and Time values
    freq_values = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    time_values = librosa.times_like(stft_raw)

    return stft_raw, freq_values, time_values


# Extract for Sa
stft_sa, hz_sa, times_sa = extract_raw_hz_data('e1.wav')

# For each time frame, find the frequency with the highest magnitude
# We restrict the range (e.g., 100-200Hz) to stay on the fundamental Swara
mask = (hz_sa >= 100) & (hz_sa <= 200)
filtered_hz = hz_sa[mask]
filtered_stft = stft_sa[mask, :]

# Find the index of the maximum magnitude in every single time slice
max_indices = np.argmax(filtered_stft, axis=0)
raw_peaks_over_time = filtered_hz[max_indices]

# Now you have an array of the literal loudest Hz value at every millisecond
print(raw_peaks_over_time)