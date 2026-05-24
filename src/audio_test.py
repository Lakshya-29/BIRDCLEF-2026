import os
import librosa
import librosa.display
import matplotlib.pyplot as plt

AUDIO_DIR = "data/train_audio"

# Find first bird folder
bird_folder = os.listdir(AUDIO_DIR)[0]

bird_path = os.path.join(AUDIO_DIR, bird_folder)

# First audio file
audio_file = os.listdir(bird_path)[0]

audio_path = os.path.join(bird_path, audio_file)

print("First file:", audio_path)

# Load audio
y, sr = librosa.load(audio_path, sr=32000)

print("\nAudio Loaded Successfully")
print("Audio Shape:", y.shape)
print("Sample Rate:", sr)

# Create Mel Spectrogram
mel = librosa.feature.melspectrogram(
    y=y,
    sr=sr,
    n_mels=128
)

mel_db = librosa.power_to_db(mel)

# Plot spectrogram
plt.figure(figsize=(12, 5))

librosa.display.specshow(
    mel_db,
    sr=sr,
    x_axis='time',
    y_axis='mel'
)

plt.colorbar(format='%+2.0f dB')
plt.title("Mel Spectrogram")

plt.tight_layout()
plt.show()