import os
import pandas as pd
import librosa
import numpy as np
import torch
from audiomentations import (
    AddGaussianNoise,
    PitchShift,
    TimeStretch,
    Compose
)

from torch.utils.data import Dataset

# -----------------------------------
# AUDIO SETTINGS
# -----------------------------------

SR = 32000
DURATION = 5
N_MELS = 128

# -----------------------------------
# AUDIO AUGMENTATIONS
# -----------------------------------

augment = Compose([
    AddGaussianNoise(
        min_amplitude=0.001,
        max_amplitude=0.015,
        p=0.5
    ),

    PitchShift(
        min_semitones=-2,
        max_semitones=2,
        p=0.5
    ),

    TimeStretch(
        min_rate=0.8,
        max_rate=1.2,
        p=0.5
    )
])

# -----------------------------------
# DATASET CLASS
# -----------------------------------

class BirdDataset(Dataset):

    def __init__(self, dataframe, audio_dir, label_map):

        self.df = dataframe
        self.audio_dir = audio_dir
        self.label_map = label_map

    def __len__(self):

        return len(self.df)

    def __getitem__(self, idx):

        # -----------------------------
        # GET ROW
        # -----------------------------

        row = self.df.iloc[idx]

        filename = row["filename"]

        label = row["primary_label"]

        # -----------------------------
        # AUDIO PATH
        # -----------------------------

        audio_path = os.path.join(
            self.audio_dir,
            filename
        )

        # -----------------------------
        # LOAD AUDIO
        # -----------------------------

        y, sr = librosa.load(
            audio_path,
            sr=SR
        )

        # -----------------------------
        # FIX AUDIO LENGTH
        # -----------------------------

        target_length = SR * DURATION

        if len(y) < target_length:

            padding = target_length - len(y)

            y = np.pad(y, (0, padding))

        else:

            y = y[:target_length]
        
        # -----------------------------
        # APPY AUGMENTATION
        # -----------------------------
        
        y = augment(
            samples=y,
            sample_rate=sr
        )

        # -----------------------------
        # MEL SPECTROGRAM
        # -----------------------------

        mel = librosa.feature.melspectrogram(
            y=y,
            sr=sr,
            n_mels=N_MELS
        )

        mel = librosa.power_to_db(
            mel,
            ref=np.max
        )

        # -----------------------------
        # NORMALIZATION
        # -----------------------------

        mel = (mel - mel.mean()) / (
            mel.std() + 1e-6
        )

        # -----------------------------
        # CONVERT TO TENSOR
        # -----------------------------

        mel = torch.tensor(
            mel,
            dtype=torch.float32
        )

        # ADD CHANNEL DIMENSION
        mel = mel.unsqueeze(0)

        # -----------------------------
        # LABEL ENCODING
        # -----------------------------

        label_index = self.label_map[label]

        target = torch.tensor(
            label_index,
            dtype=torch.long
        )

        return mel, target