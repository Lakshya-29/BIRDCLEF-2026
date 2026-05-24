import pandas as pd
import torch

from dataset import BirdDataset
from model import BirdModel

# -----------------------------------
# LOAD CSV
# -----------------------------------

df = pd.read_csv("data/train.csv")

# -----------------------------------
# LABEL MAP
# -----------------------------------

labels = sorted(
    df["primary_label"].unique()
)

label_map = {
    label: idx
    for idx, label in enumerate(labels)
}

# -----------------------------------
# CREATE DATASET
# -----------------------------------

dataset = BirdDataset(
    dataframe=df,
    audio_dir="data/train_audio",
    label_map=label_map
)

# -----------------------------------
# LOAD ONE SAMPLE
# -----------------------------------

mel, target = dataset[0]

print("\nMel Shape:", mel.shape)

# -----------------------------------
# ADD BATCH DIMENSION
# -----------------------------------

mel = mel.unsqueeze(0)

print("\nBatch Shape:", mel.shape)

# -----------------------------------
# CREATE MODEL
# -----------------------------------

model = BirdModel(
    num_classes=len(label_map)
)

print("\nModel Created Successfully")

# -----------------------------------
# FORWARD PASS
# -----------------------------------

output = model(mel)

print("\nOutput Shape:", output.shape)

print("\nForward Pass Successful")