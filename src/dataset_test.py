import pandas as pd

from dataset import BirdDataset

# -----------------------------------
# LOAD CSV
# -----------------------------------

df = pd.read_csv("data/train.csv")

# -----------------------------------
# CREATE LABEL MAP
# -----------------------------------

labels = sorted(
    df["primary_label"].unique()
)

label_map = {
    label: idx
    for idx, label in enumerate(labels)
}

print("\nTotal Classes:", len(label_map))

# -----------------------------------
# CREATE DATASET
# -----------------------------------

dataset = BirdDataset(
    dataframe=df,
    audio_dir="data/train_audio",
    label_map=label_map
)

print("\nDataset Created Successfully")

# -----------------------------------
# LOAD ONE SAMPLE
# -----------------------------------

mel, target = dataset[0]

print("\nSample Loaded Successfully")

print("\nMel Shape:", mel.shape)

print("\nTarget Label:", target)