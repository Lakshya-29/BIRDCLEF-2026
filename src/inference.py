import pandas as pd
import torch

from dataset import BirdDataset
from model import BirdModel

# -----------------------------------
# LOAD CSV
# -----------------------------------

df = pd.read_csv("data/train.csv")

df = df.sample(
    n=200,
    random_state=42
).reset_index(drop=True)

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

# REVERSE MAP
index_map = {
    idx: label
    for label, idx in label_map.items()
}

# -----------------------------------
# LOAD DATASET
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

# ADD BATCH DIMENSION
mel = mel.unsqueeze(0)

# -----------------------------------
# DEVICE
# -----------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

# -----------------------------------
# LOAD MODEL
# -----------------------------------

model = BirdModel(
    num_classes=len(label_map)
)

model.load_state_dict(
    torch.load(
        "models/bird_model.pth",
        map_location=device
    )
)

model = model.to(device)

model.eval()

print("\nModel Loaded Successfully")

# -----------------------------------
# MOVE INPUT TO DEVICE
# -----------------------------------

mel = mel.to(device)

# -----------------------------------
# PREDICTION
# -----------------------------------

with torch.no_grad():

    outputs = model(mel)

    prediction = torch.argmax(
        outputs,
        dim=1
    )

predicted_class = prediction.item()

predicted_bird = index_map[predicted_class]

actual_bird = index_map[target.item()]

# -----------------------------------
# RESULTS
# -----------------------------------

print("\nActual Bird:", actual_bird)

print("\nPredicted Bird:", predicted_bird)

if predicted_bird == actual_bird:

    print("\nPrediction Correct")

else:

    print("\nPrediction Wrong")