import pandas as pd
import torch

from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

from dataset import BirdDataset
from model import BirdModel

# -----------------------------------
# LOAD CSV
# -----------------------------------

df = pd.read_csv("data/train.csv")

# -----------------------------------
# SMALL DATASET FOR TESTING
# -----------------------------------

df = df.sample(
    n=20000,
    random_state=42
).reset_index(drop=True)

print("\nUsing Samples:", len(df))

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

print("\nTotal Classes:", len(label_map))

# -----------------------------------
# TRAIN VALIDATION SPLIT
# -----------------------------------

train_df, val_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42
)

print("\nTrain Size:", len(train_df))
print("Validation Size:", len(val_df))

# -----------------------------------
# DATASETS
# -----------------------------------

train_dataset = BirdDataset(
    dataframe=train_df,
    audio_dir="data/train_audio",
    label_map=label_map
)

val_dataset = BirdDataset(
    dataframe=val_df,
    audio_dir="data/train_audio",
    label_map=label_map
)

# -----------------------------------
# DATALOADERS
# -----------------------------------

train_loader = DataLoader(
    train_dataset,
    batch_size=8,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=8,
    shuffle=False
)

print("\nDataLoaders Ready")

# -----------------------------------
# DEVICE
# -----------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("\nUsing Device:", device)

# -----------------------------------
# MODEL
# -----------------------------------

model = BirdModel(
    num_classes=len(label_map)
)

model = model.to(device)

print("\nModel Loaded")

# -----------------------------------
# LOSS FUNCTION
# -----------------------------------

criterion = torch.nn.CrossEntropyLoss()

# -----------------------------------
# OPTIMIZER
# -----------------------------------

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

# -----------------------------------
# TRAINING LOOP
# -----------------------------------

# -----------------------------------
# TRAINING LOOP
# -----------------------------------

EPOCHS = 5

for epoch in range(EPOCHS):

    print(f"\n========== EPOCH {epoch+1} ==========")

    # -----------------------------
    # TRAINING MODE
    # -----------------------------

    model.train()

    train_loss = 0.0

    train_correct = 0

    train_total = 0

    for batch_idx, (mel, target) in enumerate(train_loader):

        mel = mel.to(device)

        target = target.to(device)

        # ZERO GRADIENTS
        optimizer.zero_grad()

        # FORWARD PASS
        outputs = model(mel)

        # LOSS
        loss = criterion(outputs, target)

        # BACKPROPAGATION
        loss.backward()

        # UPDATE WEIGHTS
        optimizer.step()

        train_loss += loss.item()

        # PREDICTIONS
        _, predicted = torch.max(outputs, 1)

        train_total += target.size(0)

        train_correct += (
            predicted == target
        ).sum().item()

    train_accuracy = (
        100 * train_correct / train_total
    )

    avg_train_loss = (
        train_loss / len(train_loader)
    )

    # -----------------------------
    # VALIDATION MODE
    # -----------------------------

    model.eval()

    val_loss = 0.0

    val_correct = 0

    val_total = 0

    with torch.no_grad():

        for mel, target in val_loader:

            mel = mel.to(device)

            target = target.to(device)

            outputs = model(mel)

            loss = criterion(outputs, target)

            val_loss += loss.item()

            _, predicted = torch.max(outputs, 1)

            val_total += target.size(0)

            val_correct += (
                predicted == target
            ).sum().item()

    val_accuracy = (
        100 * val_correct / val_total
    )

    avg_val_loss = (
        val_loss / len(val_loader)
    )

    # -----------------------------
    # PRINT RESULTS
    # -----------------------------

    print(
        f"\nTrain Loss: {avg_train_loss:.4f}"
    )

    print(
        f"Train Accuracy: "
        f"{train_accuracy:.2f}%"
    )

    print(
        f"\nValidation Loss: "
        f"{avg_val_loss:.4f}"
    )

    print(
        f"Validation Accuracy: "
        f"{val_accuracy:.2f}%"
    )

# -----------------------------------
# SAVE MODEL
# -----------------------------------

torch.save(
    model.state_dict(),
    "models/bird_model.pth"
)

print("\nModel Saved Successfully")