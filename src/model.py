import torch
import torch.nn as nn
import timm

class BirdModel(nn.Module):

    def __init__(self, num_classes):

        super().__init__()

        self.backbone = timm.create_model(
            "efficientnet_b0",
            pretrained=True,
            in_chans=1,
            num_classes=0
        )

        self.dropout = nn.Dropout(0.3)

        self.classifier = nn.Linear(
            self.backbone.num_features,
            num_classes
        )

    def forward(self, x):

        x = self.backbone(x)

        x = self.dropout(x)

        x = self.classifier(x)

        return x