import torch
import torch.nn as nn
import torchvision.models as models

class WoundClassifier(nn.Module):
    def __init__(self, num_classes=10):
        super(WoundClassifier, self).__init__()
        self.model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.model.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)

        self.custom_layers = nn.Sequential(
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.flatten = nn.Flatten()

        # Automatically determine the output size for the first FC layer
        with torch.no_grad():
            dummy_input = torch.zeros(1, 3, 224, 224)  # Simulate input
            dummy_output = self.custom_layers(self.model.conv1(dummy_input))
            feature_dim = dummy_output.view(1, -1).size(1)  # Compute flattened size

        self.fc = nn.Sequential(
            nn.Linear(feature_dim, 512),  # Use dynamic feature_dim
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.model.conv1(x)
        x = self.custom_layers(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x
