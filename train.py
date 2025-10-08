import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets
from preprocess import transform # Import preprocessing
from model1 import WoundClassifier  # Import model

# Load dataset
train_dataset = datasets.ImageFolder(root="wound_dataset/train", transform=transform)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Initialize model
num_classes = len(train_dataset.classes)
model = WoundClassifier(num_classes).to(device)  # ✅ Use CPU/GPU dynamically

# Initialize model
num_classes = len(train_dataset.classes)  # Now, we get num_classes inside train.py
model = WoundClassifier(num_classes).to(device)   # Pass the correct num_classes

# Define loss function & optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001)


# Training function
def train_model(model, train_loader, criterion, optimizer, num_epochs=900):
    model.train()
    for epoch in range(num_epochs):
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)

            # Backpropagation
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {running_loss/len(train_loader)}")

# Train the model
train_model(model, train_loader, criterion, optimizer, num_epochs=900)

# Save model
torch.save(model.state_dict(), "wound_classification.pth")
