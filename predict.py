import torch
from torchvision import transforms
from PIL import Image
from model1 import WoundClassifier

# Define preprocessing (same as training)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

# Load trained model
num_classes = 10  # Ensure correct number of classes
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = WoundClassifier(num_classes).to(device)
model.load_state_dict(torch.load("wound_classification.pth", map_location=device))  # Load the best model
model.eval()

# Function to predict wound type
def predict_wound(image_path):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)  # Preprocess & add batch dimension

    with torch.no_grad():
        output = model(image)
        predicted_class = torch.argmax(output, dim=1).item()

    class_names = ["Abrasion", "Bruise", "Burn", "Cut", 
                   "Diabetic Wound", "Laseration", "Normal", "Pressure Wound", "Surgical Wound", "Venous Wounds"]
    
    return class_names[predicted_class]

# Test prediction
image_path = "temp.jpg"  # Replace with a real image path
prediction = predict_wound(image_path)
print(f"Predicted Wound Type: {prediction}")

