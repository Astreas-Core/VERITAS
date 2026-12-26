import torch
from PIL import Image
from torchvision import transforms

from src.ai.device import DEVICE
from src.ai.resnet_model import load_resnet

IMAGE_PATH = "dataset/uploads/16b57f90-93a6-44e9-8363-a3437df551b1.png"

# Load image
image = Image.open(IMAGE_PATH).convert("RGB")

# Preprocessing
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

input_tensor = preprocess(image).unsqueeze(0).to(DEVICE)

# Load model
model = load_resnet()

# Prediction
with torch.no_grad():
    output = model(input_tensor)

probabilities = torch.nn.functional.softmax(output[0], dim=0)

top_prob, top_class = torch.topk(probabilities, 5)

categories = models_categories = (
    __import__("torchvision").models.ResNet18_Weights.DEFAULT.meta["categories"]
)

print("\nVERITAS IMAGE ANALYSIS")
print("-" * 35)

for probability, category in zip(top_prob, top_class):
    print(f"{categories[category.item()]}: {probability.item() * 100:.2f}%")