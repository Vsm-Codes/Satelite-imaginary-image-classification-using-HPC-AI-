
from torchvision.datasets import EuroSAT

# Dataset download location
DATA_DIR = "./data/eurosat"

print("Starting EuroSAT dataset download...")

# Download RGB satellite images
dataset = EuroSAT(
    root=DATA_DIR,
    download=True
)

print("\nDataset downloaded successfully!")

print("Total images:", len(dataset))
print("Total classes:", len(dataset.classes))
print("\nAvailable classes:")

for class_name in dataset.classes:
    print("-", class_name)

print("\nFirst image details:")
image, label = dataset[0]

print("Image size:", image.size)
print("Image label:", dataset.classes[label])
