
import matplotlib.pyplot as plt
from torchvision.datasets import EuroSAT
from collections import Counter

# Load downloaded dataset
dataset = EuroSAT(
    root="./data/eurosat",
    download=False
)

# Count images in each class
class_counts = Counter(dataset.targets)

print("Class Distribution:")

for index, class_name in enumerate(dataset.classes):
    print(f"{class_name}: {class_counts[index]} images")

# Display sample images
fig, axes = plt.subplots(2, 5, figsize=(15, 7))

for i, ax in enumerate(axes.flat):
    image, label = dataset[i * 100]

    ax.imshow(image)
    ax.set_title(dataset.classes[label])
    ax.axis("off")

plt.tight_layout()
plt.show()
