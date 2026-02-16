import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from dataset.fer_dataset import get_dataloaders
from model.cnn_shallow import ShallowCNN


def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, test_loader = get_dataloaders(batch_size=64)

    model = ShallowCNN().to(device)
    model.load_state_dict(
        torch.load("emotion_shallow.pth", map_location=device, weights_only=True)
    )
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    acc = 100 * correct / total
    print(f"Shallow CNN Test Accuracy: {acc:.2f}%")


if __name__ == "__main__":
    evaluate()
