import torch
import torch.nn as nn
import torch.optim as optim

import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

import gradio as gr

# Config
CONFIG = {

    "batch_size": 32,
    "learning_rate": 0.001,
    "epochs": 10,

    "device": "cpu"
}

# Trans
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

# Data-set fake até pegar o nosso de volta 😀
train_dataset = datasets.FakeData(
    size=200,
    image_size=(3, 128, 128),
    num_classes=2,
    transform=transform
)

test_dataset = datasets.FakeData(
    size=50,
    image_size=(3, 128, 128),
    num_classes=2,
    transform=transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=CONFIG["batch_size"],
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=CONFIG["batch_size"]
)

# Classes das bm
classes = [
    "BMW Serie 3",
    "BMW X1"
]

# CNN
class CNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(

            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Flatten(),

            nn.Linear(64 * 32 * 32, 128),

            nn.ReLU(),

            nn.Linear(128, 2)
        )

    def forward(self, x):

        return self.network(x)

# Train
device = CONFIG["device"]

model = CNN().to(device)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=CONFIG["learning_rate"]
)

print("Treinando IA...")

for epoch in range(CONFIG["epochs"]):

    total_correct = 0

    total_loss = 0

    for images, labels in train_loader:

        images = images.to(device)

        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

        predictions = outputs.argmax(dim=1)

        total_correct += (
            predictions == labels
        ).sum().item()

    accuracy = total_correct / len(train_loader.dataset)

    print(f"Epoch {epoch+1}")
    print(f"Loss: {total_loss:.4f}")
    print(f"Accuracy: {accuracy:.4f}")

#images
model.eval()

images_shown = 0

plt.figure(figsize=(12, 8))

with torch.no_grad():

    for images, labels in test_loader:

        outputs = model(images)

        predictions = outputs.argmax(dim=1)

        for i in range(len(images)):

            if images_shown >= 6:
                break

            image = images[i]

            image = image.permute(1, 2, 0)

            real_label = classes[labels[i]]

            predicted_label = classes[predictions[i]]

            plt.subplot(2, 3, images_shown + 1)

            plt.imshow(image)

            plt.title(
                f"Real: {real_label}\nPred: {predicted_label}"
            )

            plt.axis("off")

            images_shown += 1

        if images_shown >= 6:
            break

plt.tight_layout()

plt.show()


def predict(image):

    image = transform(image).unsqueeze(0)

    model.eval()

    with torch.no_grad():

        output = model(image)

        prediction = output.argmax(dim=1).item()

    return classes[prediction]

interface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs="text",
    title="Reconhecimento de Modelos BMW",
    description="IA treinada para identificar modelos BMW através de imagens."
)

interface.launch()