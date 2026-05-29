import os

import torch
import torch.nn as nn
import torch.optim as optim

import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

import gradio as gr

CONFIG = {

    "batch_size": 16,
    "learning_rate": 0.001,
    "epochs": 15,

    "device": "cuda" if torch.cuda.is_available() else "cpu"
}

transform = transforms.Compose([

    transforms.Resize((128, 128)),

    transforms.ToTensor()
])

train_dataset = datasets.ImageFolder(
    root="dataset/train",
    transform=transform
)

test_dataset = datasets.ImageFolder(
    root="dataset/test",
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

classes = train_dataset.classes

print("Classes encontradas:")
print(classes)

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

            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Flatten(),

            nn.Linear(128 * 16 * 16, 256),

            nn.ReLU(),

            nn.Dropout(0.5),

            nn.Linear(256, len(classes))
        )

    def forward(self, x):

        return self.network(x)


device = CONFIG["device"]

print(f"Usando dispositivo: {device}")

model = CNN().to(device)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=CONFIG["learning_rate"]
)

print("\nTreinando IA\n")

for epoch in range(CONFIG["epochs"]):

    model.train()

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

    print(f"Epoch {epoch+1}/{CONFIG['epochs']}")
    print(f"Loss: {total_loss:.4f}")
    print(f"Accuracy: {accuracy:.4f}\n")


model.eval()

images_shown = 0

plt.figure(figsize=(12, 8))

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        predictions = outputs.argmax(dim=1)

        for i in range(len(images)):

            if images_shown >= 6:
                break

            image = images[i].cpu()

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

os.makedirs("models_saved", exist_ok=True)

torch.save({
    "model_state_dict": model.state_dict(),
    "classes": classes
}, "models_saved/modelo_bmw.pth")

print("\nModelo salvo em:")
print("models_saved/modelo_bmw.pth")

def predict(image):

    image = transform(image).unsqueeze(0).to(device)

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

    description="IA treinada para identificar BMW 320 e BMW X5 através de imagens."
)

interface.launch()