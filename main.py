import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import os

DATASET_PATH = 'datasets'  
BATCH_SIZE = 32
LEARNING_RATE = 0.001
EPOCHS = 15
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print(f"Usando dispositivo: {DEVICE}")

if not os.path.exists('outs'):
    os.makedirs('outs')

def get_data():
    print("Procesando datos.")
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    try:
        full_dataset = datasets.ImageFolder(root=DATASET_PATH, transform=transform)
    except FileNotFoundError:
        print(f"No se encuentra la carpeta '{DATASET_PATH}'.")
        print("Se deben ingresar los datasets dentro de la carpeta 'datasets'.")
        exit(1)

    total_size = len(full_dataset)
    train_size = int(0.7 * total_size)
    val_size = int(0.15 * total_size)
    test_size = total_size - train_size - val_size

    train_data, val_data, test_data = random_split(full_dataset, [train_size, val_size, test_size])
    
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    return train_loader, val_loader, test_loader, full_dataset.classes

# Arquitectura de la CNN 
class CNN_Base(nn.Module):
    def __init__(self, num_classes=5):
        super(CNN_Base, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.fc(x)
        return x

class CNN_Dropout(nn.Module):
    def __init__(self, num_classes=5):
        super(CNN_Dropout, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        # DROPOUT
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 128),
            nn.ReLU(),
            nn.Dropout(0.5), 
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.fc(x)
        return x

# Fase entrenamiento
def train_model(model, train_loader, val_loader, name="Model"):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    
    print(f"\nIniciando fase entrenamiento de: {name}.")
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
        train_loss = running_loss / len(train_loader)
        train_acc = 100 * correct / total
        
        model.eval()
        val_loss = 0.0
        correct_val = 0
        total_val = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()
        
        val_loss_epoch = val_loss / len(val_loader)
        val_acc_epoch = 100 * correct_val / total_val
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss_epoch)
        history['val_acc'].append(val_acc_epoch)
        
        print(f"[{name}] Epoch {epoch+1}/{EPOCHS} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss_epoch:.4f}")
              
    return history

# Graficos
def save_plots(hist1, hist2):
    epochs = range(1, len(hist1['train_loss']) + 1)
    
    plt.figure(figsize=(14, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(epochs, hist1['train_loss'], 'r--', label='Base Train')
    plt.plot(epochs, hist1['val_loss'], 'r-', label='Base Val')
    plt.plot(epochs, hist2['train_loss'], 'b--', label='Dropout Train')
    plt.plot(epochs, hist2['val_loss'], 'b-', label='Dropout Val')
    plt.title('Comparación de Loss')
    plt.xlabel('Épocas')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(epochs, hist1['train_acc'], 'r--', label='Base Train')
    plt.plot(epochs, hist1['val_acc'], 'r-', label='Base Val')
    plt.plot(epochs, hist2['train_acc'], 'b--', label='Dropout Train')
    plt.plot(epochs, hist2['val_acc'], 'b-', label='Dropout Val')
    plt.title('Comparación de Accuracy')
    plt.xlabel('Épocas')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True)
    
    save_path = 'outs/curvas_entrenamiento.png'
    plt.savefig(save_path)
    print(f"\nGráfico guardado en: {save_path}")
    plt.close()

def evaluate_and_save_cm(model, loader, classes, name="Model"):
    model.eval()
    y_true = []
    y_pred = []
    
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predicted.cpu().numpy())
            
    print(f"\nClasificación ({name}):")
    print(classification_report(y_true, y_pred, target_names=classes))
    
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes)
    plt.title(f'Matriz de confusion - {name}')
    plt.ylabel('Realidad')
    plt.xlabel('Predicción')
    
    save_path = f'outs/matriz_confusion_{name}.png'
    plt.savefig(save_path)
    plt.close()

if __name__ == "__main__":
    train_loader, val_loader, test_loader, class_names = get_data()
    
    # Entrenamiento base
    model_base = CNN_Base(num_classes=len(class_names)).to(DEVICE)
    hist_base = train_model(model_base, train_loader, val_loader, name="Base")
    
    # Entrenamiento Dropout
    model_drop = CNN_Dropout(num_classes=len(class_names)).to(DEVICE)
    hist_drop = train_model(model_drop, train_loader, val_loader, name="Dropout")
    
    save_plots(hist_base, hist_drop)
    
    # Evaluacion en testeo
    print("\nEvaluando modelos en conjunto de TEST.")
    evaluate_and_save_cm(model_base, test_loader, class_names, name="Base")
    evaluate_and_save_cm(model_drop, test_loader, class_names, name="Dropout")
    