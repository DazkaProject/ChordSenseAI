import os
import glob
import numpy as np
import librosa
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, accuracy_score
from tqdm import tqdm

# 1. Налаштування параметрів (гіперпараметрів)
DATA_DIR = "gChords"  # Вкажи свій шлях до розпакованого датасету
TRAIN_DIR = os.path.join(DATA_DIR, "Training")  # Зверни увагу на написання папки у датасеті
TEST_DIR = os.path.join(DATA_DIR, "Test")

SAMPLE_RATE = 22050
DURATION = 3.0  # Фіксуємо довжину аудіо (3 секунди)
SAMPLES_PER_TRACK = int(SAMPLE_RATE * DURATION)
BATCH_SIZE = 32
EPOCHS = 25
LEARNING_RATE = 0.001

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Використовується пристрій: {DEVICE}")


# 2. Клас для завантаження та кешування аудіодатасету в RAM
class GuitarChordsDataset(Dataset):
    def __init__(self, root_dir, classes=None):
        self.data = []
        self.labels = []
        
        # Автоматично визначаємо класи за назвами папок
        if classes is None:
            self.classes = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])
        else:
            self.classes = classes
            
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}
        
        # Попередньо обчислюємо всі спектрограми один раз і зберігаємо в RAM
        for cls_name in tqdm(self.classes, desc=f"Кешування {os.path.basename(root_dir)}"):
            cls_folder = os.path.join(root_dir, cls_name)
            for file_path in glob.glob(os.path.join(cls_folder, "*.wav")):
                signal, sr = librosa.load(file_path, sr=SAMPLE_RATE)
                
                # Вирівнюємо довжину аудіо (обрізаємо або доповнюємо нулями)
                if len(signal) > SAMPLES_PER_TRACK:
                    signal = signal[:SAMPLES_PER_TRACK]
                else:
                    pad_width = SAMPLES_PER_TRACK - len(signal)
                    signal = np.pad(signal, (0, pad_width), mode='constant')
                    
                # Перетворюємо сигнал у Constant-Q спектрограму
                cqt = np.abs(librosa.cqt(signal, sr=sr, n_bins=84, bins_per_octave=12))
                cqt_db = librosa.amplitude_to_db(cqt, ref=np.max)
                
                # Нормалізуємо значення в діапазон [0, 1]
                cqt_norm = (cqt_db - cqt_db.min()) / (cqt_db.max() - cqt_db.min() + 1e-6)
                
                # Додаємо вимір каналу: (1, Height, Width) для Conv2d
                tensor_x = torch.tensor(cqt_norm, dtype=torch.float32).unsqueeze(0)
                
                self.data.append(tensor_x)
                self.labels.append(self.class_to_idx[cls_name])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], torch.tensor(self.labels[idx], dtype=torch.long)


# 3. Архітектура згорткової нейронної мережі (CNN)
class ChordCNN(nn.Module):
    def __init__(self, num_classes):
        super(ChordCNN, self).__init__()
        
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        
        self.conv_block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        
        # AdaptiveAvgPool дозволяє мережі працювати з будь-якою шириною спектрограми
        self.global_pool = nn.AdaptiveAvgPool2d((4, 4))
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        x = self.global_pool(x)
        x = self.classifier(x)
        return x


# 4. Підготовка даних (тут відбудеться одноразове кешування)
train_dataset = GuitarChordsDataset(TRAIN_DIR)
test_dataset = GuitarChordsDataset(TEST_DIR, classes=train_dataset.classes)

print(f"\nЗнайдено класів ({len(train_dataset.classes)}): {train_dataset.classes}")
print(f"Кількість тренувальних записів: {len(train_dataset)}")
print(f"Кількість тестових записів: {len(test_dataset)}")

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# 5. Ініціалізація моделі, функції втрат та оптимізатора
model = ChordCNN(num_classes=len(train_dataset.classes)).to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# 6. Цикл навчання та оцінки
best_acc = 0.0

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * inputs.size(0)
        
    epoch_loss = running_loss / len(train_dataset)
    
    # Перевірка на тестовій вибірці
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(DEVICE)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            
    acc = accuracy_score(all_labels, all_preds)
    print(f"Епоха [{epoch+1:02d}/{EPOCHS}] | Втрати (Loss): {epoch_loss:.4f} | Точність на тесті: {acc*100:.2f}%")
    
    # Зберігаємо найкращу модель
    if acc > best_acc:
        best_acc = acc
        torch.save({
            'model_state_dict': model.state_dict(),
            'classes': train_dataset.classes
        }, "best_guitar_chord_model.pth")

print(f"\nНавчання завершено! Найкраща точність на тестовому наборі: {best_acc*100:.2f}%")
print("\nДетальний звіт по класах:")
print(classification_report(all_labels, all_preds, target_names=train_dataset.classes))