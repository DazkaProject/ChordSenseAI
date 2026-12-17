import os
import glob
import random
import numpy as np
import librosa
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from tqdm import tqdm

# 1. Налаштування параметрів (гіперпараметрів)
DATA_DIR = "gChords"
TRAIN_DIR = os.path.join(DATA_DIR, "Training")
TEST_DIR = os.path.join(DATA_DIR, "Test")
MODEL_SAVE_PATH = "best_guitar_chord_model.pth"

SAMPLE_RATE = 22050
DURATION = 3.0
SAMPLES_PER_TRACK = int(SAMPLE_RATE * DURATION)
BATCH_SIZE = 32
EPOCHS = 25
LEARNING_RATE = 0.001
RANDOM_SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed=RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# 2. Допоміжна функція збору шляхів та міток
def collect_files_and_labels(root_dir, classes=None):
    if classes is None:
        classes = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])
    class_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}

    file_paths = []
    labels = []
    for cls_name in classes:
        cls_folder = os.path.join(root_dir, cls_name)
        for file_path in sorted(glob.glob(os.path.join(cls_folder, "*.wav"))):
            file_paths.append(file_path)
            labels.append(class_to_idx[cls_name])

    return file_paths, labels, classes


# 3. Клас датасету з кешуванням у RAM та онлайн-аугментацією для Train
class GuitarChordsDataset(Dataset):
    def __init__(self, file_paths, labels, classes, desc="Кешування", is_train=False):
        self.data = []
        self.labels = labels
        self.classes = classes
        self.is_train = is_train

        for file_path in tqdm(file_paths, desc=desc):
            signal, sr = librosa.load(file_path, sr=SAMPLE_RATE)

            if len(signal) > SAMPLES_PER_TRACK:
                signal = signal[:SAMPLES_PER_TRACK]
            else:
                pad_width = SAMPLES_PER_TRACK - len(signal)
                signal = np.pad(signal, (0, pad_width), mode='constant')

            cqt = np.abs(librosa.cqt(signal, sr=sr, n_bins=84, bins_per_octave=12))
            cqt_db = librosa.amplitude_to_db(cqt, ref=np.max)
            cqt_norm = (cqt_db - cqt_db.min()) / (cqt_db.max() - cqt_db.min() + 1e-6)

            tensor_x = torch.tensor(cqt_norm, dtype=torch.float32).unsqueeze(0)
            self.data.append(tensor_x)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x = self.data[idx].clone()
        y = torch.tensor(self.labels[idx], dtype=torch.long)

        # Легка онлайн-аугментація лише для тренувальної вибірки
        if self.is_train:
            # 1. Випадкове масштабування амплітуди (±15%)
            scale = random.uniform(0.85, 1.15)
            x = x * scale

            # 2. Додавання слабкого гаусівського шуму (sigma in [0.002, 0.01])
            noise_std = random.uniform(0.002, 0.01)
            x = x + torch.randn_like(x) * noise_std

            x = torch.clamp(x, 0.0, 1.0)

        return x, y


# 4. Архітектура згорткової нейронної мережі (ChordCNN)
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


if __name__ == "__main__":
    set_seed(RANDOM_SEED)
    print(f"Використовується пристрій: {DEVICE}")

    # Стратифіковане розбиття Traning (1440) -> Train (80% = 1152) + Val (20% = 288)
    all_train_files, all_train_labels, classes = collect_files_and_labels(TRAIN_DIR)
    train_files, val_files, train_labels, val_labels = train_test_split(
        all_train_files,
        all_train_labels,
        test_size=0.2,
        stratify=all_train_labels,
        random_state=RANDOM_SEED
    )

    test_files, test_labels, _ = collect_files_and_labels(TEST_DIR, classes=classes)

    train_dataset = GuitarChordsDataset(train_files, train_labels, classes, desc="Кешування Train", is_train=True)
    val_dataset = GuitarChordsDataset(val_files, val_labels, classes, desc="Кешування Val", is_train=False)
    test_dataset = GuitarChordsDataset(test_files, test_labels, classes, desc="Кешування Test", is_train=False)

    print(f"\nЗнайдено класів ({len(classes)}): {classes}")
    print(f"Тренувальна вибірка (Train): {len(train_dataset)} записів (з аугментацією)")
    print(f"Валідаційна вибірка (Val):   {len(val_dataset)} записів")
    print(f"Тестова вибірка (Test):      {len(test_dataset)} записів (ізольована)\n")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = ChordCNN(num_classes=len(classes)).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_acc = 0.0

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

        # Оцінка виключно на валідаційній вибірці (Val)
        model.eval()
        val_preds = []
        val_targets = []

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(DEVICE)
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                val_preds.extend(preds.cpu().numpy())
                val_targets.extend(labels.numpy())

        val_acc = accuracy_score(val_targets, val_preds)
        print(f"Епоха [{epoch+1:02d}/{EPOCHS}] | Train Loss: {epoch_loss:.4f} | Val Accuracy: {val_acc*100:.2f}%")

        # Зберігаємо найкращу модель за показником на Val
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'model_state_dict': model.state_dict(),
                'classes': classes
            }, MODEL_SAVE_PATH)

    print(f"\nНавчання завершено! Найкраща точність на валідації (Val): {best_val_acc*100:.2f}%")

    # Фінальне одноразове тестування найкращої збереженої моделі на ізольованій вибірці Test
    checkpoint = torch.load(MODEL_SAVE_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    test_preds = []
    test_targets = []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(DEVICE)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            test_preds.extend(preds.cpu().numpy())
            test_targets.extend(labels.numpy())

    final_test_acc = accuracy_score(test_targets, test_preds)
    print(f"Фінальна точність на ізольованому тестовому наборі (Test): {final_test_acc*100:.2f}%")
    print("\nДетальний звіт по класах (для найкращої збереженої моделі):")
    print(classification_report(test_targets, test_preds, target_names=classes))