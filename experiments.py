import os
import glob
import random
import numpy as np
import librosa
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# ==========================================
# 1. НАЛАШТУВАННЯ (ІДЕНТИЧНІ ДО training.py)
# ==========================================
DATA_DIR = "gChords"
TRAIN_DIR = os.path.join(DATA_DIR, "Training")
TEST_DIR = os.path.join(DATA_DIR, "test")
BEST_MODEL_PATH = "best_guitar_chord_model.pth"
RESULTS_DIR = "experiment_results"
os.makedirs(RESULTS_DIR, exist_ok=True)

SAMPLE_RATE = 22050
DURATION = 3.0
SAMPLES_PER_TRACK = int(SAMPLE_RATE * DURATION)
BATCH_SIZE = 32
EPOCHS = 25
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==========================================
# 2. УНІВЕРСАЛЬНИЙ ДАТАСЕТ ДЛЯ ЕКСПЕРИМЕНТІВ
# ==========================================
class MultiFeatureChordDataset(Dataset):
    def __init__(self, root_dir, feature_type="cqt", classes=None, duration_sec=3.0, snr_db=None):
        self.data = []
        self.labels = []
        self.feature_type = feature_type
        target_samples = int(SAMPLE_RATE * duration_sec)

        if classes is None:
            self.classes = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])
        else:
            self.classes = classes

        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}

        desc = f"Кешування {os.path.basename(root_dir)} [{feature_type.upper()}]"
        if duration_sec != 3.0:
            desc += f" ({duration_sec}s)"
        if snr_db is not None:
            desc += f" (SNR={snr_db}dB)"

        for cls_name in tqdm(self.classes, desc=desc, leave=False):
            cls_folder = os.path.join(root_dir, cls_name)
            for file_path in glob.glob(os.path.join(cls_folder, "*.wav")):
                signal, sr = librosa.load(file_path, sr=SAMPLE_RATE)

                # Обрізка або доповнення під задану тривалість вікна
                if len(signal) > target_samples:
                    signal = signal[:target_samples]
                else:
                    signal = np.pad(signal, (0, target_samples - len(signal)), mode='constant')

                # Додавання білого гаусівського шуму (для Експерименту 4)
                if snr_db is not None:
                    sig_power = np.mean(signal ** 2)
                    if sig_power > 0:
                        noise_power = sig_power / (10 ** (snr_db / 10))
                        noise = np.random.normal(0, np.sqrt(noise_power), size=signal.shape)
                        signal = signal + noise

                # Вибір частотно-часового представлення (для Експерименту 1)
                if feature_type == "cqt":
                    spec = np.abs(librosa.cqt(signal, sr=sr, n_bins=84, bins_per_octave=12))
                elif feature_type == "mel":
                    spec = librosa.feature.melspectrogram(y=signal, sr=sr, n_mels=84)
                elif feature_type == "stft":
                    spec = np.abs(librosa.stft(signal, n_fft=512))
                else:
                    raise ValueError("Невідомий тип ознак")

                spec_db = librosa.amplitude_to_db(spec, ref=np.max) if feature_type != "mel" else librosa.power_to_db(spec, ref=np.max)
                spec_norm = (spec_db - spec_db.min()) / (spec_db.max() - spec_db.min() + 1e-6)

                tensor_x = torch.tensor(spec_norm, dtype=torch.float32).unsqueeze(0)
                self.data.append(tensor_x)
                self.labels.append(self.class_to_idx[cls_name])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], torch.tensor(self.labels[idx], dtype=torch.long)


# ==========================================
# 3. АРХІТЕКТУРА З ПЕРЕМИКАЧАМИ ДЛЯ ABLATION STUDY
# ==========================================
class ChordCNN(nn.Module):
    """Оригінальна архітектура з підтримкою відключення BN/Dropout для Експерименту 2"""
    def __init__(self, num_classes, use_bn=True, use_dropout=True):
        super(ChordCNN, self).__init__()

        def conv_block(in_c, out_c):
            layers = [nn.Conv2d(in_c, out_c, kernel_size=3, padding=1)]
            if use_bn:
                layers.append(nn.BatchNorm2d(out_c))
            layers.append(nn.ReLU())
            layers.append(nn.MaxPool2d(2, 2))
            return nn.Sequential(*layers)

        self.conv_block1 = conv_block(1, 32)
        self.conv_block2 = conv_block(32, 64)
        self.conv_block3 = conv_block(64, 128)
        self.global_pool = nn.AdaptiveAvgPool2d((4, 4))

        cls_layers = [
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
        ]
        if use_dropout:
            cls_layers.append(nn.Dropout(0.4))
        cls_layers.append(nn.Linear(256, num_classes))
        self.classifier = nn.Sequential(*cls_layers)

    def forward(self, x):
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        x = self.global_pool(x)
        x = self.classifier(x)
        return x


# ==========================================
# 4. ДОПОМІЖНА ФУНКЦІЯ НАВЧАННЯ ОДНОГО ПРОГОНУ
# ==========================================
def run_training_session(train_ds, test_ds, use_bn=True, use_dropout=True, lr=0.001, opt_name="Adam", batch_size=32, epochs=EPOCHS):
    set_seed(42)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = ChordCNN(num_classes=len(train_ds.classes), use_bn=use_bn, use_dropout=use_dropout).to(DEVICE)
    criterion = nn.CrossEntropyLoss()

    if opt_name == "Adam":
        optimizer = optim.Adam(model.parameters(), lr=lr)
    elif opt_name == "SGD":
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    elif opt_name == "RMSprop":
        optimizer = optim.RMSprop(model.parameters(), lr=lr)

    history = {"train_loss": [], "train_acc": [], "test_acc": []}
    best_test_acc = 0.0

    for _ in range(epochs):
        model.train()
        running_loss = 0.0
        train_preds, train_targets = [], []

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            train_preds.extend(preds.cpu().numpy())
            train_targets.extend(labels.cpu().numpy())

        train_loss = running_loss / len(train_ds)
        train_acc = accuracy_score(train_targets, train_preds) * 100

        model.eval()
        test_preds, test_targets = [], []
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs = inputs.to(DEVICE)
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                test_preds.extend(preds.cpu().numpy())
                test_targets.extend(labels.numpy())

        test_acc = accuracy_score(test_targets, test_preds) * 100
        if test_acc > best_test_acc:
            best_test_acc = test_acc

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_acc"].append(test_acc)

    return best_test_acc, history


# ==========================================
# ЕКСПЕРИМЕНТ 1: CQT vs Mel vs STFT
# ==========================================
def experiment_1_features():
    print("\n" + "="*60)
    print("ЕКСПЕРИМЕНТ 1: Порівняння CQT, Mel-спектрограми та STFT")
    print("="*60)

    feature_types = ["cqt", "mel", "stft"]
    labels_ua = {"cqt": "CQT (Логарифмічна шкала)", "mel": "Mel-спектрограма", "stft": "STFT (Лінійна шкала)"}
    results = {}
    cqt_cache = None

    plt.figure(figsize=(9, 5), dpi=300)
    for f_type in feature_types:
        train_ds = MultiFeatureChordDataset(TRAIN_DIR, feature_type=f_type)
        test_ds = MultiFeatureChordDataset(TEST_DIR, feature_type=f_type, classes=train_ds.classes)
        if f_type == "cqt":
            cqt_cache = (train_ds, test_ds)  # Зберігаємо кеш CQT для Експериментів 2 і 3

        best_acc, hist = run_training_session(train_ds, test_ds)
        results[f_type] = best_acc
        print(f"-> {labels_ua[f_type]:<28} | Найкраща точність: {best_acc:.2f}% | Фінальний Loss: {hist['train_loss'][-1]:.4f}")
        plt.plot(range(1, EPOCHS + 1), hist["test_acc"], marker='o', markersize=3, linewidth=2, label=f"{labels_ua[f_type]} (max: {best_acc:.2f}%)")

    plt.title("Вплив частотно-часового представлення на точність ChordCNN", fontsize=12, fontweight='bold')
    plt.xlabel("Епоха навчання", fontsize=10)
    plt.ylabel("Точність на тестовій вибірці (%)", fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp1_features.png"))
    plt.close()

    return cqt_cache


# ==========================================
# ЕКСПЕРИМЕНТ 2: ABLATION STUDY (BN та Dropout)
# ==========================================
def experiment_2_ablation(train_cqt, test_cqt):
    print("\n" + "="*60)
    print("ЕКСПЕРИМЕНТ 2: Ablation Study (BatchNorm2d та Dropout)")
    print("="*60)

    configs = [
        ("Без BN та без Dropout", False, False),
        ("Тільки BatchNorm2d", True, False),
        ("Тільки Dropout (0.4)", False, True),
        ("Повна ChordCNN (BN + Dropout)", True, True),
    ]

    names, best_accs, overfit_gaps = [], [], []

    for name, use_bn, use_drop in configs:
        best_acc, hist = run_training_session(train_cqt, test_cqt, use_bn=use_bn, use_dropout=use_drop)
        final_train = hist["train_acc"][-1]
        final_test = hist["test_acc"][-1]
        gap = final_train - final_test

        names.append(name)
        best_accs.append(best_acc)
        overfit_gaps.append(gap)
        print(f"-> {name:<32} | Max Test Acc: {best_acc:.2f}% | Train Acc: {final_train:.2f}% | Розрив (Overfit): {gap:+.2f}%")

    # Діаграма порівняння
    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
    bars = ax.bar(names, best_accs, color=["#94A3B8", "#3B82F6", "#F59E0B", "#10B981"], width=0.55)
    ax.set_ylim(min(best_accs) - 5, 100.5)
    ax.set_ylabel("Найкраща точність на тесті (%)", fontsize=10)
    ax.set_title("Ablation Study: Вплив BatchNorm2d та Dropout на точність моделі", fontsize=12, fontweight='bold')
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    plt.xticks(rotation=12, ha='right')

    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, yval + 0.3, f"{yval:.2f}%", ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp2_ablation.png"))
    plt.close()


# ==========================================
# ЕКСПЕРИМЕНТ 3: ГІПЕРПАРАМЕТРИ (LR та Оптимізатори)
# ==========================================
def experiment_3_hyperparams(train_cqt, test_cqt):
    print("\n" + "="*60)
    print("ЕКСПЕРИМЕНТ 3: Дослідження швидкості навчання (lr) та оптимізаторів")
    print("="*60)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=300)

    # 3A. Швидкість навчання (Learning Rate)
    for lr in [0.01, 0.001, 0.0001]:
        best_acc, hist = run_training_session(train_cqt, test_cqt, lr=lr, opt_name="Adam")
        print(f"-> Adam, lr={lr:<7} | Max Test Acc: {best_acc:.2f}% | Фінальний Loss: {hist['train_loss'][-1]:.4f}")
        ax1.plot(range(1, EPOCHS + 1), hist["train_loss"], linewidth=2, label=f"lr={lr} (Acc: {best_acc:.2f}%)")

    ax1.set_title("Збіжність функції втрат (Loss) для різних lr", fontsize=11, fontweight='bold')
    ax1.set_xlabel("Епоха")
    ax1.set_ylabel("CrossEntropy Loss")
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.legend()

    # 3B. Оптимізатори
    opt_configs = [("Adam", 0.001), ("RMSprop", 0.001), ("SGD (momentum=0.9)", 0.01)]
    for opt_label, lr in opt_configs:
        opt_code = opt_label.split()[0]
        best_acc, hist = run_training_session(train_cqt, test_cqt, lr=lr, opt_name=opt_code)
        print(f"-> Оптимізатор {opt_label:<18} | Max Test Acc: {best_acc:.2f}%")
        ax2.plot(range(1, EPOCHS + 1), hist["test_acc"], linewidth=2, label=f"{opt_label} (max: {best_acc:.2f}%)")

    ax2.set_title("Порівняння оптимізаторів на тестовій вибірці", fontsize=11, fontweight='bold')
    ax2.set_xlabel("Епоха")
    ax2.set_ylabel("Точність на тесті (%)")
    ax2.grid(True, linestyle='--', alpha=0.5)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp3_hyperparams.png"))
    plt.close()


# ==========================================
# ЕКСПЕРИМЕНТ 4: CONFUSION MATRIX ТА СТІЙКІСТЬ (ВІКНО / ШУМ)
# ==========================================
def experiment_4_confusion_and_robustness(test_cqt):
    print("\n" + "="*60)
    print("ЕКСПЕРИМЕНТ 4: Матриця невідповідностей та стійкість до шуму/тривалості")
    print("="*60)

    if not os.path.exists(BEST_MODEL_PATH):
        print(f"[УВАГА] Файл {BEST_MODEL_PATH} не знайдено, пропускаємо Експеримент 4.")
        return

    checkpoint = torch.load(BEST_MODEL_PATH, map_location=DEVICE)
    classes = checkpoint["classes"]
    model = ChordCNN(num_classes=len(classes)).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    def evaluate_dataset(ds):
        loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)
        preds_all, targets_all = [], []
        with torch.no_grad():
            for inputs, labels in loader:
                inputs = inputs.to(DEVICE)
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                preds_all.extend(preds.cpu().numpy())
                targets_all.extend(labels.numpy())
        return accuracy_score(targets_all, preds_all) * 100, targets_all, preds_all

    # 4A. Матриця невідповідностей на базовому тестовому наборі (320 файлів)
    base_acc, y_true, y_pred = evaluate_dataset(test_cqt)
    cm = confusion_matrix(y_true, y_pred)
    print(f"-> Базова точність збереженої моделі (3.0 с, без шуму): {base_acc:.2f}%")

    # 4B. Вплив тривалості вікна аналізу (1.0 с, 2.0 с, 3.0 с)
    print("\n--- Вплив тривалості аналізованого вікна ---")
    durations = [1.0, 2.0, 3.0]
    dur_accs = []
    for d in durations:
        if d == 3.0:
            acc = base_acc
        else:
            ds_d = MultiFeatureChordDataset(TEST_DIR, feature_type="cqt", classes=classes, duration_sec=d)
            acc, _, _ = evaluate_dataset(ds_d)
        dur_accs.append(acc)
        print(f"   Тривалість {d:.1f} сек -> Точність: {acc:.2f}%")

    # 4C. Вплив білого гаусівського шуму (SNR)
    print("\n--- Вплив рівня білого шуму (SNR) ---")
    snr_levels = [None, 30, 20, 10, 5]
    snr_labels = ["Без шуму", "30 дБ", "20 дБ", "10 дБ", "5 дБ"]
    snr_accs = []
    for snr, lbl in zip(snr_levels, snr_labels):
        if snr is None:
            acc = base_acc
        else:
            set_seed(42)
            ds_s = MultiFeatureChordDataset(TEST_DIR, feature_type="cqt", classes=classes, duration_sec=3.0, snr_db=snr)
            acc, _, _ = evaluate_dataset(ds_s)
        snr_accs.append(acc)
        print(f"   Рівень шуму {lbl:<10} -> Точність: {acc:.2f}%")

    # Збереження матриці невідповідностей
    plt.figure(figsize=(8, 6.5), dpi=300)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes, cbar=True)
    plt.title(f"Матриця невідповідностей ChordCNN (Accuracy: {base_acc:.2f}%)", fontsize=12, fontweight='bold')
    plt.xlabel("Передбачений клас (Predicted)", fontsize=10)
    plt.ylabel("Істинний клас (Actual)", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp4_confusion_matrix.png"))
    plt.close()

    # Збереження графіків стійкості (вікно + шум)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)

    bars1 = ax1.bar([f"{d:.1f} с" for d in durations], dur_accs, color="#3B82F6", width=0.45)
    ax1.set_ylim(0, 108)
    ax1.set_title("Стійкість до скорочення тривалості вікна", fontsize=11, fontweight='bold')
    ax1.set_ylabel("Точність на тесті (%)")
    ax1.grid(axis='y', linestyle='--', alpha=0.5)
    for b in bars1:
        ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 1.5, f"{b.get_height():.2f}%", ha='center', fontweight='bold')

    bars2 = ax2.bar(snr_labels, snr_accs, color="#10B981", width=0.5)
    ax2.set_ylim(0, 108)
    ax2.set_title("Стійкість до адитивного білого шуму (SNR)", fontsize=11, fontweight='bold')
    ax2.set_ylabel("Точність на тесті (%)")
    ax2.grid(axis='y', linestyle='--', alpha=0.5)
    for b in bars2:
        ax2.text(b.get_x() + b.get_width()/2, b.get_height() + 1.5, f"{b.get_height():.2f}%", ha='center', fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp4_robustness.png"))
    plt.close()


if __name__ == "__main__":
    print(f"Запуск досліджень на пристрої: {DEVICE}")
    train_cqt, test_cqt = experiment_1_features()
    experiment_2_ablation(train_cqt, test_cqt)
    experiment_3_hyperparams(train_cqt, test_cqt)
    experiment_4_confusion_and_robustness(test_cqt)
    print(f"\nУсі експерименти завершено! Графіки збережено у папку '{RESULTS_DIR}/'.")