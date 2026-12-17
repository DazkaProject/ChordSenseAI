import os
import glob
import time
import random
import numpy as np
import librosa
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# ==========================================
# 1. НАЛАШТУВАННЯ
# ==========================================
DATA_DIR = "gChords"
TRAIN_DIR = os.path.join(DATA_DIR, "Training")
TEST_DIR = os.path.join(DATA_DIR, "Test")
BEST_MODEL_PATH = "best_guitar_chord_model.pth"
RESULTS_DIR = "experiment_results"
os.makedirs(RESULTS_DIR, exist_ok=True)

SAMPLE_RATE = 22050
DURATION = 3.0
SAMPLES_PER_TRACK = int(SAMPLE_RATE * DURATION)
BATCH_SIZE = 32
EPOCHS = 25
RANDOM_SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed=RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def collect_files_and_labels(root_dir, classes=None):
    if classes is None:
        classes = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])
    class_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}

    file_paths, labels = [], []
    for cls_name in classes:
        cls_folder = os.path.join(root_dir, cls_name)
        for file_path in sorted(glob.glob(os.path.join(cls_folder, "*.wav"))):
            file_paths.append(file_path)
            labels.append(class_to_idx[cls_name])

    return file_paths, labels, classes


# ==========================================
# 2. ДАТАСЕТ ДЛЯ ЕКСПЕРИМЕНТІВ
# ==========================================
class MultiFeatureChordDataset(Dataset):
    def __init__(self, file_paths, labels, classes, feature_type="cqt", duration_sec=3.0, snr_db=None, is_train=False, desc="Кешування"):
        self.data = []
        self.labels = labels
        self.classes = classes
        self.feature_type = feature_type
        self.is_train = is_train
        target_samples = int(SAMPLE_RATE * duration_sec)

        for file_path in tqdm(file_paths, desc=desc, leave=False):
            signal, sr = librosa.load(file_path, sr=SAMPLE_RATE)

            if len(signal) > target_samples:
                signal = signal[:target_samples]
            else:
                signal = np.pad(signal, (0, target_samples - len(signal)), mode='constant')

            if snr_db is not None:
                sig_power = np.mean(signal ** 2)
                if sig_power > 0:
                    noise_power = sig_power / (10 ** (snr_db / 10))
                    noise = np.random.normal(0, np.sqrt(noise_power), size=signal.shape)
                    signal = signal + noise

            if feature_type == "cqt":
                spec = np.abs(librosa.cqt(signal, sr=sr, n_bins=84, bins_per_octave=12))
                spec_db = librosa.amplitude_to_db(spec, ref=np.max)
            elif feature_type == "mel":
                spec = librosa.feature.melspectrogram(y=signal, sr=sr, n_mels=84)
                spec_db = librosa.power_to_db(spec, ref=np.max)
            elif feature_type == "stft":
                spec = np.abs(librosa.stft(signal, n_fft=512))
                spec_db = librosa.amplitude_to_db(spec, ref=np.max)
            else:
                raise ValueError("Невідомий тип ознак")

            spec_norm = (spec_db - spec_db.min()) / (spec_db.max() - spec_db.min() + 1e-6)
            tensor_x = torch.tensor(spec_norm, dtype=torch.float32).unsqueeze(0)
            self.data.append(tensor_x)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x = self.data[idx].clone()
        y = torch.tensor(self.labels[idx], dtype=torch.long)

        if self.is_train:
            x = x * random.uniform(0.85, 1.15)
            x = x + torch.randn_like(x) * random.uniform(0.002, 0.01)
            x = torch.clamp(x, 0.0, 1.0)

        return x, y


# ==========================================
# 3. АРХІТЕКТУРА ChordCNN
# ==========================================
class ChordCNN(nn.Module):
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
# 4. ФУНКЦІЯ НАВЧАННЯ З ЧЕСНОЮ ВАЛІДАЦІЄЮ (TRAIN -> VAL -> TEST)
# ==========================================
def evaluate_loader(model, loader):
    model.eval()
    preds_all, targets_all = [], []
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(DEVICE)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            preds_all.extend(preds.cpu().numpy())
            targets_all.extend(labels.numpy())
    return accuracy_score(targets_all, preds_all) * 100, targets_all, preds_all


def run_training_session(train_ds, val_ds, test_ds, use_bn=True, use_dropout=True, lr=0.001, opt_name="Adam", batch_size=32, epochs=EPOCHS):
    set_seed(RANDOM_SEED)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = ChordCNN(num_classes=len(train_ds.classes), use_bn=use_bn, use_dropout=use_dropout).to(DEVICE)
    criterion = nn.CrossEntropyLoss()

    if opt_name == "Adam":
        optimizer = optim.Adam(model.parameters(), lr=lr)
    elif opt_name == "SGD":
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    elif opt_name == "RMSprop":
        optimizer = optim.RMSprop(model.parameters(), lr=lr)

    history = {"train_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0.0
    best_weights = None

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
        val_acc, _, _ = evaluate_loader(model, val_loader)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

    # Завантажуємо модель з найкращим Val і один раз оцінюємо на Test
    model.load_state_dict({k: v.to(DEVICE) for k, v in best_weights.items()})
    final_test_acc, _, _ = evaluate_loader(model, test_loader)

    return best_val_acc, final_test_acc, history


# ==========================================
# ЕКСПЕРИМЕНТ 1: CQT vs Mel vs STFT
# ==========================================
def experiment_1_features(splits):
    print("\n" + "="*70)
    print("ЕКСПЕРИМЕНТ 1: Порівняння CQT, Mel-спектрограми та STFT (Train/Val/Test)")
    print("="*70)

    train_f, train_l, val_f, val_l, test_f, test_l, classes = splits
    feature_types = ["cqt", "mel", "stft"]
    labels_ua = {"cqt": "CQT (Логарифмічна шкала)", "mel": "Mel-спектрограма", "stft": "STFT (Лінійна шкала)"}
    cqt_datasets = None

    plt.figure(figsize=(9, 5), dpi=300)
    for f_type in feature_types:
        train_ds = MultiFeatureChordDataset(train_f, train_l, classes, feature_type=f_type, is_train=True, desc=f"Train [{f_type.upper()}]")
        val_ds = MultiFeatureChordDataset(val_f, val_l, classes, feature_type=f_type, is_train=False, desc=f"Val [{f_type.upper()}]")
        test_ds = MultiFeatureChordDataset(test_f, test_l, classes, feature_type=f_type, is_train=False, desc=f"Test [{f_type.upper()}]")

        if f_type == "cqt":
            cqt_datasets = (train_ds, val_ds, test_ds)

        best_val, test_acc, hist = run_training_session(train_ds, val_ds, test_ds)
        print(f"-> {labels_ua[f_type]:<26} | Val Acc: {best_val:.2f}% | Test Acc: {test_acc:.2f}% | Loss: {hist['train_loss'][-1]:.4f}")
        plt.plot(range(1, EPOCHS + 1), hist["val_acc"], marker='o', markersize=3, linewidth=2,
                 label=f"{labels_ua[f_type]} (Test: {test_acc:.2f}%)")

    plt.title("Вплив частотно-часового представлення на точність ChordCNN", fontsize=12, fontweight='bold')
    plt.xlabel("Епоха навчання", fontsize=10)
    plt.ylabel("Точність на валідаційній вибірці (%)", fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp1_features.png"))
    plt.close()

    return cqt_datasets


# ==========================================
# ЕКСПЕРИМЕНТ 2: ABLATION STUDY (BN та Dropout)
# ==========================================
def experiment_2_ablation(train_cqt, val_cqt, test_cqt):
    print("\n" + "="*70)
    print("ЕКСПЕРИМЕНТ 2: Ablation Study (BatchNorm2d та Dropout)")
    print("="*70)

    configs = [
        ("Без BN та без Dropout", False, False),
        ("Тільки BatchNorm2d", True, False),
        ("Тільки Dropout (0.4)", False, True),
        ("Повна ChordCNN (BN + Dropout)", True, True),
    ]

    names, test_accs = [], []

    for name, use_bn, use_drop in configs:
        best_val, test_acc, hist = run_training_session(train_cqt, val_cqt, test_cqt, use_bn=use_bn, use_dropout=use_drop)
        final_train = hist["train_acc"][-1]
        gap = final_train - test_acc

        names.append(name)
        test_accs.append(test_acc)
        print(f"-> {name:<31} | Val: {best_val:.2f}% | Test: {test_acc:.2f}% | Train: {final_train:.2f}% | Розрив: {gap:+.2f}%")

    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
    bars = ax.bar(names, test_accs, color=["#94A3B8", "#3B82F6", "#F59E0B", "#10B981"], width=0.55)
    ax.set_ylim(min(test_accs) - 5, 100.5)
    ax.set_ylabel("Точність на тестовій вибірці (%)", fontsize=10)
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
def experiment_3_hyperparams(train_cqt, val_cqt, test_cqt):
    print("\n" + "="*70)
    print("ЕКСПЕРИМЕНТ 3: Дослідження швидкості навчання (lr) та оптимізаторів")
    print("="*70)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=300)

    for lr in [0.01, 0.001, 0.0001]:
        best_val, test_acc, hist = run_training_session(train_cqt, val_cqt, test_cqt, lr=lr, opt_name="Adam")
        print(f"-> Adam (lr={lr:<7})            | Val Acc: {best_val:.2f}% | Test Acc: {test_acc:.2f}% | Loss: {hist['train_loss'][-1]:.4f}")
        ax1.plot(range(1, EPOCHS + 1), hist["train_loss"], linewidth=2, label=f"Adam lr={lr} (Test: {test_acc:.2f}%)")

    ax1.set_title("Збіжність функції втрат (Loss) для різних lr", fontsize=11, fontweight='bold')
    ax1.set_xlabel("Епоха")
    ax1.set_ylabel("CrossEntropy Loss")
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.legend()

    opt_configs = [
        ("Adam (lr=0.001)", "Adam", 0.001),
        ("RMSprop (lr=0.001)", "RMSprop", 0.001),
        ("SGD + momentum 0.9 (lr=0.01)", "SGD", 0.01)
    ]
    for opt_label, opt_code, lr in opt_configs:
        best_val, test_acc, hist = run_training_session(train_cqt, val_cqt, test_cqt, lr=lr, opt_name=opt_code)
        print(f"-> {opt_label:<28} | Val Acc: {best_val:.2f}% | Test Acc: {test_acc:.2f}%")
        ax2.plot(range(1, EPOCHS + 1), hist["val_acc"], linewidth=2, label=f"{opt_label} (Test: {test_acc:.2f}%)")

    ax2.set_title("Порівняння оптимізаторів (динаміка на Val)", fontsize=11, fontweight='bold')
    ax2.set_xlabel("Епоха")
    ax2.set_ylabel("Точність на валідації (%)")
    ax2.grid(True, linestyle='--', alpha=0.5)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp3_hyperparams.png"))
    plt.close()


# ==========================================
# ЕКСПЕРИМЕНТ 4: CONFUSION MATRIX ТА СТІЙКІСТЬ (ВІКНО / ШУМ)
# ==========================================
def experiment_4_confusion_and_robustness(test_cqt, test_files, test_labels, classes):
    print("\n" + "="*70)
    print("ЕКСПЕРИМЕНТ 4: Матриця невідповідностей та стійкість до шуму/тривалості")
    print("="*70)

    if not os.path.exists(BEST_MODEL_PATH):
        print(f"[УВАГА] Файл {BEST_MODEL_PATH} не знайдено! Спочатку запустіть training.py.")
        return

    checkpoint = torch.load(BEST_MODEL_PATH, map_location=DEVICE)
    model = ChordCNN(num_classes=len(classes)).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    base_acc, y_true, y_pred = evaluate_loader(model, DataLoader(test_cqt, batch_size=BATCH_SIZE, shuffle=False))
    cm = confusion_matrix(y_true, y_pred)
    print(f"-> Базова точність збереженої моделі на Test (3.0 с, без шуму): {base_acc:.2f}%")

    print("\n--- Вплив тривалості аналізованого вікна ---")
    durations = [1.0, 2.0, 3.0]
    dur_accs = []
    for d in durations:
        if d == 3.0:
            acc = base_acc
        else:
            ds_d = MultiFeatureChordDataset(test_files, test_labels, classes, feature_type="cqt", duration_sec=d, desc=f"Test ({d}s)")
            acc, _, _ = evaluate_loader(model, DataLoader(ds_d, batch_size=BATCH_SIZE, shuffle=False))
        dur_accs.append(acc)
        print(f"   Тривалість {d:.1f} сек -> Точність: {acc:.2f}%")

    print("\n--- Вплив рівня білого шуму (SNR) ---")
    snr_levels = [None, 30, 20, 10, 5]
    snr_labels = ["Без шуму", "30 дБ", "20 дБ", "10 дБ", "5 дБ"]
    snr_accs = []
    for snr, lbl in zip(snr_levels, snr_labels):
        if snr is None:
            acc = base_acc
        else:
            set_seed(RANDOM_SEED)
            ds_s = MultiFeatureChordDataset(test_files, test_labels, classes, feature_type="cqt", duration_sec=3.0, snr_db=snr, desc=f"Test (SNR={snr}dB)")
            acc, _, _ = evaluate_loader(model, DataLoader(ds_s, batch_size=BATCH_SIZE, shuffle=False))
        snr_accs.append(acc)
        print(f"   Рівень шуму {lbl:<10} -> Точність: {acc:.2f}%")

    plt.figure(figsize=(8, 6.5), dpi=300)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes, cbar=True)
    plt.title(f"Матриця невідповідностей ChordCNN (Test Accuracy: {base_acc:.2f}%)", fontsize=12, fontweight='bold')
    plt.xlabel("Передбачений клас (Predicted)", fontsize=10)
    plt.ylabel("Істинний клас (Actual)", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp4_confusion_matrix.png"))
    plt.close()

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


# ==========================================
# ЕКСПЕРИМЕНТ 5: ЗАМІР ЧАСУ ІНФЕРЕНСУ (ПЕРЕВІРКА ВИМОГИ <= 200 мс)
# ==========================================
def experiment_5_inference_benchmark(sample_wav_path, num_classes=8):
    print("\n" + "="*70)
    print("ЕКСПЕРИМЕНТ 5: Бенчмарк швидкодії інференсу (100 прогонів)")
    print("="*70)

    signal, sr = librosa.load(sample_wav_path, sr=SAMPLE_RATE)
    if len(signal) > SAMPLES_PER_TRACK:
        signal = signal[:SAMPLES_PER_TRACK]
    else:
        signal = np.pad(signal, (0, SAMPLES_PER_TRACK - len(signal)), mode='constant')

    # Прогрів (warm-up) librosa.cqt
    _ = librosa.cqt(signal, sr=sr, n_bins=84, bins_per_octave=12)

    # 1. Замір часу CQT + amplitude_to_db + нормалізація (100 прогонів)
    cqt_times = []
    for _ in range(100):
        t0 = time.perf_counter()
        cqt = np.abs(librosa.cqt(signal, sr=sr, n_bins=84, bins_per_octave=12))
        cqt_db = librosa.amplitude_to_db(cqt, ref=np.max)
        cqt_norm = (cqt_db - cqt_db.min()) / (cqt_db.max() - cqt_db.min() + 1e-6)
        t1 = time.perf_counter()
        cqt_times.append((t1 - t0) * 1000.0)

    mean_cqt_ms = np.mean(cqt_times)
    std_cqt_ms = np.std(cqt_times)

    tensor_cpu = torch.tensor(cqt_norm, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

    # 2. Замір прямого проходу ChordCNN на CPU
    model_cpu = ChordCNN(num_classes=num_classes).to("cpu")
    model_cpu.eval()
    with torch.no_grad():
        for _ in range(10):
            _ = model_cpu(tensor_cpu)
        cpu_times = []
        for _ in range(100):
            t0 = time.perf_counter()
            _ = model_cpu(tensor_cpu)
            t1 = time.perf_counter()
            cpu_times.append((t1 - t0) * 1000.0)

    mean_cpu_ms = np.mean(cpu_times)
    std_cpu_ms = np.std(cpu_times)
    total_cpu_ms = mean_cqt_ms + mean_cpu_ms

    print(f"-> Обчислення CQT + нормалізація (CPU): {mean_cqt_ms:.2f} ± {std_cqt_ms:.2f} мс")
    print(f"-> Прямий прохід ChordCNN (CPU):        {mean_cpu_ms:.2f} ± {std_cpu_ms:.2f} мс")
    print(f"-> Сумарний час інференсу (CPU):        {total_cpu_ms:.2f} мс (Вимога: <= 200 мс -> {'ВИКОНАНО' if total_cpu_ms <= 200 else 'НЕ ВИКОНАНО'})")

    # 3. Замір прямого проходу ChordCNN на GPU (якщо є CUDA)
    if torch.cuda.is_available():
        model_gpu = ChordCNN(num_classes=num_classes).to("cuda")
        model_gpu.eval()
        tensor_gpu = tensor_cpu.to("cuda")
        with torch.no_grad():
            for _ in range(10):
                _ = model_gpu(tensor_gpu)
            torch.cuda.synchronize()
            gpu_times = []
            for _ in range(100):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = model_gpu(tensor_gpu)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                gpu_times.append((t1 - t0) * 1000.0)

        mean_gpu_ms = np.mean(gpu_times)
        std_gpu_ms = np.std(gpu_times)
        total_gpu_ms = mean_cqt_ms + mean_gpu_ms
        print(f"-> Прямий прохід ChordCNN (GPU):        {mean_gpu_ms:.2f} ± {std_gpu_ms:.2f} мс")
        print(f"-> Сумарний час інференсу (GPU):        {total_gpu_ms:.2f} мс (Вимога: <= 200 мс -> {'ВИКОНАНО' if total_gpu_ms <= 200 else 'НЕ ВИКОНАНО'})")


if __name__ == "__main__":
    print(f"Запуск досліджень на пристрої: {DEVICE}")

    all_train_f, all_train_l, classes = collect_files_and_labels(TRAIN_DIR)
    train_f, val_f, train_l, val_l = train_test_split(
        all_train_f, all_train_l, test_size=0.2, stratify=all_train_l, random_state=RANDOM_SEED
    )
    test_f, test_l, _ = collect_files_and_labels(TEST_DIR, classes=classes)

    splits = (train_f, train_l, val_f, val_l, test_f, test_l, classes)

    train_cqt, val_cqt, test_cqt = experiment_1_features(splits)
    experiment_2_ablation(train_cqt, val_cqt, test_cqt)
    experiment_3_hyperparams(train_cqt, val_cqt, test_cqt)
    experiment_4_confusion_and_robustness(test_cqt, test_f, test_l, classes)
    experiment_5_inference_benchmark(test_f[0], num_classes=len(classes))

    print(f"\nУсі експерименти завершено! Графіки збережено у папку '{RESULTS_DIR}/'.")