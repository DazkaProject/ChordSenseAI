import os
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox

import customtkinter as ctk
import librosa
import librosa.display
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
import sounddevice as sd
from scipy.io.wavfile import write as write_wav
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==========================================
# 1. НАЛАШТУВАННЯ ТА АРХІТЕКТУРА МОДЕЛІ
# ==========================================
MODEL_PATH = "best_guitar_chord_model.pth"
TEMP_RECORD_PATH = "temp_mic_record.wav"
SAMPLE_RATE = 22050
DURATION = 3.0
SAMPLES_PER_TRACK = int(SAMPLE_RATE * DURATION)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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


# ==========================================
# 2. ГОЛОВНИЙ КЛАС ДЕКСТОПНОЇ ПРОГРАМИ
# ==========================================
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")


class GuitarChordStudioApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("ChordSense AI — Розпізнавання гітарних акордів")
        self.geometry("1020x660")
        self.minsize(950, 620)
        self.configure(fg_color="#0F111A")  # Глибокий студійний темно-синій/графіт

        self.current_audio_path = None
        self.current_signal = None
        self.is_recording = False

        # Завантаження моделі
        self.model, self.classes = self.load_trained_model()

        # Побудова інтерфейсу
        self.setup_ui()

    def load_trained_model(self):
        if not os.path.exists(MODEL_PATH):
            messagebox.showerror(
                "Помилка завантаження",
                f"Файл моделі '{MODEL_PATH}' не знайдено!\nПереконайся, що він лежить поруч із app.py."
            )
            self.destroy()
            return None, []

        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
        classes = checkpoint['classes']
        model = ChordCNN(num_classes=len(classes)).to(DEVICE)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        return model, classes

    def setup_ui(self):
        # Сітка головного вікна: 2 колонки
        self.grid_columnconfigure(0, weight=1, uniform="group1")
        self.grid_columnconfigure(1, weight=1, uniform="group1")
        self.grid_rowconfigure(1, weight=1)

        # --- ВЕРХНЯ ПАНЕЛЬ (HEADER) ---
        header_frame = ctk.CTkFrame(self, fg_color="#161925", corner_radius=12, height=65)
        header_frame.grid(row=0, column=0, columnspan=2, padx=20, pady=(18, 10), sticky="ew")
        header_frame.grid_propagate(False)

        title_lbl = ctk.CTkLabel(
            header_frame,
            text="🎸 ChordSense AI",
            font=ctk.CTkFont(family="Segoe UI", size=22, weight="bold"),
            text_color="#00E5FF"
        )
        title_lbl.pack(side="left", padx=20)

        subtitle_lbl = ctk.CTkLabel(
            header_frame,
            text="Глибоке навчання • Constant-Q Spectrogram CNN",
            font=ctk.CTkFont(family="Segoe UI", size=13),
            text_color="#8A94A6"
        )
        subtitle_lbl.pack(side="left", padx=5)

        device_text = f"GPU: {torch.cuda.get_device_name(0)}" if DEVICE.type == "cuda" else "Режим: CPU"
        device_badge = ctk.CTkLabel(
            header_frame,
            text=f"● {device_text}",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            text_color="#00E676" if DEVICE.type == "cuda" else "#FFB74D",
            fg_color="#1F2436",
            corner_radius=8,
            padx=12,
            pady=4
        )
        device_badge.pack(side="right", padx=20)

        # --- ЛІВА ПАНЕЛЬ: ДЖЕРЕЛО АУДІО ТА СПЕКТРОГРАМА ---
        left_panel = ctk.CTkFrame(self, fg_color="#161925", corner_radius=16)
        left_panel.grid(row=1, column=0, padx=(20, 10), pady=(5, 20), sticky="nsew")
        left_panel.grid_rowconfigure(3, weight=1)
        left_panel.grid_columnconfigure(0, weight=1)

        sec1_lbl = ctk.CTkLabel(
            left_panel,
            text="1. ДЖЕРЕЛО ЗВУКУ",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            text_color="#6C7A9C"
        )
        sec1_lbl.grid(row=0, column=0, padx=20, pady=(18, 8), sticky="w")

        # Кнопки дій
        btn_frame = ctk.CTkFrame(left_panel, fg_color="transparent")
        btn_frame.grid(row=1, column=0, padx=20, pady=5, sticky="ew")
        btn_frame.grid_columnconfigure((0, 1), weight=1)

        self.btn_upload = ctk.CTkButton(
            btn_frame,
            text="📂 Відкрити файл",
            font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
            height=44,
            corner_radius=10,
            fg_color="#2563EB",
            hover_color="#1D4ED8",
            command=self.open_file_dialog
        )
        self.btn_upload.grid(row=0, column=0, padx=(0, 6), sticky="ew")

        self.btn_record = ctk.CTkButton(
            btn_frame,
            text="🎙️ Запис (3 сек)",
            font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
            height=44,
            corner_radius=10,
            fg_color="#E11D48",
            hover_color="#BE123C",
            command=self.start_mic_recording
        )
        self.btn_record.grid(row=0, column=1, padx=(6, 0), sticky="ew")

        # Рядок стану файлу + кнопка прослуховування
        file_bar = ctk.CTkFrame(left_panel, fg_color="#1E2233", corner_radius=10, height=44)
        file_bar.grid(row=2, column=0, padx=20, pady=(10, 12), sticky="ew")
        file_bar.grid_propagate(False)

        self.lbl_file_status = ctk.CTkLabel(
            file_bar,
            text="Аудіо не вибрано...",
            font=ctk.CTkFont(family="Segoe UI", size=13),
            text_color="#94A3B8"
        )
        self.lbl_file_status.pack(side="left", padx=14)

        self.btn_play = ctk.CTkButton(
            file_bar,
            text="▶ Прослухати",
            width=110,
            height=30,
            corner_radius=8,
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            fg_color="#2E354D",
            hover_color="#3E4766",
            state="disabled",
            command=self.play_audio
        )
        self.btn_play.pack(side="right", padx=8)

        # Область для графіка CQT-спектрограми
        spec_container = ctk.CTkFrame(left_panel, fg_color="#10131C", corner_radius=12)
        spec_container.grid(row=3, column=0, padx=20, pady=(0, 20), sticky="nsew")

        self.fig, self.ax = plt.subplots(figsize=(4.5, 3.2), dpi=100)
        self.fig.patch.set_facecolor("#10131C")
        self.ax.set_facecolor("#10131C")
        self.ax.set_title("CQT Спектрограма сигналу", color="#8A94A6", fontsize=10, pad=8)
        self.ax.tick_params(colors="#64748B", labelsize=8)
        for spine in self.ax.spines.values():
            spine.set_edgecolor("#262C3F")
        self.fig.tight_layout()

        self.canvas = FigureCanvasTkAgg(self.fig, master=spec_container)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=6, pady=6)

        # --- ПРАВА ПАНЕЛЬ: РЕЗУЛЬТАТ ТА ЙМОВІРНОСТІ ---
        right_panel = ctk.CTkFrame(self, fg_color="#161925", corner_radius=16)
        right_panel.grid(row=1, column=1, padx=(10, 20), pady=(5, 20), sticky="nsew")
        right_panel.grid_rowconfigure(2, weight=1)
        right_panel.grid_columnconfigure(0, weight=1)

        sec2_lbl = ctk.CTkLabel(
            right_panel,
            text="2. РЕЗУЛЬТАТ РОЗПІЗНАВАННЯ",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            text_color="#6C7A9C"
        )
        sec2_lbl.grid(row=0, column=0, padx=20, pady=(18, 8), sticky="w")

        # Картка головного результату (Великий акорд)
        result_card = ctk.CTkFrame(
            right_panel,
            fg_color="#10131C",
            border_width=2,
            border_color="#262C3F",
            corner_radius=14
        )
        result_card.grid(row=1, column=0, padx=20, pady=5, sticky="ew")

        self.lbl_predicted_chord = ctk.CTkLabel(
            result_card,
            text="—",
            font=ctk.CTkFont(family="Segoe UI", size=64, weight="bold"),
            text_color="#00E5FF"
        )
        self.lbl_predicted_chord.pack(pady=(14, 0))

        self.lbl_confidence = ctk.CTkLabel(
            result_card,
            text="Очікування аудіосигналу",
            font=ctk.CTkFont(family="Segoe UI", size=14),
            text_color="#8A94A6"
        )
        self.lbl_confidence.pack(pady=(0, 16))

        # Список шкал впевненості для всіх класів
        probs_frame = ctk.CTkFrame(right_panel, fg_color="transparent")
        probs_frame.grid(row=2, column=0, padx=20, pady=(10, 18), sticky="nsew")
        probs_frame.grid_columnconfigure(1, weight=1)

        self.prob_bars = {}
        self.prob_labels = {}

        for idx, cls_name in enumerate(self.classes):
            probs_frame.grid_rowconfigure(idx, weight=1)

            name_lbl = ctk.CTkLabel(
                probs_frame,
                text=cls_name,
                width=55,
                anchor="w",
                font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
                text_color="#E2E8F0"
            )
            name_lbl.grid(row=idx, column=0, padx=(0, 10))

            bar = ctk.CTkProgressBar(
                probs_frame,
                height=12,
                corner_radius=6,
                fg_color="#1E2233",
                progress_color="#3B82F6"
            )
            bar.set(0.0)
            bar.grid(row=idx, column=1, sticky="ew")

            pct_lbl = ctk.CTkLabel(
                probs_frame,
                text="0.0%",
                width=55,
                anchor="e",
                font=ctk.CTkFont(family="Segoe UI", size=13),
                text_color="#94A3B8"
            )
            pct_lbl.grid(row=idx, column=2, padx=(10, 0))

            self.prob_bars[cls_name] = bar
            self.prob_labels[cls_name] = pct_lbl

    # ==========================================
    # 3. ЛОГІКА ОБРОБКИ АУДІО ТА ІНФЕРЕНСУ
    # ==========================================
    def open_file_dialog(self):
        if self.is_recording:
            return
        file_path = filedialog.askopenfilename(
            title="Виберіть аудіофайл з акордом",
            filetypes=[("Audio Files", "*.wav *.mp3 *.ogg *.flac"), ("All Files", "*.*")]
        )
        if file_path:
            self.process_audio_file(file_path, display_name=os.path.basename(file_path))

    def start_mic_recording(self):
        if self.is_recording:
            return
        self.is_recording = True
        self.btn_record.configure(state="disabled")
        self.btn_upload.configure(state="disabled")
        self.btn_play.configure(state="disabled")

        threading.Thread(target=self._record_worker, daemon=True).start()

    def _record_worker(self):
        try:
            # Запускаємо запис на 3 секунди
            recording = sd.rec(
                int(DURATION * SAMPLE_RATE),
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype='float32'
            )

            # Зворотний відлік на кнопці
            for sec in [3, 2, 1]:
                self.after(0, lambda s=sec: self.btn_record.configure(text=f"🔴 Грайте... ({s}с)"))
                self.after(0, lambda s=sec: self.lbl_file_status.configure(
                    text=f"Запис з мікрофона... Залишилось {s} сек", text_color="#F43F5E"
                ))
                time.sleep(1)

            sd.wait()

            # Зберігаємо у тимчасовий WAV-файл
            audio_flat = np.squeeze(recording)
            write_wav(TEMP_RECORD_PATH, SAMPLE_RATE, audio_flat)

            self.after(0, lambda: self.process_audio_file(TEMP_RECORD_PATH, display_name="🎙️ Запис з мікрофона"))

        except Exception as e:
            self.after(0, lambda: messagebox.showerror("Помилка мікрофона", f"Не вдалося записати звук:\n{e}"))
        finally:
            self.is_recording = False
            self.after(0, lambda: self.btn_record.configure(state="normal", text="🎙️ Запис (3 сек)"))
            self.after(0, lambda: self.btn_upload.configure(state="normal"))

    def play_audio(self):
        if self.current_signal is not None:
            sd.stop()
            sd.play(self.current_signal, SAMPLE_RATE)

    def process_audio_file(self, file_path, display_name):
        try:
            self.current_audio_path = file_path
            self.lbl_file_status.configure(text=f"Файл: {display_name}", text_color="#E2E8F0")
            self.btn_play.configure(state="normal")

            # Завантаження та підготовка сигналу (ідентично до навчання)
            signal, sr = librosa.load(file_path, sr=SAMPLE_RATE)
            self.current_signal = signal

            if len(signal) > SAMPLES_PER_TRACK:
                signal_fixed = signal[:SAMPLES_PER_TRACK]
            else:
                signal_fixed = np.pad(signal, (0, SAMPLES_PER_TRACK - len(signal)), mode='constant')

            # Обчислення CQT-спектрограми
            cqt = np.abs(librosa.cqt(signal_fixed, sr=sr, n_bins=84, bins_per_octave=12))
            cqt_db = librosa.amplitude_to_db(cqt, ref=np.max)
            cqt_norm = (cqt_db - cqt_db.min()) / (cqt_db.max() - cqt_db.min() + 1e-6)

            # Малюємо спектрограму в інтерфейсі
            self.update_spectrogram_plot(cqt_db, sr)

            # Прогін через нейромережу
            tensor_x = torch.tensor(cqt_norm, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                logits = self.model(tensor_x)
                probabilities = F.softmax(logits, dim=1).squeeze().cpu().numpy()

            # Оновлення UI з результатами
            best_idx = int(np.argmax(probabilities))
            best_chord = self.classes[best_idx]
            best_conf = probabilities[best_idx] * 100

            self.lbl_predicted_chord.configure(text=best_chord)
            self.lbl_confidence.configure(
                text=f"Впевненість моделі: {best_conf:.1f}%",
                text_color="#00E676" if best_conf > 75 else "#FFB74D"
            )

            for idx, cls_name in enumerate(self.classes):
                prob = float(probabilities[idx])
                self.prob_bars[cls_name].set(prob)
                self.prob_labels[cls_name].configure(text=f"{prob*100:.1f}%")

                # Підсвічуємо лідер-акорд яскравим кольором
                if idx == best_idx:
                    self.prob_bars[cls_name].configure(progress_color="#00E5FF")
                    self.prob_labels[cls_name].configure(text_color="#00E5FF", font=ctk.CTkFont(size=13, weight="bold"))
                else:
                    self.prob_bars[cls_name].configure(progress_color="#3B82F6")
                    self.prob_labels[cls_name].configure(text_color="#94A3B8", font=ctk.CTkFont(size=13, weight="normal"))

        except Exception as e:
            messagebox.showerror("Помилка обробки", f"Не вдалося проаналізувати аудіо:\n{e}")

    def update_spectrogram_plot(self, cqt_db, sr):
        self.ax.clear()
        librosa.display.specshow(
            cqt_db,
            sr=sr,
            x_axis='time',
            y_axis='cqt_note',
            ax=self.ax,
            cmap='magma'
        )
        self.ax.set_title("CQT Спектрограма (частотний профіль нот)", color="#E2E8F0", fontsize=10, pad=8)
        self.ax.set_xlabel("Час (сек)", color="#8A94A6", fontsize=8)
        self.ax.set_ylabel("Ноти", color="#8A94A6", fontsize=8)
        self.ax.tick_params(colors="#94A3B8", labelsize=8)
        for spine in self.ax.spines.values():
            spine.set_edgecolor("#262C3F")
        self.fig.tight_layout()
        self.canvas.draw()


if __name__ == "__main__":
    app = GuitarChordStudioApp()
    app.mainloop()