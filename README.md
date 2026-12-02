# 🎸 ChordSense AI

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Librosa](https://img.shields.io/badge/Librosa-Audio%20DSP-8CA1AF?style=for-the-badge)
![CustomTkinter](https://img.shields.io/badge/UI-CustomTkinter-1F6AA5?style=for-the-badge)

**Інтелектуальна система автоматичної класифікації гітарних акордів на основі глибокого навчання.**

Цей проєкт є програмною реалізацією курсової роботи на тему **«Метод класифікації зіграного на гітарі акорду засобами глибокого навчання»**. Система виконує перетворення вхідного аудіосигналу у логарифмічну частотно-часову матрицю з постійною добротністю (Constant-Q Transform, CQT) та здійснює класифікацію 8 базових класів акордів (`Am`, `Bb`, `Bdim`, `C`, `Dm`, `Em`, `F`, `G`) за допомогою спеціалізованої згорткової нейронної мережі `ChordCNN` (точність на тестовій вибірці — **97.81%**).

## 🚀 Основні можливості
* **Аналіз аудіофайлів:** завантаження та класифікація записів у форматі `.wav` із побудовою CQT-спектрограми та розподілу ймовірностей класів.
* **Режим реального часу:** запис звучання гітари безпосередньо з мікрофона з миттєвим визначенням зіграного акорду.
* **Дослідницький модуль:** проведення абляційних експериментів, порівняння часо-частотних представлень (CQT, STFT, Mel) та оцінка стійкості до акустичних завад.

## 📁 Структура репозиторію
* `training.py` — модуль підготовки даних, аугментації аудіосигналів та навчання архітектури `ChordCNN`.
* `app.py` — графічний десктопний застосунок **ChordSense AI** на базі бібліотеки `CustomTkinter`.
* `experiments.py` — скрипт проведення експериментальних досліджень та генерації графіків метрик.
* `best_guitar_chord_model.pth` — збережені вагові коефіцієнти навченої нейронної мережі.
* `gChords/` — каталог із навчальним та тестовим наборами аудіозаписів гітарних акордів.
* `experiment_results/` — директорія зі збереженими результатами тестування, матрицями неточностей та кривими навчання.

## ⚙️ Встановлення та запуск
```bash
git clone [https://github.com/DazkaProject/ChordSenseAI.git](https://github.com/DazkaProject/ChordSenseAI.git)
cd ChordSenseAI
pip install torch librosa sounddevice scipy customtkinter matplotlib numpy scikit-learn
python app.py
