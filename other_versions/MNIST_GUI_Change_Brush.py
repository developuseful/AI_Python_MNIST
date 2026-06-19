import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageDraw, ImageOps
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import os
import sys

# Настройка matplotlib для лучшего отображения
plt.rcParams['figure.autolayout'] = True
plt.rcParams['figure.constrained_layout.use'] = True


# --------------------- ИСПРАВЛЕННАЯ МОДЕЛЬ ---------------------
class MNISTNet(nn.Module):
    def __init__(self):
        super(MNISTNet, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)

        # Правильный расчет размера: 28x28 -> after conv1: 26x26 -> after conv2: 24x24 -> after pool: 12x12
        # 64 канала * 12 * 12 = 9216
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)


# --------------------- Обучение модели ---------------------
def train_model():
    print("Начинаем обучение модели MNIST...")

    # Параметры
    batch_size = 64
    epochs = 5

    # Загрузка данных
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    print("Загрузка данных MNIST...")
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # Создание модели
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Используется устройство: {device}")
    model = MNISTNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Обучение
    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = F.nll_loss(output, target)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            if batch_idx % 100 == 0:
                print(f'Эпоха {epoch + 1}/{epochs}, Batch {batch_idx}/{len(train_loader)}, Loss: {loss.item():.4f}')

        avg_loss = running_loss / len(train_loader)
        print(f'Эпоха {epoch + 1} завершена. Средняя потеря: {avg_loss:.4f}')

        # Проверка на тестовых данных
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                pred = output.argmax(dim=1)
                correct += (pred == target).sum().item()
                total += target.size(0)

        accuracy = 100 * correct / total
        print(f'Точность на тестовых данных: {accuracy:.2f}%')
        model.train()

    # Сохранение модели
    torch.save(model.state_dict(), "mnist_model.pth")
    print("Модель сохранена как mnist_model.pth")

    return model, device


def load_or_train_model():
    """Загружает существующую модель или обучает новую"""
    if os.path.exists("../mnist_model.pth"):
        try:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = MNISTNet().to(device)
            model.load_state_dict(torch.load("mnist_model.pth", map_location=device))
            model.eval()
            print("Модель успешно загружена из файла")
            return model, device
        except Exception as e:
            print(f"Ошибка загрузки модели: {e}")
            print("Начинаем обучение заново...")
            return train_model()
    else:
        print("Модель не найдена. Начинаем обучение...")
        return train_model()


# --------------------- Графический интерфейс ---------------------
class DigitRecognizerApp:
    def __init__(self, root, model, device):
        self.root = root
        self.model = model
        self.device = device
        self.root.title("Распознавание рукописных цифр MNIST")
        self.root.geometry("700x800")  # Увеличил размер окна для ползунка
        self.root.resizable(True, True)  # Разрешил изменение размера

        # Толщина кисти (по умолчанию 20)
        self.brush_size = 20

        # Инструкция
        instr_frame = tk.Frame(root, bg='lightyellow', relief=tk.RIDGE, bd=2)
        instr_frame.pack(pady=5, padx=10, fill=tk.X)

        instructions = tk.Label(instr_frame,
                                text="СОВЕТЫ ДЛЯ ЛУЧШЕГО РАСПОЗНАВАНИЯ:\n"
                                     "• Рисуйте цифру ТОЛСТОЙ линией (рекомендуется 15-25)\n"
                                     "• Цифра должна быть ПО ЦЕНТРУ холста\n"
                                     "• Цифра должна занимать БОЛЬШУЮ часть холста\n"
                                     "• Рисуйте медленно, линия должна быть непрерывной",
                                font=("Arial", 9), bg='lightyellow', justify=tk.LEFT)
        instructions.pack(pady=5, padx=10)

        # Холст для рисования
        self.canvas_width = 280
        self.canvas_height = 280
        self.canvas = tk.Canvas(root, width=self.canvas_width, height=self.canvas_height,
                                bg='black', cursor='cross', bd=2, relief=tk.SUNKEN)
        self.canvas.pack(pady=10)

        # Создание изображения PIL
        self.image = Image.new("L", (self.canvas_width, self.canvas_height), "black")
        self.draw = ImageDraw.Draw(self.image)

        # Переменные для рисования
        self.last_x = None
        self.last_y = None

        # Привязка событий мыши
        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<Button-1>", self.paint)
        self.canvas.bind("<ButtonRelease-1>", self.reset_last_point)

        # Фрейм для ползунка толщины кисти
        brush_frame = tk.Frame(root, bg='#f0f0f0', relief=tk.RIDGE, bd=1)
        brush_frame.pack(pady=5, padx=10, fill=tk.X)

        # Метка для ползунка
        brush_label = tk.Label(brush_frame, text="Толщина кисти:", font=("Arial", 10, "bold"), bg='#f0f0f0')
        brush_label.pack(side=tk.LEFT, padx=10)

        # Ползунок для изменения толщины кисти
        self.brush_slider = tk.Scale(brush_frame, from_=5, to=50, orient=tk.HORIZONTAL,
                                     length=200, showvalue=1, tickinterval=5,
                                     resolution=1, command=self.update_brush_size,
                                     bg='#f0f0f0', fg='black', font=("Arial", 9))
        self.brush_slider.set(20)  # Устанавливаем значение по умолчанию
        self.brush_slider.pack(side=tk.LEFT, padx=10)

        # Отображение текущей толщины
        self.brush_value_label = tk.Label(brush_frame, text="20 px", font=("Arial", 10, "bold"),
                                          bg='#f0f0f0', fg='#4CAF50', width=8)
        self.brush_value_label.pack(side=tk.LEFT, padx=10)

        # Пример линии для демонстрации толщины
        self.preview_canvas = tk.Canvas(brush_frame, width=60, height=30, bg='white', bd=1, relief=tk.SUNKEN)
        self.preview_canvas.pack(side=tk.LEFT, padx=10)
        self.update_preview_line()

        # Кнопки
        button_frame = tk.Frame(root)
        button_frame.pack(pady=10)

        self.recognize_btn = tk.Button(button_frame, text="🔍 РАСПОЗНАТЬ", command=self.recognize_digit,
                                       width=15, height=2, bg='#4CAF50', fg='white',
                                       font=("Arial", 10, "bold"))
        self.recognize_btn.pack(side=tk.LEFT, padx=10)

        self.clear_btn = tk.Button(button_frame, text="🗑 ОЧИСТИТЬ", command=self.clear_canvas,
                                   width=15, height=2, bg='#f44336', fg='white',
                                   font=("Arial", 10, "bold"))
        self.clear_btn.pack(side=tk.LEFT, padx=10)

        # Результат
        self.result_frame = tk.Frame(root, bg='lightblue', relief=tk.RIDGE, bd=2)
        self.result_frame.pack(pady=10, padx=10, fill=tk.X)

        self.result_label = tk.Label(self.result_frame, text="✏️ Нарисуйте цифру и нажмите 'Распознать'",
                                     font=("Arial", 14, "bold"), bg='lightblue', pady=10)
        self.result_label.pack()

        self.confidence_label = tk.Label(self.result_frame, text="", font=("Arial", 11), bg='lightblue')
        self.confidence_label.pack()

        # График вероятностей - создаем фрейм с прокруткой
        plot_frame = tk.Frame(root)
        plot_frame.pack(pady=10, padx=10, fill=tk.BOTH, expand=True)

        # Создаем фигуру большего размера
        self.fig, self.ax = plt.subplots(figsize=(8, 4), dpi=100)
        self.fig.subplots_adjust(bottom=0.15, top=0.9, left=0.1, right=0.95)

        self.canvas_plot = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas_plot.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def update_brush_size(self, value):
        """Обновление толщины кисти"""
        self.brush_size = int(value)
        self.brush_value_label.config(text=f"{self.brush_size} px")
        self.update_preview_line()

    def update_preview_line(self):
        """Обновление примера линии в preview_canvas"""
        self.preview_canvas.delete("all")
        center_y = 15
        # Рисуем линию для примера
        self.preview_canvas.create_line(10, center_y, 50, center_y,
                                        width=self.brush_size,
                                        fill='black',
                                        capstyle=tk.ROUND)

    def paint(self, event):
        """Рисование на холсте"""
        x, y = event.x, event.y
        if self.last_x is not None and self.last_y is not None:
            # Используем текущую толщину кисти
            self.canvas.create_line(self.last_x, self.last_y, x, y,
                                    width=self.brush_size, fill='white',
                                    capstyle=tk.ROUND, smooth=True)
            self.draw.line([self.last_x, self.last_y, x, y],
                           fill='white', width=self.brush_size)
        self.last_x = x
        self.last_y = y

    def reset_last_point(self, event):
        """Сброс последней точки при отпускании мыши"""
        self.last_x = None
        self.last_y = None

    def clear_canvas(self):
        """Очистка холста"""
        self.canvas.delete("all")
        self.image = Image.new("L", (self.canvas_width, self.canvas_height), "black")
        self.draw = ImageDraw.Draw(self.image)
        self.result_label.config(text="✏️ Холст очищен. Нарисуйте новую цифру.", fg="black", bg='lightblue')
        self.confidence_label.config(text="")
        self.ax.clear()
        self.ax.set_title("Распределение вероятностей по классам", fontsize=12, fontweight='bold')
        self.ax.set_xlabel("Цифра", fontsize=11)
        self.ax.set_ylabel("Вероятность", fontsize=11)
        self.ax.set_xticks(range(10))
        self.ax.set_ylim(0, 1)
        self.ax.grid(True, alpha=0.3, linestyle='--', axis='y')
        self.fig.tight_layout()
        self.canvas_plot.draw()

    def preprocess_image(self):
        """Предобработка изображения для нейросети"""
        # 1. Изменение размера до 28x28
        img_resized = self.image.resize((28, 28), Image.Resampling.LANCZOS)

        # 2. Инвертирование цветов (MNIST: белый фон, черная цифра)
        img_inverted = ImageOps.invert(img_resized)

        # 3. Преобразование в массив numpy для нормализации
        img_array = np.array(img_inverted, dtype=np.float32)

        # 4. Нормализация и усиление контраста
        if img_array.max() > img_array.min():
            img_array = (img_array - img_array.min()) / (img_array.max() - img_array.min())
            # Гамма-коррекция для усиления яркости
            img_array = np.power(img_array, 0.8)

        # 5. Преобразование обратно в PIL
        img_array = (img_array * 255).astype(np.uint8)
        img_processed = Image.fromarray(img_array)

        # 6. Преобразование в тензор и нормализация (как в MNIST)
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])

        img_tensor = transform(img_processed).unsqueeze(0)  # Добавляем batch dimension
        return img_tensor.to(self.device)

    def recognize_digit(self):
        """Распознавание цифры нейросетью"""
        # Проверяем, не пустой ли холст
        if self.image.getextrema()[1] < 50:
            messagebox.showwarning("Внимание", "Пожалуйста, нарисуйте цифру более яркой и толстой линией!")
            return

        try:
            # Предобработка
            img_tensor = self.preprocess_image()

            # Распознавание
            with torch.no_grad():
                output = self.model(img_tensor)
                probabilities = torch.exp(output)  # Преобразуем log_softmax в вероятности
                predicted = output.argmax(dim=1).item()
                confidence = probabilities[0][predicted].item() * 100

            # Обновление результата
            if confidence > 80:
                color = 'green'
                emoji = "✅"
            elif confidence > 60:
                color = 'orange'
                emoji = "⚠️"
            else:
                color = 'red'
                emoji = "❌"

            self.result_label.config(text=f"{emoji} Распознанная цифра: {predicted} {emoji}",
                                     font=("Arial", 18, "bold"), fg=color, bg='lightblue')
            self.confidence_label.config(text=f"Уверенность: {confidence:.2f}%",
                                         fg=color, font=("Arial", 12, "bold"))

            # Отображение графика вероятностей
            self.ax.clear()
            probs = probabilities.cpu().numpy()[0]
            digits = list(range(10))

            # Создаем столбчатую диаграмму
            bars = self.ax.bar(digits, probs, color='#4682B4', alpha=0.7,
                               edgecolor='black', linewidth=1.5)
            bars[predicted].set_color('#FF6347')  # Выделяем предсказанную цифру

            # Настройка графика
            self.ax.set_xticks(digits)
            self.ax.set_xticklabels(digits, fontsize=10)
            self.ax.set_xlabel("Цифра", fontsize=11, fontweight='bold')
            self.ax.set_ylabel("Вероятность", fontsize=11, fontweight='bold')
            self.ax.set_title("Распределение вероятностей по классам", fontsize=12,
                              fontweight='bold', pad=15)
            self.ax.set_ylim(0, 1.05)
            self.ax.grid(True, alpha=0.3, linestyle='--', axis='y')

            # Добавление значений на график
            for i, (bar, prob) in enumerate(zip(bars, probs)):
                if prob > 0.05:  # Показываем только вероятности > 5%
                    self.ax.text(bar.get_x() + bar.get_width() / 2,
                                 bar.get_height() + 0.02,
                                 f'{prob:.3f}',
                                 ha='center',
                                 va='bottom',
                                 fontsize=9,
                                 fontweight='bold')

            # Добавляем горизонтальную линию на уровне 0.5
            self.ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, linewidth=1)

            # Настройка отступов для лучшего отображения
            self.fig.tight_layout()
            self.canvas_plot.draw()

        except Exception as e:
            messagebox.showerror("Ошибка", f"Произошла ошибка при распознавании:\n{str(e)}")


# --------------------- Запуск приложения ---------------------
def main():
    print("=" * 50)
    print("РАСПОЗНАВАНИЕ РУКОПИСНЫХ ЦИФР")
    print("=" * 50)

    # Загружаем или обучаем модель
    model, device = load_or_train_model()
    model.eval()

    print("\nЗапуск графического интерфейса...")
    print("Советы для лучшего распознавания:")
    print("- Рисуйте цифру жирной линией (рекомендуется 15-25)")
    print("- Центрируйте цифру на холсте")
    print("- Цифра должна занимать большую часть холста")
    print("- Используйте ползунок для изменения толщины кисти")

    # Создаем GUI
    root = tk.Tk()
    app = DigitRecognizerApp(root, model, device)
    root.mainloop()


if __name__ == "__main__":
    main()