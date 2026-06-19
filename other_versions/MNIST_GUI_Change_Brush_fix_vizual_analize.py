import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageDraw, ImageOps, ImageTk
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
        self.root.geometry("850x800")  # Увеличил ширину для второго холста
        self.root.resizable(True, True)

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

        # Основной фрейм для двух холстов
        canvases_frame = tk.Frame(root)
        canvases_frame.pack(pady=10)

        # Левый фрейм с холстом для рисования
        left_frame = tk.Frame(canvases_frame)
        left_frame.pack(side=tk.LEFT, padx=10)

        left_label = tk.Label(left_frame, text="Рисование (280×280)",
                              font=("Arial", 10, "bold"))
        left_label.pack()

        self.canvas_width = 280
        self.canvas_height = 280
        self.canvas = tk.Canvas(left_frame, width=self.canvas_width, height=self.canvas_height,
                                bg='black', cursor='cross', bd=2, relief=tk.SUNKEN)
        self.canvas.pack()

        # Правый фрейм с холстом для предпросмотра
        right_frame = tk.Frame(canvases_frame)
        right_frame.pack(side=tk.LEFT, padx=10)

        right_label = tk.Label(right_frame, text="Вход нейросети (28×28)",
                               font=("Arial", 10, "bold"))
        right_label.pack()

        # Холст для отображения обработанного изображения
        # Увеличиваем 28x28 до 280x280 для наглядности
        self.preview_display_size = 280
        self.preview_canvas = tk.Canvas(right_frame,
                                        width=self.preview_display_size,
                                        height=self.preview_display_size,
                                        bg='gray', bd=2, relief=tk.SUNKEN)
        self.preview_canvas.pack()

        # Текстовая информация под холстами
        info_label = tk.Label(root,
                              text="Слева: ваш рисунок | Справа: как его видит нейросеть (после сжатия до 28×28)",
                              font=("Arial", 9, "italic"), fg='gray')
        info_label.pack(pady=2)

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
        # Обновление предпросмотра при движении мыши
        self.canvas.bind("<B1-Motion>", self.paint_and_update_preview, add="+")
        self.canvas.bind("<ButtonRelease-1>", self.update_preview_on_release, add="+")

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
        self.brush_slider.set(20)
        self.brush_slider.pack(side=tk.LEFT, padx=10)

        # Отображение текущей толщины
        self.brush_value_label = tk.Label(brush_frame, text="20 px", font=("Arial", 10, "bold"),
                                          bg='#f0f0f0', fg='#4CAF50', width=8)
        self.brush_value_label.pack(side=tk.LEFT, padx=10)

        # Пример линии для демонстрации толщины
        self.preview_line_canvas = tk.Canvas(brush_frame, width=60, height=30, bg='white', bd=1, relief=tk.SUNKEN)
        self.preview_line_canvas.pack(side=tk.LEFT, padx=10)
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

        # График вероятностей
        plot_frame = tk.Frame(root)
        plot_frame.pack(pady=10, padx=10, fill=tk.BOTH, expand=True)

        self.fig, self.ax = plt.subplots(figsize=(8, 4), dpi=100)
        self.fig.subplots_adjust(bottom=0.15, top=0.9, left=0.1, right=0.95)

        self.canvas_plot = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas_plot.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Инициализация пустого предпросмотра
        self.update_preview_image()

    def update_brush_size(self, value):
        """Обновление толщины кисти"""
        self.brush_size = int(value)
        self.brush_value_label.config(text=f"{self.brush_size} px")
        self.update_preview_line()

    def update_preview_line(self):
        """Обновление примера линии в preview_line_canvas"""
        self.preview_line_canvas.delete("all")
        center_y = 15
        self.preview_line_canvas.create_line(10, center_y, 50, center_y,
                                             width=self.brush_size,
                                             fill='black',
                                             capstyle=tk.ROUND)

    def paint(self, event):
        """Рисование на холсте"""
        x, y = event.x, event.y
        if self.last_x is not None and self.last_y is not None:
            self.canvas.create_line(self.last_x, self.last_y, x, y,
                                    width=self.brush_size, fill='white',
                                    capstyle=tk.ROUND, smooth=True)
            self.draw.line([self.last_x, self.last_y, x, y],
                           fill='white', width=self.brush_size)
        self.last_x = x
        self.last_y = y

    def paint_and_update_preview(self, event):
        """Рисование и обновление предпросмотра"""
        self.paint(event)
        self.update_preview_image()

    def reset_last_point(self, event):
        """Сброс последней точки при отпускании мыши"""
        self.last_x = None
        self.last_y = None

    def update_preview_on_release(self, event):
        """Обновление предпросмотра при отпускании мыши"""
        self.reset_last_point(event)
        self.update_preview_image()

    def get_processed_image(self):
        """
        Возвращает обработанное изображение 28x28 (PIL Image)
        в том виде, в каком оно подается в нейросеть.
        Не меняет self.image.
        """
        # Те же шаги, что в preprocess_image, но возвращаем PIL Image
        img_resized = self.image.resize((28, 28), Image.Resampling.LANCZOS)

        # Применяем transforms.ToTensor() и Normalize вручную, чтобы получить
        # изображение для визуализации
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        tensor = transform(img_resized)

        # Обратная нормализация для отображения:
        # value = tensor * 0.3081 + 0.1307
        # Приводим к [0, 1] для отображения
        tensor_denorm = tensor * 0.3081 + 0.1307

        # Клипаем значения в [0, 1]
        tensor_denorm = torch.clamp(tensor_denorm, 0, 1)

        # Преобразуем в PIL Image (28x28)
        img_array = (tensor_denorm.squeeze().numpy() * 255).astype(np.uint8)
        img_processed = Image.fromarray(img_array, mode='L')

        return img_processed

    def update_preview_image(self):
        """Обновление холста предпросмотра"""
        try:
            processed_img = self.get_processed_image()

            # Увеличиваем 28x28 до размера холста предпросмотра
            display_img = processed_img.resize(
                (self.preview_display_size, self.preview_display_size),
                Image.Resampling.NEAREST  # NEAREST чтобы видеть пиксели
            )

            # Конвертируем в PhotoImage для Tkinter
            self.preview_photo = ImageTk.PhotoImage(display_img)

            # Очищаем и обновляем холст
            self.preview_canvas.delete("all")
            self.preview_canvas.create_image(
                self.preview_display_size // 2,
                self.preview_display_size // 2,
                image=self.preview_photo
            )
        except Exception:
            # Если холст пустой, показываем черный квадрат
            black_img = Image.new("L", (self.preview_display_size, self.preview_display_size), "black")
            self.preview_photo = ImageTk.PhotoImage(black_img)
            self.preview_canvas.delete("all")
            self.preview_canvas.create_image(
                self.preview_display_size // 2,
                self.preview_display_size // 2,
                image=self.preview_photo
            )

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

        # Обновляем предпросмотр
        self.update_preview_image()

    def preprocess_image(self):
        """
        Правильная предобработка для MNIST:
        Пользователь рисует белым по черному холсту.
        MNIST обучен на белых цифрах (255) на черном фоне (0).
        Поэтому инверсия НЕ НУЖНА.
        Просто Resize -> ToTensor -> Normalize.
        """
        img_resized = self.image.resize((28, 28), Image.Resampling.LANCZOS)

        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])

        img_tensor = transform(img_resized).unsqueeze(0)
        return img_tensor.to(self.device)

    def recognize_digit(self):
        """Распознавание цифры нейросетью"""
        if self.image.getextrema()[1] < 50:
            messagebox.showwarning("Внимание", "Пожалуйста, нарисуйте цифру более яркой и толстой линией!")
            return

        try:
            # Обновляем предпросмотр перед распознаванием
            self.update_preview_image()

            img_tensor = self.preprocess_image()

            with torch.no_grad():
                output = self.model(img_tensor)
                probabilities = torch.exp(output)
                predicted = output.argmax(dim=1).item()
                confidence = probabilities[0][predicted].item() * 100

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

            self.ax.clear()
            probs = probabilities.cpu().numpy()[0]
            digits = list(range(10))

            bars = self.ax.bar(digits, probs, color='#4682B4', alpha=0.7,
                               edgecolor='black', linewidth=1.5)
            bars[predicted].set_color('#FF6347')

            self.ax.set_xticks(digits)
            self.ax.set_xticklabels(digits, fontsize=10)
            self.ax.set_xlabel("Цифра", fontsize=11, fontweight='bold')
            self.ax.set_ylabel("Вероятность", fontsize=11, fontweight='bold')
            self.ax.set_title("Распределение вероятностей по классам", fontsize=12,
                              fontweight='bold', pad=15)
            self.ax.set_ylim(0, 1.05)
            self.ax.grid(True, alpha=0.3, linestyle='--', axis='y')

            for i, (bar, prob) in enumerate(zip(bars, probs)):
                if prob > 0.05:
                    self.ax.text(bar.get_x() + bar.get_width() / 2,
                                 bar.get_height() + 0.02,
                                 f'{prob:.3f}',
                                 ha='center',
                                 va='bottom',
                                 fontsize=9,
                                 fontweight='bold')

            self.ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, linewidth=1)
            self.fig.tight_layout()
            self.canvas_plot.draw()

        except Exception as e:
            messagebox.showerror("Ошибка", f"Произошла ошибка при распознавании:\n{str(e)}")


# --------------------- Запуск приложения ---------------------
def main():
    print("=" * 50)
    print("РАСПОЗНАВАНИЕ РУКОПИСНЫХ ЦИФР")
    print("=" * 50)

    model, device = load_or_train_model()
    model.eval()

    print("\nЗапуск графического интерфейса...")
    print("Советы для лучшего распознавания:")
    print("- Рисуйте цифру жирной линией (рекомендуется 15-25)")
    print("- Центрируйте цифру на холсте")
    print("- Цифра должна занимать большую часть холста")
    print("- Используйте ползунок для изменения толщины кисти")
    print("- Смотрите на правый холст — именно так нейросеть видит ваш рисунок")

    root = tk.Tk()
    app = DigitRecognizerApp(root, model, device)
    root.mainloop()


if __name__ == "__main__":
    main()