import cv2
import os
import matplotlib.pyplot as plt
import numpy as np
from tkinter import Tk, filedialog, simpledialog


def compare_smart(target_img, target_hist, folder_path):
    best_score = 0.0

    if not os.path.exists(folder_path):
        return 0.0

    edges_target = cv2.Canny(target_img, 50, 150)
    density_target = np.sum(edges_target) / 255

    files = os.listdir(folder_path)

    for filename in files:
        path = os.path.join(folder_path, filename)
        if not filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue

        img_ref = cv2.imread(path)
        if img_ref is None: continue

        img_ref_gray = cv2.cvtColor(img_ref, cv2.COLOR_BGR2GRAY)

        hist_ref = cv2.calcHist([img_ref_gray], [0], None, [256], [0, 256])
        cv2.normalize(hist_ref, hist_ref, 0, 1, cv2.NORM_MINMAX)

        color_score = cv2.compareHist(hist_ref, target_hist, cv2.HISTCMP_CORREL)

        if color_score > 0.7:
            edges_ref = cv2.Canny(img_ref_gray, 50, 150)
            density_ref = np.sum(edges_ref) / 255

            diff = abs(density_target - density_ref)

            if diff > 2000:
                color_score -= 0.3
            if diff > 5000:
                color_score -= 0.5

        if color_score > best_score:
            best_score = color_score

    return best_score


def solve_strict_task():
    root = Tk()
    root.withdraw()

    base_dir = os.getcwd()
    dataset_dir = os.path.join(base_dir, 'dataset')

    known_planets = ['mars', 'venus', 'saturn', 'earth']

    if not os.path.exists(dataset_dir):
        print("ОШИБКА: Папка dataset не найдена!")
        return

    print("\n=== ВЫБЕРИТЕ ФОТО (Порог точности 80%) ===")
    target_path = filedialog.askopenfilename()
    if not target_path: return

    img_bgr = cv2.imread(target_path)
    if img_bgr is None: return

    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    img_edges = cv2.Canny(img_gray, 50, 150)

    hist_target = cv2.calcHist([img_gray], [0], None, [256], [0, 256])
    cv2.normalize(hist_target, hist_target, 0, 1, cv2.NORM_MINMAX)

    best_percentage = 0
    predicted_planet = "Unknown"

    print("Анализирую базу данных...")

    # Перебор планет
    for planet_name in known_planets:
        folder_path = os.path.join(dataset_dir, planet_name)

        score = compare_smart(img_gray, hist_target, folder_path)
        percent = round(score * 100)

        print(f" -> Сходство с {planet_name}: {percent}%")

        if percent > best_percentage:
            best_percentage = percent
            predicted_planet = planet_name.capitalize()

    if best_percentage < 80:
        print(f"\nВердикт: НЕИЗВЕСТНАЯ ПЛАНЕТА (Лучшее совпадение всего {best_percentage}%)")
        verdict = "НЕИЗВЕСТНАЯ ПЛАНЕТА"
        color_text = 'red'

        user_input = simpledialog.askstring("Unknown",
                                            f"Сходство низкое ({best_percentage}%).\nВведите название планеты:")
        if user_input:
            verdict += f"\n(Вы ввели: {user_input})"

    else:
        print(f"\nВердикт: {predicted_planet} ({best_percentage}%)")
        verdict = f"{predicted_planet} ({best_percentage}%)"
        color_text = 'green'

    plt.figure(figsize=(16, 6))
    plt.suptitle(verdict, fontsize=18, color=color_text, fontweight='bold')

    plt.subplot(1, 3, 1);
    plt.title("Оригинал")
    plt.imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB));
    plt.axis('off')

    plt.subplot(1, 3, 2);
    plt.title("Ч/Б")
    plt.imshow(img_gray, cmap='gray');
    plt.axis('off')

    plt.subplot(1, 3, 3);
    plt.title("Рельеф")
    plt.imshow(img_edges, cmap='gray');
    plt.axis('off')

    plt.show()


if __name__ == "__main__":
    solve_strict_task()