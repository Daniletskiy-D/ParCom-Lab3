from pathlib import Path
import csv

import matplotlib.pyplot as plt


PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_FILE = PROJECT_DIR / "results" / "performance.csv"
IMAGES_DIR = PROJECT_DIR / "images"


def load_results():
    """Загружает результаты измерений из CSV-файла."""
    results = {"full": [], "simple": []}

    with RESULTS_FILE.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            results[row["implementation"]].append({
                "processes": int(row["processes"]),
                "mean_time": float(row["mean_time"]),
                "speedup": float(row["speedup"]),
                "efficiency": float(row["efficiency"]),
            })

    for implementation in results:
        results[implementation].sort(
            key=lambda item: item["processes"]
        )

    return results


def plot_metric(results, metric, ylabel, filename, title):
    """Строит график заданного показателя для двух реализаций."""
    plt.figure(figsize=(8, 5))

    for implementation, label in (
        ("full", "Полная реализация"),
        ("simple", "Упрощённая реализация"),
    ):
        rows = results[implementation]
        x_values = [row["processes"] for row in rows]
        y_values = [row[metric] for row in rows]
        plt.plot(x_values, y_values, marker="o", label=label)

    plt.xlabel("Количество MPI-процессов")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.xticks([1, 2, 4, 8])
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / filename, dpi=160)
    plt.close()


def main():
    """Создаёт графики времени, ускорения и эффективности."""
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    results = load_results()

    plot_metric(
        results,
        "mean_time",
        "Время выполнения, сек.",
        "execution_time.png",
        "Время выполнения MPI-реализаций",
    )
    plot_metric(
        results,
        "speedup",
        "Ускорение",
        "speedup.png",
        "Ускорение MPI-реализаций",
    )
    plot_metric(
        results,
        "efficiency",
        "Эффективность",
        "efficiency.png",
        "Эффективность MPI-реализаций",
    )

    print("Графики сохранены в каталоге images/")


if __name__ == "__main__":
    main()
