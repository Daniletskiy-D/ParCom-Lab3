import argparse
from pathlib import Path

import numpy as np


def generate_data(rows, cols, output_dir, seed):
    """Создаёт матрицу A и вектор b для решения СЛАУ."""
    rng = np.random.default_rng(seed)

    # Генерируем матрицу со случайными вещественными числами
    A = rng.standard_normal((rows, cols))

    # Создаём вектор с заранее известным решением
    x_true = rng.uniform(-1.0, 1.0, size=cols)

    # Формируем правую часть системы: b = A * x_true
    b = A @ x_true

    # Создаём каталог для входных данных
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Сохраняем размеры: сначала N (столбцы), затем M (строки)
    np.savetxt(
        output_dir / "in.dat",
        [cols, rows],
        fmt="%d"
    )

    # Сохраняем матрицу, вектор правой части и точное решение
    np.savetxt(output_dir / "AData.dat", A, fmt="%.17g")
    np.savetxt(output_dir / "bData.dat", b, fmt="%.17g")
    np.savetxt(output_dir / "xTrue.dat", x_true, fmt="%.17g")

    print(f"Данные сохранены в: {output_dir}")
    print(f"Размер матрицы A: {rows} × {cols}")
    print(f"Длина вектора b: {len(b)}")
    print(f"Начальное значение генератора: {seed}")


def main():
    parser = argparse.ArgumentParser(
        description="Генерация данных для лабораторной работы №3"
    )

    parser.add_argument("--rows", type=int, default=1000)
    parser.add_argument("--cols", type=int, default=500)
    parser.add_argument("--output", default="data")
    parser.add_argument("--seed", type=int, default=15)

    args = parser.parse_args()

    if args.rows <= 0 or args.cols <= 0:
        parser.error("Размеры матрицы должны быть положительными")

    if args.rows < args.cols:
        parser.error("Количество строк должно быть не меньше числа столбцов")

    generate_data(
        args.rows,
        args.cols,
        args.output,
        args.seed
    )


if __name__ == "__main__":
    main()
