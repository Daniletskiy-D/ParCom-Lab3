from pathlib import Path

import numpy as np


def conjugate_gradient(A, b, tolerance=1e-12, max_iter=None):
    """Решает задачу методом сопряжённых градиентов."""
    _, columns = A.shape

    if max_iter is None:
        max_iter = columns

    # Начальное приближение и начальная невязка
    x = np.zeros(columns, dtype=np.float64)
    r = A.T @ (A @ x - b)
    p = r.copy()

    rr = np.dot(r, r)
    initial_norm = np.sqrt(rr)

    if initial_norm == 0.0:
        return x, 0, 0.0, True

    # Основной итерационный цикл
    for iteration in range(1, max_iter + 1):
        q = A.T @ (A @ p)
        denominator = np.dot(p, q)

        if denominator <= 0.0 or not np.isfinite(denominator):
            raise ArithmeticError(
                "Нарушено условие положительной определённости"
            )

        alpha = rr / denominator

        x -= alpha * p
        r -= alpha * q

        rr_new = np.dot(r, r)
        residual_norm = np.sqrt(rr_new)

        # Проверяем относительную норму невязки
        if residual_norm <= tolerance * initial_norm:
            return x, iteration, residual_norm, True

        beta = rr_new / rr
        p = r + beta * p
        rr = rr_new

    return x, max_iter, residual_norm, False


def main():
    project_dir = Path(__file__).resolve().parent.parent
    data_dir = project_dir / "data"

    # Читаем размеры матрицы: сначала N, затем M
    N, M = map(int, np.loadtxt(data_dir / "in.dat", dtype=int))

    A = np.loadtxt(data_dir / "AData.dat").reshape(M, N)
    b = np.loadtxt(data_dir / "bData.dat").reshape(M)
    x_true = np.loadtxt(data_dir / "xTrue.dat").reshape(N)

    # Решаем систему методом сопряжённых градиентов
    x_cg, iterations, normal_residual, converged = (
        conjugate_gradient(A, b)
    )

    # Получаем эталонное решение средствами NumPy
    x_numpy = np.linalg.lstsq(A, b, rcond=None)[0]

    # Вычисляем показатели точности
    solution_error = np.linalg.norm(x_cg - x_numpy)
    true_error = np.linalg.norm(x_cg - x_true)
    equation_residual = np.linalg.norm(A @ x_cg - b)

    print(f"Размер матрицы: {M} × {N}")
    print(f"Количество итераций: {iterations}")
    print(f"Сходимость достигнута: {converged}")
    print(
        f"Решения совпадают: "
        f"{np.allclose(x_cg, x_numpy, rtol=1e-8, atol=1e-10)}"
    )
    print(f"Ошибка относительно NumPy: {solution_error:.12e}")
    print(f"Ошибка относительно известного решения: {true_error:.12e}")
    print(f"Норма невязки нормальных уравнений: {normal_residual:.12e}")
    print(f"Норма невязки Ax - b: {equation_residual:.12e}")


if __name__ == "__main__":
    main()
