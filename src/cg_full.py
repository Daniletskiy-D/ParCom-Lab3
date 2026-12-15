from pathlib import Path

from mpi4py import MPI
import numpy as np


def split_counts(total, size):
    """Распределяет элементы массива между процессами."""
    counts = np.array(
        [total // size + (i < total % size) for i in range(size)],
        dtype=np.int32
    )

    displs = np.zeros(size, dtype=np.int32)
    displs[1:] = np.cumsum(counts[:-1])

    return counts, displs


def allreduce_sum(comm, value):
    """Суммирует скалярные значения всех процессов."""
    send = np.array([value], dtype=np.float64)
    recv = np.empty(1, dtype=np.float64)

    comm.Allreduce(send, recv, op=MPI.SUM)

    return recv[0]


def conjugate_gradient_full(
    A_part, b_part, x_part, counts_N, displs_N, comm
):
    """Полная параллельная реализация метода сопряжённых градиентов."""
    N = int(np.sum(counts_N))
    rank = comm.Get_rank()
    local_N = counts_N[rank]

    # Выделяем память для полных и локальных векторов
    x_full = np.empty(N, dtype=np.float64)
    p_full = np.empty(N, dtype=np.float64)
    r_part = np.empty(local_N, dtype=np.float64)
    q_part = np.empty(local_N, dtype=np.float64)

    # Собираем начальное приближение на всех процессах
    comm.Allgatherv(
        x_part,
        [x_full, counts_N, displs_N, MPI.DOUBLE]
    )

    # Вычисляем начальную невязку
    r_temp = A_part.T @ (A_part @ x_full - b_part)

    comm.Reduce_scatter(
        r_temp,
        r_part,
        recvcounts=counts_N,
        op=MPI.SUM
    )

    # Начальное направление поиска
    p_part = r_part.copy()

    rr = allreduce_sum(comm, np.dot(r_part, r_part))
    initial_norm = np.sqrt(rr)

    if initial_norm == 0.0:
        return x_part, 0, 0.0, True

    # Основной итерационный цикл
    for iteration in range(1, N + 1):

        # Собираем полный вектор направления поиска
        comm.Allgatherv(
            p_part,
            [p_full, counts_N, displs_N, MPI.DOUBLE]
        )

        # Вычисляем локальный вклад в A.T @ A @ p
        q_temp = A_part.T @ (A_part @ p_full)

        # Суммируем результаты и распределяем части вектора
        comm.Reduce_scatter(
            q_temp,
            q_part,
            recvcounts=counts_N,
            op=MPI.SUM
        )

        # Вычисляем коэффициент alpha
        denominator = allreduce_sum(
            comm,
            np.dot(p_part, q_part)
        )

        alpha = rr / denominator

        # Обновляем решение и невязку
        x_part -= alpha * p_part
        r_part -= alpha * q_part

        rr_new = allreduce_sum(
            comm,
            np.dot(r_part, r_part)
        )

        residual = np.sqrt(rr_new)

        # Проверяем условие сходимости
        if residual <= 1e-12 * initial_norm:
            return x_part, iteration, residual, True

        # Обновляем направление поиска
        beta = rr_new / rr
        p_part = r_part + beta * p_part
        rr = rr_new

    return x_part, N, residual, False


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    data_dir = Path(__file__).resolve().parent.parent / "data"

    # Нулевой процесс загружает исходные данные
    if rank == 0:
        N, M = map(int, np.loadtxt(data_dir / "in.dat", dtype=int))
        A = np.loadtxt(data_dir / "AData.dat").reshape(M, N)
        b = np.loadtxt(data_dir / "bData.dat")
        x_true = np.loadtxt(data_dir / "xTrue.dat")
    else:
        N = M = None
        A = b = x_true = None

    # Передаём размеры всем процессам
    dimensions = np.array(
        [N, M] if rank == 0 else [0, 0],
        dtype=np.int32
    )
    comm.Bcast(dimensions, root=0)
    N, M = map(int, dimensions)

    # Рассчитываем распределение строк и столбцов
    counts_M, displs_M = split_counts(M, size)
    counts_N, displs_N = split_counts(N, size)

    local_M = counts_M[rank]
    local_N = counts_N[rank]

    # Выделяем память для локальных частей матрицы и векторов
    A_part = np.empty((local_M, N), dtype=np.float64)
    b_part = np.empty(local_M, dtype=np.float64)
    x_part = np.zeros(local_N, dtype=np.float64)

    # Распределяем матрицу A и вектор b
    comm.Scatterv(
        [A.ravel(), counts_M * N, displs_M * N, MPI.DOUBLE]
        if rank == 0 else None,
        A_part,
        root=0
    )

    comm.Scatterv(
        [b, counts_M, displs_M, MPI.DOUBLE]
        if rank == 0 else None,
        b_part,
        root=0
    )

    # Распределяем начальное приближение x = 0
    x = np.zeros(N, dtype=np.float64) if rank == 0 else None

    comm.Scatterv(
        [x, counts_N, displs_N, MPI.DOUBLE]
        if rank == 0 else None,
        x_part,
        root=0
    )

    # Измеряем время вычислительного ядра
    comm.Barrier()
    start_time = MPI.Wtime()

    x_part, iterations, residual, converged = conjugate_gradient_full(
        A_part, b_part, x_part, counts_N, displs_N, comm
    )

    comm.Barrier()
    parallel_time = MPI.Wtime() - start_time

    parallel_time = comm.reduce(
        parallel_time,
        op=MPI.MAX,
        root=0
    )

    # Собираем итоговое решение на нулевом процессе
    if rank == 0:
        x_result = np.empty(N, dtype=np.float64)
    else:
        x_result = None

    comm.Gatherv(
        x_part,
        [x_result, counts_N, displs_N, MPI.DOUBLE]
        if rank == 0 else None,
        root=0
    )

    # Проверяем результат с помощью NumPy
    if rank == 0:
        x_numpy = np.linalg.lstsq(A, b, rcond=None)[0]

        print(f"Размер матрицы: {M} × {N}")
        print(f"Количество процессов: {size}")
        print(f"Количество итераций: {iterations}")
        print(f"Сходимость достигнута: {converged}")
        print(
            f"Совпадение с NumPy: "
            f"{np.allclose(x_result, x_numpy, rtol=1e-8, atol=1e-10)}"
        )
        print(
            f"Ошибка относительно известного решения: "
            f"{np.linalg.norm(x_result - x_true):.12e}"
        )
        print(f"Норма невязки: {residual:.12e}")
        print(f"Параллельное время: {parallel_time:.6f} сек.")


if __name__ == "__main__":
    main()
