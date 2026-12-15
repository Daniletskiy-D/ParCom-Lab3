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


def conjugate_gradient_simple(A_part, b_part, N, comm):
    """Упрощённая параллельная реализация метода сопряжённых градиентов."""
    x = np.zeros(N, dtype=np.float64)

    # Вычисляем начальную невязку.
    r_local = A_part.T @ (A_part @ x - b_part)
    r = np.empty(N, dtype=np.float64)
    comm.Allreduce(r_local, r, op=MPI.SUM)

    p = r.copy()
    rr = np.dot(r, r)
    initial_norm = np.sqrt(rr)

    if initial_norm == 0.0:
        return x, 0, 0.0, True

    for iteration in range(1, N + 1):
        # Каждый процесс вычисляет свою часть произведения A.T @ A @ p.
        q_local = A_part.T @ (A_part @ p)
        q = np.empty(N, dtype=np.float64)
        comm.Allreduce(q_local, q, op=MPI.SUM)

        alpha = rr / np.dot(p, q)
        x -= alpha * p
        r -= alpha * q

        rr_new = np.dot(r, r)
        residual = np.sqrt(rr_new)

        if residual <= 1e-12 * initial_norm:
            return x, iteration, residual, True

        beta = rr_new / rr
        p = r + beta * p
        rr = rr_new

    return x, N, residual, False


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    data_dir = Path(__file__).resolve().parent.parent / "data"

    # Чтение исходных данных выполняет только главный процесс.
    if rank == 0:
        N, M = map(int, np.loadtxt(data_dir / "in.dat", dtype=int))
        A = np.loadtxt(data_dir / "AData.dat").reshape(M, N)
        b = np.loadtxt(data_dir / "bData.dat")
        x_true = np.loadtxt(data_dir / "xTrue.dat")
    else:
        N = M = None
        A = b = x_true = None

    # Передаём размеры задачи остальным процессам.
    dimensions = np.array(
        [N, M] if rank == 0 else [0, 0],
        dtype=np.int32
    )
    comm.Bcast(dimensions, root=0)
    N, M = map(int, dimensions)

    # Распределяем строки матрицы и соответствующие элементы b.
    counts, displs = split_counts(M, size)
    local_M = counts[rank]

    A_part = np.empty((local_M, N), dtype=np.float64)
    b_part = np.empty(local_M, dtype=np.float64)

    comm.Scatterv(
        [A.ravel(), counts * N, displs * N, MPI.DOUBLE]
        if rank == 0 else None,
        A_part,
        root=0
    )
    comm.Scatterv(
        [b, counts, displs, MPI.DOUBLE]
        if rank == 0 else None,
        b_part,
        root=0
    )

    comm.Barrier()
    start_time = MPI.Wtime()

    x, iterations, residual, converged = conjugate_gradient_simple(
        A_part, b_part, N, comm
    )

    comm.Barrier()
    parallel_time = MPI.Wtime() - start_time
    parallel_time = comm.reduce(
        parallel_time,
        op=MPI.MAX,
        root=0
    )

    if rank == 0:
        x_numpy = np.linalg.lstsq(A, b, rcond=None)[0]

        print(f"Размер матрицы: {M} × {N}")
        print(f"Количество процессов: {size}")
        print(f"Количество итераций: {iterations}")
        print(f"Сходимость достигнута: {converged}")
        print(
            f"Совпадение с NumPy: "
            f"{np.allclose(x, x_numpy, rtol=1e-8, atol=1e-10)}"
        )
        print(
            f"Ошибка относительно известного решения: "
            f"{np.linalg.norm(x - x_true):.12e}"
        )
        print(f"Норма невязки: {residual:.12e}")
        print(f"Параллельное время: {parallel_time:.6f} сек.")


if __name__ == "__main__":
    main()
