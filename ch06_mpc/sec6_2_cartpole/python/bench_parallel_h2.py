"""Параллельный ансамблевый бенчмарк для сек. 6_2 (_work/ch06/SPEC.md 0/2/2b,
"параллельный артефакт"). Параллельная единица — один ансамбль из 32 прогонов
расчета с терминальным P, идущего по границе: возмущенные начальные углы
    phi0 = 0.5 + 5e-3*(Halton(i,2)-0.5),  i = 1..32
(детерминированный Halton, стандартное радикальное обращение, база 2; x0 = (0, 0, phi0, 0)),
каждый прогон = ПЕРВЫЕ 100 шагов замкнутого контура базовой настройки
(N = 20, Ts = 0.01, терминальный вес P = решение DARE, объект = нелинейный RK4
один шаг за период). Конденсированные матрицы QP (build_condensed с P из
dare) строятся внутри каждой воркер-задачи — dare и build_condensed
дешевы, и каждая задача полностью независима. Контрольная сумма = сумма по
ансамблю phi после шага 100, печать с %.12f; она инвариантна к
числу воркеров, поскольку pool.map возвращает результаты в порядке индексов, а
редукция — последовательная сумма. Воркеры 1, 2, 4, 8, 12, 16, 20, 24 через пул
multiprocessing в spawn-контексте; порожденные воркер-процессы импортируют этот модуль
независимо (guard __main__ предотвращает рекурсию), поэтому воркер-функция
живет на верхнем уровне.

Запуск:  python bench_parallel_h2.py <workers>
Строка данного числа воркеров в ../results/speedup_62_python_h2.csv
создается/обновляется (заголовок пишется при первом создании); столбец ускорения
пересчитывается относительно сохраненной медианы workers = 1, поэтому сначала запустите workers = 1.
Копия для host-2 (Intel Core Ultra 9 275HX, 8 P-ядер + 16 E-ядер = 24 логических ядра;
сетка воркеров 1..24). Протокол в остальном идентичен бенчмарку host-1.
"""
import os
import sys
import time
from multiprocessing import Pool, get_context

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cartpole_mpc as C  # main защищен __name__ == "__main__"; импорт безопасен

NBENCH_N = 20             # горизонт базовой настройки
NBENCH_TS = 0.01          # период управления базовой настройки
NBENCH_STEPS = 100        # шагов замкнутого контура на прогон


def halton(i, b):
    f, r = 1.0, 0.0
    while i > 0:
        f /= b
        r += f * (i % b)
        i //= b
    return r


def bench_phi0(i):
    return 0.5 + 5e-3 * (halton(i, 2) - 0.5)   # 0.5 = старт движения по границе (SPEC 2b)


def run_phi100(i):
    """Воркер верхнего уровня: один возмущенный прогон — первые 100 шагов замкнутого контура
    базовой настройки; возвращает phi после последнего (100-го) шага. Конденсированный
    расчет перестраивается для каждой задачи (dare + build_condensed дешевы)."""
    N, ts = NBENCH_N, NBENCH_TS
    A, B = C.linear_ab()
    Ad, Bd, Qd, Rd = C.discretize(A, B, ts)
    P, _K = C.dare(Ad, Bd, Qd, Rd)             # терминальный вес = решение DARE
    H, T, Sfree, Qbar, _Rbar = C.build_condensed(Ad, Bd, Qd, Rd, P, N)
    Cm = np.vstack([np.eye(N), -np.eye(N)])
    d = np.full(2 * N, C.USAT)
    x = np.array([0.0, 0.0, bench_phi0(i), 0.0])
    for k in range(NBENCH_STEPS):
        g = T.T @ Qbar @ (Sfree @ x)
        u, _nact, ok = C.gi_qp(H, g, Cm, d)
        if not ok:
            raise RuntimeError("QP бенчмарка не сошлась на шаге %d для i=%d" % (k, i))
        u1 = min(max(u[0], -C.USAT), C.USAT)   # защитная отсечка (QP соблюдает границу)
        x = C.rk4(x, u1, ts)                   # объект = нелинейный RK4, шаг за период
    return float(x[2])


def write_speedup_row(path, w, med, s1, s2, s3):
    """Создает/обновляет строку числа воркеров w; столбец ускорения
    пересчитывается для всех строк относительно сохраненной медианы workers = 1."""
    rows = {}
    if os.path.isfile(path):
        with open(path) as f:
            lines = [l.strip() for l in f if l.strip()]
        for l in lines[1:]:
            p = l.split(",")
            rows[int(p[0])] = (float(p[1]), float(p[3]), float(p[4]), float(p[5]))
    rows[w] = (med, s1, s2, s3)
    base = rows.get(1, (0.0, 0.0, 0.0, 0.0))[0]
    if w != 1 and base <= 0.0:
        raise SystemExit("no workers=1 baseline in %s; run `python bench_parallel_h2.py 1` first" % path)
    with open(path, "w") as f:
        f.write("workers,median_seconds,speedup,sample1,sample2,sample3\n")
        for wv in sorted(rows):
            medv, a, b, c = rows[wv]
            sp = 1.0 if wv == 1 else base / medv
            f.write("%d,%.6f,%.6f,%.6f,%.6f,%.6f\n" % (wv, medv, sp, a, b, c))


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: python bench_parallel_h2.py <workers>")
    w = int(sys.argv[1])
    if w not in (1, 2, 4, 8, 12, 16, 20, 24):
        raise SystemExit("workers must be one of 1, 2, 4, 8, 12, 16, 20, 24 (got %d)" % w)
    outdir = os.path.join(os.path.dirname(HERE), "results")
    os.makedirs(outdir, exist_ok=True)

    # последовательный опорный ансамбль: источник контрольной суммы (заодно прогревает импорты)
    ref = 0.0
    for i in range(1, 33):
        ref += run_phi100(i)
    print("reference checksum sum_phi100=%.12f" % ref)

    times = []
    ctx = get_context("spawn")
    pool = ctx.Pool(processes=w)          # один пул на число воркеров, переиспользуется между повторами
    try:
        for rep in range(3):
            t0 = time.perf_counter()
            ps = pool.map(run_phi100, list(range(1, 33)))   # результаты в порядке индексов
            times.append(time.perf_counter() - t0)
            chk = float(sum(ps))          # последовательная редукция по результатам в порядке индексов
            if abs(chk - ref) > 1e-9 * (1.0 + abs(ref)):
                raise RuntimeError("checksum drift across reps/worker counts: %r vs %r" % (chk, ref))
            print("workers=%d rep=%d checksum=%.12f seconds=%.6f" % (w, rep + 1, chk, times[-1]))
    finally:
        pool.close()
        pool.join()
    times.sort()
    write_speedup_row(os.path.join(outdir, "speedup_62_python_h2.csv"),
                      w, times[1], times[0], times[1], times[2])
    print("wrote speedup_62_python_h2.csv (workers=%d)" % w)


if __name__ == "__main__":
    main()
