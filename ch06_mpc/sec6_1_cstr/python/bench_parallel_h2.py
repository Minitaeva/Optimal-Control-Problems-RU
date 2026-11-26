"""Параллельный ансамблевый бенчмарк для сек. 6_1 (_work/ch06/SPEC.md 0/1,
"параллельный артефакт"). Параллельная единица — один ансамбль из 32 прогонов
БЛИЗОРУКОГО сценария движения по потолку (N = 3, Q = diag(500, 1), R = 0.05),
усеченного до ПЕРВЫХ 10 шагов замкнутого контура: возмущенные начальные состояния
    x0 = (0.9, 1.0) + 1e-2*(Halton(i,2)-0.5, Halton(i,3)-0.5),  i = 1..32
(детерминированный Halton, стандартное радикальное обращение, базы 2 и 3). Каждый прогон:
Ts = 0.1, RK4 с 4 подшагами на период управления, детерминированный протокол двух стартов
из SPEC 0 (реализован внутри cstr_mpc.mpc_step: теплое приближение и
прогноз полного нагрева u = +USAT, выигрывает меньший функционал; на первом шаге
теплое приближение — нули), объект = прогноз (номинальный). Контрольная сумма = сумма по
ансамблю c после шага 10, печать с %.12f; она инвариантна к
числу воркеров, поскольку pool.map возвращает результаты в порядке индексов, а
редукция — последовательная сумма. Воркеры 1, 2, 4, 8, 12, 16, 20, 24 через пул
multiprocessing в spawn-контексте; порожденные воркер-процессы импортируют этот модуль
независимо (guard __main__ предотвращает рекурсию), поэтому воркер-функция
живет на верхнем уровне.

Запуск:  python bench_parallel_h2.py <workers>
Строка данного числа воркеров в ../results/speedup_61_python_h2.csv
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
import cstr_mpc as C      # main защищен __name__ == "__main__"; импорт безопасен

NBENCH_N = 3              # горизонт близорукого сценария
NBENCH_QW = np.array([500.0, 1.0])   # Q = diag(500, 1), R = 0.05 захардкожено в mpc_step
NBENCH_STEPS = 10         # шагов замкнутого контура на прогон


def halton(i, b):
    f, r = 1.0, 0.0
    while i > 0:
        f /= b
        r += f * (i % b)
        i //= b
    return r


def bench_x0(i):
    return (0.9 + 1e-2 * (halton(i, 2) - 0.5), 1.0 + 1e-2 * (halton(i, 3) - 0.5))


def run_myopic_10(i):
    """Воркер верхнего уровня: один возмущенный прогон — первые 10 шагов замкнутого контура
    близорукого сценария; возвращает c после последнего (10-го) шага."""
    x = np.array(bench_x0(i), float)
    us = np.zeros(NBENCH_N)               # теплое приближение первого шага = нули
    for k in range(NBENCH_STEPS):
        res = C.mpc_step(x, us, NBENCH_N, NBENCH_QW)   # протокол двух стартов внутри
        uv = list(res.x)
        us = np.array(uv[1:] + [uv[-1]])  # теплый старт: сдвиг на один
        x = C.rk4(x, uv[0], C.TS, C.NSUB)              # объект = прогноз (номинальный)
    return float(x[0])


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
        ref += run_myopic_10(i)
    print("reference checksum sum_c10=%.12f" % ref)

    times = []
    ctx = get_context("spawn")
    pool = ctx.Pool(processes=w)          # один пул на число воркеров, переиспользуется между повторами
    try:
        for rep in range(3):
            t0 = time.perf_counter()
            cs = pool.map(run_myopic_10, list(range(1, 33)))   # результаты в порядке индексов
            times.append(time.perf_counter() - t0)
            chk = float(sum(cs))          # последовательная редукция по результатам в порядке индексов
            if abs(chk - ref) > 1e-9 * (1.0 + abs(ref)):
                raise RuntimeError("checksum drift across reps/worker counts: %r vs %r" % (chk, ref))
            print("workers=%d rep=%d checksum=%.12f seconds=%.6f" % (w, rep + 1, chk, times[-1]))
    finally:
        pool.close()
        pool.join()
    times.sort()
    write_speedup_row(os.path.join(outdir, "speedup_61_python_h2.csv"),
                      w, times[1], times[0], times[1], times[2])
    print("wrote speedup_61_python_h2.csv (workers=%d)" % w)


if __name__ == "__main__":
    main()
