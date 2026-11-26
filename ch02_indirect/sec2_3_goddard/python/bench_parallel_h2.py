# -*- coding: utf-8 -*-
"""Параллельный ансамблевый бенчмарк для sec2_3 (книга, раздел 2.3, таблица
tab:goddard_speedup).  Параллельная единица — один полный детерминированный
ансамбль из M = 64 членов: член i стартует замороженную систему стрельбы
6x6 из точки
    z0_i = z* + 1e-3 (halton(i,j) - 0.5),  j = 1..6,
с базами Холтона (2, 3, 5, 7, 11, 13); не сошедшиеся члены повторяют
попытку из точного z* (детерминированный откат).  Замороженная реализация
принадлежит goddard.py и импортируется отсюда (её main защищён); точное z*
детерминированно решается заново из замороженного старта.  Контрольная
сумма
    S = sum_i (t_1,i + t_2,i + t_f,i + h_i(t_f))
по членам в фиксированном порядке индексов побитово совпадает для любого
числа воркеров P (значение книги: S = 83.70391090604).

Протокол (замороженный, как в goddard.main): один последовательный
референсный ансамбль служит источником контрольной суммы и прогревом;
затем для каждого P один нетаймированный полный разогревочный проход и
3 таймированных прохода ансамбля; медиана = средний из 3 замеров.  Числа
воркеров задаются в командной строке (любые положительные целые, несколько
можно перебрать за один запуск):

Запуск:  python bench_parallel.py <воркеры> [<воркеры> ...]

Строка каждого числа воркеров в ../results/speedup_23_python.csv
создаётся/обновляется (заголовок пишется при первом создании); столбец
speedup пересчитывается относительно сохранённой медианы workers = 1,
поэтому сначала запустите workers = 1.
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import goddard as G             # main защищён проверкой __name__ == "__main__"; импорт безопасен

CSV_NAME = "speedup_23_python_h2.csv"   # host-2 copy (Core Ultra 9 275HX, 24 logical cores; grid 1..24)


def write_speedup_row(path, w, med, s1, s2, s3):
    """Создать/обновить строку числа воркеров w; столбец speedup
    пересчитывается для всех строк относительно сохранённой медианы
    workers = 1."""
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
        raise SystemExit("в %s нет базовой строки workers=1; сначала выполните `python bench_parallel.py 1`" % path)
    with open(path, "w") as f:
        f.write("workers,median_seconds,speedup,sample1,sample2,sample3\n")
        for wv in sorted(rows):
            medv, a, b, c = rows[wv]
            sp = 1.0 if wv == 1 else base / medv
            f.write("%d,%.6f,%.6f,%.6f,%.6f,%.6f\n" % (wv, medv, sp, a, b, c))


def chunks_for(zstar, seeds, p):
    """Разбиение начальных приближений ансамбля на P частей (замороженная
    идиома: границы по linspace)."""
    bounds = np.linspace(0, len(seeds), p + 1).astype(int)
    return [{"zstar": list(zstar), "seeds": seeds[bounds[i]:bounds[i + 1]]}
            for i in range(p)]


def checksum_of(flat):
    """контрольная сумма = sum_i (t1 + t2 + tf + h(tf)), фиксированный
    порядок индексов."""
    cks = 0.0
    for (a1, a2, a3, hh) in flat:
        cks += a1 + a2 + a3 + hh
    return cks


def main():
    if len(sys.argv) < 2:
        raise SystemExit("использование: python bench_parallel.py <воркеры> [<воркеры> ...]")
    try:
        ps = [int(a) for a in sys.argv[1:]]
    except ValueError:
        raise SystemExit("числа воркеров должны быть целыми: %r" % sys.argv[1:])
    if any(p < 1 for p in ps):
        raise SystemExit("числа воркеров должны быть >= 1 (получено %r)" % ps)
    outdir = os.path.join(os.path.dirname(HERE), "results")
    os.makedirs(outdir, exist_ok=True)

    # точное z* из ЗАМОРОЖЕННОГО старта (детерминированно, как в goddard.main)
    z, R, n, ok = G.newton(G.Z0)
    assert ok, "Ньютон не сошёлся из замороженного старта"
    seeds = G.ensemble_seeds(z, G.M)

    # последовательный референсный ансамбль: источник контрольной суммы и прогрев
    ref = checksum_of(G.solve_chunk({"zstar": list(z), "seeds": seeds}))
    print("референсная контрольная сумма S=%.11f" % ref)

    for w in ps:
        chunks = chunks_for(z, seeds, w)
        times = []
        with Pool(w) as pool:
            pool.map(G.solve_chunk, chunks)          # прогрев (без таймирования)
            for _ in range(3):
                t0 = time.perf_counter()
                out = pool.map(G.solve_chunk, chunks)
                times.append(time.perf_counter() - t0)
        cks = checksum_of([r for chunk in out for r in chunk])
        if cks != ref:
            raise SystemExit("контрольная сумма разошлась по reps/числам воркеров: %r vs %r" % (cks, ref))
        print("workers=%d контрольная сумма=%.11f секунды=%s"
              % (w, cks, " ".join("%.6f" % t for t in sorted(times))))
        times.sort()
        write_speedup_row(os.path.join(outdir, CSV_NAME),
                          w, times[1], times[0], times[1], times[2])
    print("записан %s" % CSV_NAME)


if __name__ == "__main__":
    main()
