# -*- coding: utf-8 -*-
"""Параллельный ансамблевый бенчмарк для sec2_2 (книга, раздел 2.2, таблица
tab:zermelo_speedup).  Параллельная единица — один полный детерминированный
ансамбль из M = 64 целей Цермело, возмущённых по Холтону: член i возмущает
цель
    x1_i = 100 (1 + 0.3 (u_i - 0.5)),  y1_i = 30 (1 + 0.6 (v_i - 0.5)),
u_i = Halton(i, 2), v_i = Halton(i, 3) (радикальная инверсия), затем
выполняется полный решатель стрельбы 5x5 по ПМП с детерминированной
лестницей начальных приближений из аналитического бенчмарка.  Замороженная
реализация принадлежит zermelo.py и импортируется отсюда (её main защищён);
члены без аналитического корня пропускаются и считаются.  Контрольная
сумма
    S = sum_i (T_i + 0.01 t_s,i + 0.001 theta*_i)
по достижимым членам в фиксированном порядке индексов побитово совпадает
для любого числа воркеров P (значение книги: S = 1288.55696516).

Протокол (замороженный, как в zermelo.main): один последовательный
референсный ансамбль служит источником контрольной суммы и прогревом;
затем для каждого P один нетаймированный полный разогревочный проход и
3 таймированных прохода ансамбля; медиана = средний из 3 замеров.  Числа
воркеров задаются в командной строке (любые положительные целые, несколько
можно перебрать за один запуск):

Запуск:  python bench_parallel.py <воркеры> [<воркеры> ...]

Строка каждого числа воркеров в ../results/speedup_22_python.csv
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
import zermelo as Z             # main защищён проверкой __name__ == "__main__"; импорт безопасен

CSV_NAME = "speedup_22_python_h2.csv"   # host-2 copy (Core Ultra 9 275HX, 24 logical cores; grid 1..24)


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


def chunks_for(xy_ok, p):
    """Разбиение достижимых целей на P частей (замороженная идиома:
    границы по linspace)."""
    bounds = np.linspace(0, len(xy_ok), p + 1).astype(int)
    return [xy_ok[bounds[i]:bounds[i + 1]].tolist() for i in range(p)]


def checksum_of(flat):
    """контрольная сумма = sum_i (T_i + 0.01 t_s,i + 0.001 theta*_i),
    фиксированный порядок индексов."""
    return sum(T + 0.01 * ts_i + 0.001 * th for (T, ts_i, th) in flat)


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

    XY = Z.ensemble_targets(Z.M)
    an_all = Z.analytic_grid(XY)
    ok = [i for i, a in enumerate(an_all) if a is not None]
    skipped = Z.M - len(ok)
    XY_ok = XY[ok]
    if skipped:
        print("ансамбль: %d член(ов) недостижимы (нет аналитического корня), пропущены" % skipped)

    # последовательный референсный ансамбль: источник контрольной суммы и прогрев
    ref = checksum_of(Z.solve_chunk(XY_ok.tolist()))
    print("референсная контрольная сумма S=%.12g" % ref)

    for w in ps:
        chunks = chunks_for(XY_ok, w)
        times = []
        with Pool(w) as pool:
            pool.map(Z.solve_chunk, chunks)          # прогрев (без таймирования)
            for _ in range(3):
                t0 = time.perf_counter()
                out = pool.map(Z.solve_chunk, chunks)
                times.append(time.perf_counter() - t0)
        flat = [r for chunk in out for r in chunk]
        cks = checksum_of(flat)
        if cks != ref:
            raise SystemExit("контрольная сумма разошлась по reps/числам воркеров: %r vs %r" % (cks, ref))
        print("workers=%d контрольная сумма=%.12g секунды=%s"
              % (w, cks, " ".join("%.6f" % t for t in sorted(times))))
        times.sort()
        write_speedup_row(os.path.join(outdir, CSV_NAME),
                          w, times[1], times[0], times[1], times[2])
    print("записан %s" % CSV_NAME)


if __name__ == "__main__":
    main()
