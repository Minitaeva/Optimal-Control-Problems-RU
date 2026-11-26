# -*- coding: utf-8 -*-
"""Параллельный ансамблевый бенчмарк для sec2_1 (книга, раздел 2.1, таблица
tab:brach_speedup).  Параллельная единица — один полный детерминированный
ансамбль из M = 256 брахистохронных задач, возмущённых по Холтону: член i
возмущает концы
    x1_i = x1 (1 + 0.1 (u_i - 0.2)),  y1_i = y1 (1 + 0.1 (v_i - 0.2)),
u_i = Halton(i, 2), v_i = Halton(i, 3) (радикальная инверсия), затем для
него выполняются полный защищённый ньютоновский решатель стрельбы И полная
оптимизация alpha* золотым сечением.  Замороженная реализация принадлежит
brachistochrone.py и импортируется отсюда (её main защищён).  Контрольная
сумма
    S = sum_i (T*_i + 0.01 alpha*_i)
накапливается в фиксированном порядке членов, поэтому она побитово
совпадает для любого числа воркеров P (значение книги: S = 148.952...).

Протокол (замороженный, как в brachistochrone.main): один последовательный
референсный ансамбль служит источником контрольной суммы и прогревом;
затем для каждого P один нетаймированный прогревочный проход воркеров
(pool.map по первым двум чанкам) и 3 таймированных прохода ансамбля;
медиана = средний из 3 замеров.  Числа воркеров задаются в командной
строке (любые положительные целые, несколько можно перебрать за один
запуск):

Запуск:  python bench_parallel.py <воркеры> [<воркеры> ...]

Строка каждого числа воркеров в ../results/speedup_21_python.csv
создаётся/обновляется (заголовок пишется при первом создании); столбец
speedup пересчитывается относительно сохранённой медианы workers = 1,
поэтому сначала запустите workers = 1.
"""
import os
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import brachistochrone as B     # main защищён проверкой __name__ == "__main__"; импорт безопасен

CSV_NAME = "speedup_21_python_h2.csv"   # host-2 copy (Core Ultra 9 275HX, 24 logical cores; grid 1..24)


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

    # последовательный референсный ансамбль: источник контрольной суммы и прогрев
    ref = B.ensemble_checksum([B.solve_member(i) for i in range(1, B.ENSEMBLE_M + 1)])
    print("референсная контрольная сумма S=%.11e" % ref)

    chunks = B.make_chunks(B.ENSEMBLE_M, chunk_size=16)   # 16 задач-чанков, замороженная идиома
    for w in ps:
        times = []
        with Pool(processes=w) as pool:
            pool.map(B.ensemble_chunk, chunks[:2])        # прогрев воркеров (без таймирования)
            for _ in range(3):
                t0 = time.perf_counter()
                members = B.run_ensemble(pool, chunks)
                times.append(time.perf_counter() - t0)
        cks = B.ensemble_checksum(members)
        if cks != ref:
            raise SystemExit("контрольная сумма разошлась по reps/числам воркеров: %r vs %r" % (cks, ref))
        print("workers=%d контрольная сумма=%.11e секунды=%s"
              % (w, cks, " ".join("%.6f" % t for t in sorted(times))))
        times.sort()
        write_speedup_row(os.path.join(outdir, CSV_NAME),
                          w, times[1], times[0], times[1], times[2])
    print("записан %s" % CSV_NAME)


if __name__ == "__main__":
    main()
