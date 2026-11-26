# -*- coding: utf-8 -*-
"""Параллельный бенчмарк эксперимента sec2_4 (книга, раздел 2.4.3, "Parallel
Shooting and Reproducibility").  Параллельная единица — замороженный
эксперимент раздела: 64 независимые цели стрельбы
    q_i = 0.3 + 0.005 i,  i = 0, ..., 63,
каждая решается бракетированным защищённым Ньютоном по невязке осциллятора,
интегрируемой RK4 (замороженная реализация принадлежит numerics.py и
импортируется отсюда).  Результаты собираются в порядке индексов и
суммируются; контрольная сумма
    S = sum_i root_i
должна воспроизводиться КАЖДЫМ таймированным повторением ТОЧНО
(равенство кортежей с последовательной базой, а не допуск); значение
книги примерно -6.29771872826.

Протокол (замороженный, как в numerics.main): последовательная база
ансамбля служит источником контрольной суммы и прогревом; затем для
каждого P три таймированных повторения со стартом пула, ВКЛЮЧЁННЫМ в
измеряемое время (без разогрева по P — старт процессов является частью
сообщаемой стоимости); медиана = средний из 3 замеров.  Числа воркеров
задаются в командной строке (любые положительные целые, несколько можно
перебрать за один запуск):

Запуск:  python bench_parallel.py <воркеры> [<воркеры> ...]

Строка каждого числа воркеров в ../results/speedup_24_python.csv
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
import numerics as N            # main защищён проверкой __name__ == "__main__"; импорт безопасен

CSV_NAME = "speedup_24_python_h2.csv"   # host-2 copy (Core Ultra 9 275HX, 24 logical cores; grid 1..24)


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

    # последовательная база ансамбля: источник контрольной суммы и прогрев
    indices = list(range(64))
    baseline = [N.ensemble_item(i) for i in indices]
    ref = sum(x[0] for x in baseline)
    print("референсная контрольная сумма sum_roots=%.12g" % ref)

    for w in ps:
        durations = []
        for _ in range(3):
            start = time.perf_counter()
            if w == 1:
                result = [N.ensemble_item(i) for i in indices]
            else:
                with Pool(w) as pool:            # старт пула внутри замера
                    result = pool.map(N.ensemble_item, indices)
            durations.append(time.perf_counter() - start)
            if result != baseline:
                raise SystemExit("контрольная сумма разошлась по reps/числам воркеров")
        print("workers=%d контрольная сумма=%.12g секунды=%s"
              % (w, ref, " ".join("%.6f" % t for t in sorted(durations))))
        durations.sort()
        write_speedup_row(os.path.join(outdir, CSV_NAME),
                          w, durations[1], durations[0], durations[1], durations[2])
    print("записан %s" % CSV_NAME)


if __name__ == "__main__":
    main()
