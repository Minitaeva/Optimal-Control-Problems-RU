"""Генерация ОБЩИХ реализаций шума для ансамбля Монте-Карло LQG (СПЕЦ 2.3).

Все три платформенные программы (Python / Julia / C#) ЧИТАЮТ эти CSV-файлы; ни одна
платформа не генерирует случайность во время исполнения, что делает ансамбль
бит-воспроизводимым.

Порядок выборки (ТОЧНАЯ конвенция, не менять):
    rng = numpy.random.default_rng(20260704)
    for run in 1..32:
        dist = rng.normal(0.0, 0.5, 1000)        # возмущение силы d[k], Н, по одному на шаг
        xn   = rng.normal(0.0, 0.01, 1000)       # шум измерения x, м
        phin = rng.normal(0.0, 0.01, 1000)       # шум измерения phi, рад
т.е. для каждого прогона сначала выбирается массив возмущения, затем массив шума x,
затем массив шума phi. Генератор запускается ОДИН РАЗ; повторный запуск с тем же
начальным числом и той же версией numpy воспроизводит файлы побайтно.

Файлы (пишутся в <output>/noise/):
    run{01..32}_dist.csv : заголовок "d", 1000 строк, по одному значению (%.17e)
    run{01..32}_meas.csv : заголовок "x_noise,phi_noise", 1000 строк, по два значения
"""
import argparse
import os

import numpy as np

SEED = 20260704
SIG_D = 0.5      # Н, ско возмущения силы
SIG_X = 0.01     # м, ско шума измерения положения
SIG_PHI = 0.01   # рад, ско шума измерения угла
N_STEPS = 1000   # T = 10 с при dt = 0.01 с
M_RUNS = 32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="../results", help="корень результатов; шум идёт в <output>/noise")
    args = ap.parse_args()
    noise_dir = os.path.join(args.output, "noise")
    os.makedirs(noise_dir, exist_ok=True)
    rng = np.random.default_rng(SEED)
    # Точный порядок выборки на прогон: массив возмущения, затем массив шума x, затем массив шума phi.
    for run in range(1, M_RUNS + 1):
        dist = rng.normal(0.0, SIG_D, N_STEPS)
        xn = rng.normal(0.0, SIG_X, N_STEPS)
        phin = rng.normal(0.0, SIG_PHI, N_STEPS)
        np.savetxt(os.path.join(noise_dir, f"run{run:02d}_dist.csv"), dist,
                   delimiter=",", header="d", comments="", fmt="%.17e")
        meas = np.column_stack([xn, phin])
        np.savetxt(os.path.join(noise_dir, f"run{run:02d}_meas.csv"), meas,
                   delimiter=",", header="x_noise,phi_noise", comments="", fmt="%.17e")
    print(f"generated {M_RUNS} dist + {M_RUNS} meas files in {noise_dir}")


if __name__ == "__main__":
    main()
