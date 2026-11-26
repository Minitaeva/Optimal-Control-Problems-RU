"""Параллельный бенчмарк ускорения (параллельный артефакт, _work/ch05/SPEC.md 0/2).

Параллельная единица — ансамбль из 32 возмущенных НЛП Годдара: q_max масштабируется
как 1 + 0.02*(Halton(i,2) - 0.5), i = 1..32, каждое решается scipy SLSQP
(трапецеидальная коллокация, свободное tf). Работники 1/2/4/8, медиана 3;
контрольная сумма = сумма h(tf) по 32 задачам, проверяется на идентичность
между количествами работников.
Копия для host-2 (Intel Core Ultra 9 275HX, 8 P-ядер + 16 E-ядер = 24 логических ядра;
сетка воркеров 1..24). Протокол в остальном идентичен бенчмарку host-1.

Честные замечания:
  - ансамбль решается на УМЕНЬШЕННОМ размере N = 40 (производство N = 400;
    у SLSQP плотная подзадача O(n^3)), чтобы полный бенчмарк из 12 прогонов
    уместился на 2-ядерной машине;
  - потоки, а не процессы: пул процессов не работает на этой Windows-машине
    (прецедент гл. 3, WinError 5), и sec5_1 последовала прецеденту гл. 4 —
    ThreadPoolExecutor с честным (ограниченным GIL) результатом. Ядро SLSQP на
    Фортране может отпускать GIL; измеренные ускорения приводятся как измерены.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

# host-2: закрепляем пулы потоков BLAS за одним потоком ДО загрузки numpy --
# подзадачи SLSQP крошечные, и BLAS на 24 потока тратит время на спин-барьеры
# вместо вычислений (замерено замедление в 3 раза).
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import goddard_cstr as G

N_BENCH = 120


def halton(i, b):
    f, r = 1.0, 0.0
    while i > 0:
        f /= b
        r += f * (i % b)
        i //= b
    return r


def solve_goddard_h(N, qmax, z0):
    P = G.build_goddard(N, qmax=qmax)
    cons = [{"type": "eq", "fun": P["gE"], "jac": P["gE_jac"]},
            {"type": "ineq", "fun": P["gI"], "jac": P["gI_jac"]}]
    r = minimize(P["f_val"], z0, jac=P["f_grad"], constraints=cons,
                 bounds=P.get("bounds"), method="SLSQP",
                 options={"maxiter": 1000, "ftol": 1e-10})
    # Примечания протокола host-2: (1) SLSQP с host-1 ftol=1e-12 на этом CPU
    # исчерпывает maxiter (ulp-дрейф траектории, задокументированная
    # чувствительность Годдарда) до срабатывания критерия сходимости;
    # ftol=1e-10 сходится (nit ~ 156, J в пределах ~1.5e-6 от точного
    # значения). (2) BLAS закреплён за одним потоком на этапе импорта ниже:
    # подзадачи SLSQP крошечные, и BLAS на 24 потока тратит больше времени на
    # спин-барьеры, чем на вычисления (замерено замедление в 3 раза) -- ловушка
    # многоядерных систем, о которую книга предупреждает.
    if not r.success:
        eqviol = float(np.abs(P["gE"](r.x)).max()) if r.x is not None else float("inf")
        iqviol = float(max(0.0, -np.min(P["gI"](r.x)))) if r.x is not None else float("inf")
        if max(eqviol, iqviol) > 1e-9:
            raise RuntimeError(f"goddard bench solve failed: {r.message}")
    return -P["f_val"](r.x)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=os.path.join(here, "..", "results"))
    ap.add_argument("--N", type=int, default=N_BENCH)
    args = ap.parse_args()
    os.makedirs(args.output, exist_ok=True)

    N = args.N
    qmaxs = [G.Q_MAX * (1.0 + 0.02 * (halton(i, 2) - 0.5)) for i in range(1, 33)]
    z0s = [G.build_goddard(N, qmax=q)["z0"]() for q in qmaxs]
    hs0 = [solve_goddard_h(N, qmaxs[i], z0s[i]) for i in range(32)]
    checksum0 = float(sum(hs0))
    print(f"reference checksum sum_h={checksum0:.12f}")

    def run_ensemble(w):
        with ThreadPoolExecutor(max_workers=w) as pool:
            hs = list(pool.map(solve_goddard_h,
                               [N] * 32, qmaxs, z0s))
        return float(sum(hs))

    rows = []
    for w in (1, 2, 4, 8, 12, 16, 20, 24):
        times = []
        chk = None
        for _ in range(3):
            t0 = time.perf_counter()
            c = run_ensemble(w)
            times.append(time.perf_counter() - t0)
            chk = c
            assert abs(c - checksum0) < 1e-9 * (1.0 + abs(checksum0)), \
                "checksum drift across worker counts"
        times.sort()
        rows.append((w, times[1], times))
        print(f"workers={w} median_seconds={times[1]:.6f} checksum={chk:.12f}")
    with open(os.path.join(args.output, "speedup_52_python_h2.csv"), "w") as f:
        f.write("workers,median_seconds,speedup,sample1,sample2,sample3\n")
        for w, med, t in rows:
            f.write(f"{w},{med:.6f},{rows[0][1] / med:.6f},"
                    f"{t[0]:.6f},{t[1]:.6f},{t[2]:.6f}\n")
    print(f"wrote speedup_52_python_h2.csv (N={N})")


if __name__ == "__main__":
    main()
