"""GPU-вариант флотового MPC сек. 6.2: 32 конденсированных box-QP решаются
одним батчевым циклом метода внутренней точки.

Бенчмарк host-1 решает каждый возмущённый замкнутый контур последовательно (или
на воркерах); контроллер внутри каждого шага — собственный двойственный
активный QP Голдфарба-Иднани, ветвистый, хост-последовательный, принципиально
плохо батчится. GPU-вариант хранит те же 32 экземпляра конденсированного QP
(по одному на возмущённое начальное состояние бенч-ансамбля, N = 20,
терминальное P = DARE, бокс |u| <= USAT) и решает ВЕСЬ ФЛОТ одним батчевым
циклом прямого барьерного метода внутренней точки: системы Ньютона делят общий
конденсированный гессиан H и различаются лишь диагональным барьерным членом,
поэтому каждая итерация — один torch.linalg.solve по батчу (32, N, N). Решения
сверяются по экземплярам с CPU-решателем активного набора (записан max |du|); чексумма — сумма 32 первых управлений флота.

Протокол: последовательный CPU-эталон хронометрируется один раз (прогрев + 3
повтора, медиана); батчевый GPU-цикл: прогрев + 3 повтора, медиана, скобки torch.cuda.synchronize().

Запуск:  python gpu_62.py
Пишет results/gpu_62_python.csv (n_fleet,seconds_cpu_serial,seconds_gpu,
seconds_gpu_s1,seconds_gpu_s2,seconds_gpu_s3,checksum_first_controls,
max_du_vs_gi,ipm_iters).
"""
import csv
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cartpole_mpc as ref   # построение конденсированного QP + решатель Голдфарба-Иднани

DEV = "cuda"
N = 20
USAT = ref.USAT
NFLEET = 32


def halton(i, b):
    f, r = 1.0, 0.0
    while i > 0:
        f /= b
        r += f * (i % b)
        i //= b
    return r


def ipm_fleet(H, G, mu0=1e-2, mu_factor=0.3, mu_targets=16, inner=5):
    """Батчевый прямой барьерный IPM для min 0.5 u'Hu + g'u при |u| <= USAT.
    G: (F, N) линейные члены флота; H: (N, N) общий. Для каждого барьерного
    параметра mu цикл делает до `inner` шагов Ньютона с глобальным
    поэкземплярным шагом fraction-to-boundary. mu не ниже 1e-9: оптимум барьера
    тогда отстоит от активной границы на ~mu/множитель — глубоко внутри печатной
    точности. Возвращает (U, total_newton_steps)."""
    F = G.shape[0]
    lo = G.new_full((F, N), -USAT)
    hi = G.new_full((F, N), USAT)
    U = torch.zeros(F, N, dtype=torch.float64, device=DEV)
    Hb = H[None]
    used = 0
    mu = mu0
    for _mu_it in range(mu_targets):
        for _inner in range(inner):
            used += 1
            s_lo = (U - lo).clamp(min=1e-280)
            s_hi = (hi - U).clamp(min=1e-280)
            grad = U @ H.t() + G - mu / s_lo + mu / s_hi
            D = mu / s_lo ** 2 + mu / s_hi ** 2        # (F, N)
            K = Hb + torch.diag_embed(D)
            du = -torch.linalg.solve(K, grad)
            with torch.no_grad():
                ratio_lo = torch.where(du < 0, 0.99 * (lo - U) / du.clamp(max=-1e-300),
                                       torch.ones_like(du))
                ratio_hi = torch.where(du > 0, 0.99 * (hi - U) / du.clamp(min=1e-300),
                                       torch.ones_like(du))
            a = torch.minimum(ratio_lo, ratio_hi).reshape(F, -1).min(dim=1).values \
                .clamp(max=1.0)                        # одна длина шага на экземпляр
            U = U + a[:, None] * du
            if float(torch.abs(du).max()) < 1e-13:
                return U, used
        mu = max(mu * mu_factor, 1e-9)
    return U, used


def main():
    assert torch.cuda.is_available()
    A, B = ref.linear_ab()
    # настройка бенч-ансамбля: N = 20, ts = 0.01, терминальное P = DARE
    ts = 0.01
    Ad, Bd, Qd, Rd = ref.discretize(A, B, ts)
    P, Klqr = ref.dare(Ad, Bd, Qd, Rd)
    H, T, Sfree, Qbar, Rbar = ref.build_condensed(Ad, Bd, Qd, Rd, P, N)
    T_t = torch.tensor(T, dtype=torch.float64, device=DEV)
    Qb_t = torch.tensor(Qbar, dtype=torch.float64, device=DEV)
    Sf_t = torch.tensor(Sfree, dtype=torch.float64, device=DEV)
    H_t = torch.tensor(H, dtype=torch.float64, device=DEV)
    Cbox = np.vstack([np.eye(N), -np.eye(N)])
    dbox = np.full(2 * N, USAT)

    # флот из 32 возмущённых начальных состояний (возмущение бенчмарка)
    x0s = np.array([[0.0, 0.0, 0.5 + 5e-3 * (halton(i, 2) - 0.5), 0.0]
                    for i in range(1, NFLEET + 1)])
    Gs = np.stack([T.T @ Qbar @ (Sfree @ x0) for x0 in x0s])

    # последовательный CPU-эталон: 32 решения Голдфарба-Иднани
    u_cpu = []
    t_cpu = []
    for rep in range(4):
        t0 = time.perf_counter()
        us = []
        for g_vec in Gs:
            u, _nact, ok = ref.gi_qp(H, g_vec, Cbox, dbox)
            assert ok
            us.append(u)
        t_cpu.append(time.perf_counter() - t0)
        if rep == 0:
            u_cpu = us  # первый проход — заодно эталонные решения
    cpu_med = statistics.median(t_cpu[1:])

    G_t = torch.tensor(Gs, dtype=torch.float64, device=DEV)
    U, iters = ipm_fleet(H_t, G_t)  # прогрев
    times = []
    for rep in range(3):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        U, iters = ipm_fleet(H_t, G_t)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    gpu_med = statistics.median(times)
    u_gpu = U.cpu().numpy()
    max_du = float(np.max(np.abs(u_gpu - np.stack(u_cpu))))
    chk = float(u_gpu[:, 0].sum())

    dest = Path(__file__).resolve().parents[1] / "results"
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "gpu_62_python.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(("n_fleet", "seconds_cpu_serial", "seconds_gpu", "seconds_gpu_s1",
                    "seconds_gpu_s2", "seconds_gpu_s3", "checksum_first_controls",
                    "max_du_vs_gi", "ipm_iters"))
        w.writerow((NFLEET, f"{cpu_med:.6f}", f"{gpu_med:.6f}",
                    *(f"{t:.6f}" for t in times), f"{chk:.12f}",
                    f"{max_du:.3e}", iters))
    print(f"fleet QP: CPU serial (32 x GI) median {cpu_med * 1000:.2f} ms; "
          f"GPU batched IPM median {gpu_med * 1000:.2f} ms ({iters} iters); "
          f"max|du| vs GI = {max_du:.3e}; checksum(first controls) = {chk:.12f}")
    print("wrote", dest / "gpu_62_python.csv")


if __name__ == "__main__":
    main()
