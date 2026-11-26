"""GPU-вариант ансамбля стрельбы sec2_1: все 256 членов в такт.

Ансамбль host-1 параллелен на уровне ЧЛЕНОВ (256 независимых защищённых
ньютоновских решений стрельбы + оптимизации alpha* золотым сечением,
пулы процессов/потоков). GPU-вариант выполняет весь ансамбль как ОДНО
пакетное вычисление: итерации Ньютона продвигают все 256 параметров
циклоиды с бисекционными откатами и обновлениями скобок на каждого члена,
выраженными как where-маски тензоров, а минимизации золотым сечением
шагают всеми 256 скобками в такт; лишь общие симпсоновские сетки из 401
узла для функционала времени пробного семейства пересчитываются на каждой итерации как тензоры (M, 401).

Скалярные формулы CPU воспроизводятся точно (константы скобок, допуски,
веса панелей Симпсона); трансцендентные ulp на GPU сдвигают результаты
членов на уровне последней цифры, поэтому чексумма ансамбля
S = sum_i (T*_i + 0.01 alpha*_i) записывается против замороженного значения,
а не утверждается. Максимумы |dtau| и |dalpha| по каждому члену от
эталонного CPU-ансамбля печатаются как проверка переноса.

Протокол: один прогрев + три замера всего пакетного ансамбля, медиана,
обрамление torch.cuda.synchronize(); последовательный CPU-эталон
таймируется тем же способом на CPU хоста для строки сравнения.

Запуск:  python gpu_shooting.py
Пишет results/gpu_21_python.csv (dtype,seconds_gpu_median,seconds_gpu_s1,
seconds_gpu_s2,seconds_gpu_s3,seconds_cpu_serial,checksum,max_dtau,
max_dalpha).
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
import brachistochrone as B   # замороженные константы + эталонная CPU-реализация

DEV = "cuda"
M = B.ENSEMBLE_M
GR = (math.sqrt(5.0) - 1.0) / 2.0


def halton_vec(idx, base):
    """Радикал-инверсия для вектора 1-индексов (цикл по цифрам)."""
    k = torch.tensor(idx, dtype=torch.int64)
    r = torch.zeros(len(idx), dtype=torch.float64)
    f = 1.0
    while int(k.max().item()) > 0:
        f /= base
        r = r + f * (k % base).to(torch.float64)
        k = torch.div(k, base, rounding_mode="floor")
    return r


def members_cpu():
    """Эталонный CPU-ансамбль (замороженные формулы)."""
    return [B.solve_member(i) for i in range(1, M + 1)]


def members_cpu_count(n):
    return [B.solve_member(i) for i in range(1, n + 1)]


def solve_tau_batched(r):
    """Пакетный защищённый Ньютон: возвращает tau (M,)."""
    lo = torch.full_like(r, B.BRACKET_LO)
    hi = torch.full_like(r, B.BRACKET_HI)
    tau = torch.full_like(r, B.TAU0)

    def F(t):
        return (t - torch.sin(t)) - r * (1.0 - torch.cos(t))

    def dF(t):
        return (1.0 - torch.cos(t)) - r * torch.sin(t)

    done = torch.zeros_like(r, dtype=torch.bool)
    for _ in range(B.NEWTON_MAXITER):
        tau_new = tau - F(tau) / dF(tau)
        outside = ~((tau_new > lo) & (tau_new < hi))
        tau_new = torch.where(outside, 0.5 * (lo + hi), tau_new)
        f_new = F(tau_new)
        lo = torch.where(f_new < 0.0, tau_new, lo)
        hi = torch.where(f_new >= 0.0, tau_new, hi)
        conv = (f_new.abs() < B.NEWTON_FTOL) | ((tau_new - tau).abs() < B.NEWTON_DTOL)
        tau = torch.where(done, tau, tau_new)      # только что сошедшийся член берёт tau_new
        done = done | conv
        if bool(done.all()):
            break
    return tau


def trial_time_batched(alpha, x1, y1):
    """Время спуска пробного семейства для пакета alpha (M,); Симпсон на
    замороженной сетке из 401 узла с вычитанием особого члена в замкнутой
    форме. Повторяет пакетную numpy-ссылку (trial_family_time_vec): предел
    остатка при phi = 0 берётся равным 0 (случай alpha == 1.0 — точка меры
    нуль, которую ни один замороженный член не задевает)."""
    phi = torch.tensor(B.PHI, dtype=torch.float64, device=DEV)
    sin_phi = torch.sin(phi)[None, :]              # (1, 401)
    cos_phi = torch.cos(phi)[None, :]
    h = float(B.H_PHI)
    a = alpha[:, None]                             # (M, 1)
    c = a * y1[:, None] / x1[:, None]
    kk = 2.0 * x1[:, None] / torch.sqrt(2.0 * B.G * y1[:, None])
    q = torch.pow(sin_phi, 2.0 * (a - 1.0))        # (M, 401) broadcast
    sq = torch.sqrt(q)
    f = kk * cos_phi * torch.sqrt(1.0 / q + c * c * q)
    p_small = kk * c * sq * cos_phi
    p_int_small = kk * c / a
    p_large = kk * cos_phi / sq
    p_int_large = kk / (2.0 - a)
    small = a < 1.0
    p = torch.where(small, p_small, p_large)
    p_int = torch.where(small[:, 0], p_int_small[:, 0], p_int_large[:, 0])
    g = f - p
    g[:, 0] = 0.0
    g[:, -1] = 0.0
    simpson = (h / 3.0) * (g[:, 0] + g[:, -1] + 4.0 * g[:, 1:-1:2].sum(dim=1)
                           + 2.0 * g[:, 2:-1:2].sum(dim=1))
    return torch.where(alpha >= 2.0,
                       torch.full_like(alpha, float("inf")), p_int + simpson)


def golden_batched(fun, x1, y1, m):
    """Пакетная минимизация золотым сечением на [ALPHA_LO, ALPHA_HI] (m членов),
    в точности повторяющая поэтапные переходы состояний скалярного цикла."""
    lo = torch.full((m,), B.ALPHA_LO, dtype=torch.float64, device=DEV)
    hi = torch.full((m,), B.ALPHA_HI, dtype=torch.float64, device=DEV)
    c = hi - GR * (hi - lo)
    d = lo + GR * (hi - lo)
    fc = fun(c, x1, y1)
    fd = fun(d, x1, y1)
    done = torch.zeros(m, dtype=torch.bool, device=DEV)
    for _ in range(B.GOLDEN_MAXITER):
        if bool(done.all()):
            break
        take = (fc < fd) & ~done                   # левая ветвь на каждого члена (done заморожен)
        # переходы состояний: лево {hi=d, d=c, c=hi-gr(hi-lo)}; право {lo=c, c=d, d=lo+gr(hi-lo)}
        lo2 = torch.where(take, lo, c)
        hi2 = torch.where(take, d, hi)
        c2 = torch.where(take, d - GR * (d - lo), d)
        d2 = torch.where(take, c, c + GR * (hi - c))
        f_c2 = fun(c2, x1, y1)
        f_d2 = fun(d2, x1, y1)
        fc_old, fd_old = fc, fd
        fc = torch.where(done, fc, torch.where(take, f_c2, fd_old))
        fd = torch.where(done, fd, torch.where(take, fc_old, f_d2))
        lo = torch.where(done, lo, lo2)
        hi = torch.where(done, hi, hi2)
        c = torch.where(done, c, c2)
        d = torch.where(done, d, d2)
        done = done | ((hi - lo).abs() < B.GOLDEN_TOL)
    a_mid = 0.5 * (lo + hi)
    return a_mid, fun(a_mid, x1, y1)


def ensemble_batched(m=M):
    idx = list(range(1, m + 1))
    u = halton_vec(idx, 2)
    v = halton_vec(idx, 3)
    x1 = (B.X1 * (1.0 + 0.1 * (u - 0.2))).to(DEV)
    y1 = (B.Y1 * (1.0 + 0.1 * (v - 0.2))).to(DEV)
    r = (x1 / y1).to(DEV)
    tau = solve_tau_batched(r)
    a_cyc = y1 / (1.0 - torch.cos(tau))
    t_star = tau * torch.sqrt(a_cyc / B.G)
    alpha, t_alpha = golden_batched(trial_time_batched, x1, y1, m)
    return tau, alpha, t_star


def main():
    assert torch.cuda.is_available()
    dest = Path(__file__).resolve().parents[1] / "results"
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for m_ens in (M, 16384):
        ref = members_cpu_count(m_ens) if m_ens <= M else None
        t_star_ref = np.array([t for t, _ in ref]) if ref is not None else None
        alpha_ref = np.array([al for _, al in ref]) if ref is not None else None

        tau, alpha, t_star = ensemble_batched(m_ens)   # прогрев + корректность
        if ref is not None:
            d_tstar = float(np.abs(t_star.cpu().numpy() - t_star_ref).max())
            d_alpha = float(np.abs(alpha.cpu().numpy() - alpha_ref).max())
            print(f"port verification (M={m_ens}): max|dT*|={d_tstar:.3e}, "
                  f"max|dalpha|={d_alpha:.3e}")
        else:
            d_tstar = d_alpha = float("nan")

        times = []
        for rep in range(4):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            tau, alpha, t_star = ensemble_batched(m_ens)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            if rep == 0:
                continue  # прогрев
            times.append(dt)
        gpu_med = statistics.median(times)

        t_cpu = []
        for rep in range(4):
            t0 = time.perf_counter()
            members_cpu_count(m_ens)
            t_cpu.append(time.perf_counter() - t0)
        cpu_med = statistics.median(t_cpu[1:])

        chk = float((t_star + 0.01 * alpha).sum().item())
        rows.append((m_ens, "fp64", f"{gpu_med:.6f}", *(f"{t:.6f}" for t in times),
                     f"{cpu_med:.6f}", f"{chk:.11e}", f"{d_tstar:.3e}",
                     f"{d_alpha:.3e}"))
        print(f"GPU batched ensemble (M={m_ens}): median {gpu_med:.4f} s vs CPU serial "
              f"{cpu_med:.4f} s; checksum S = {chk:.11e}")
    with (dest / "gpu_21_python.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(("members", "dtype", "seconds_gpu_median", "seconds_gpu_s1",
                    "seconds_gpu_s2", "seconds_gpu_s3", "seconds_cpu_serial",
                    "checksum", "max_dT_star", "max_dalpha"))
        w.writerows(rows)
    print("wrote", dest / "gpu_21_python.csv")


if __name__ == "__main__":
    main()
