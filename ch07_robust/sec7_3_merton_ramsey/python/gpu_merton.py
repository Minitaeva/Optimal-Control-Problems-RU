"""GPU-вариант Монте-Карло Мертона сек. 7.3 (политика с оптимизированными параметрами).

Тот же детерминированный кернел, что в merton.py — траектории богатства/
волатильности Эйлера-Маруямы под замороженной чебышёвской политикой theta_star,
нормали из попутных потоков SplitMix64 — как батчевые тензорные вычисления на
CUDA GPU. Целочисленные потоки идут в torch int64 с логическими сдвигами
вправо; трансцендентные результаты GPU отличаются от libm на ulps, и траектория
богатства накапливает эти ulps (задокументированный кроссплатформенный прецедент
C#), поэтому чексумма записывается, а не проверяется.

Протокол на ансамбль: один прогрев + три замеренных повтора, медиана,
скобки torch.cuda.synchronize(). Ансамбль — замороженные 32 блока x
NPMT//32 = 128 путей (чексумма сравнима со строкой host-1), затем
масштабированные количества путей — GPU покупает размер выборки, а не скорость пути.

Запуск:  python gpu_merton.py
Пишет results/gpu_73_python.csv (npath_per_block,dtype,seconds_median,
seconds_s1,seconds_s2,seconds_s3,checksum,total_paths).
"""
import csv
import os
import statistics
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RES = HERE / ".." / "results"

R, MU, RHO = 0.02, 0.08, 0.05
SIG0, SBAR, THETA, XI = 0.25, 0.25, 2.0, 0.05
AMAX = 3.0
NMCT, NPMT, DTMC = 20.0, 4096, 0.005
NBLOCKS = 32

DEV = "cuda"
M64 = -1
GOLD = 0x9E3779B97F4A7C15
M1C = 0xBF58476D1CE4E5B9
M2C = 0x94D049BB133111EB

STEPS = int(NMCT / DTMC)
SQ = float(np.sqrt(DTMC))


def _shr(x, k):
    return (x >> k) & ((1 << (64 - k)) - 1)


def two_uniforms(s):
    """Два сцепленных раунда SplitMix64: возвращает продвинутые состояния и обе равномерные величины."""
    s1 = (s + GOLD) & M64
    z1 = s1
    z1 = (z1 ^ _shr(z1, 30)) * M1C & M64
    z1 = (z1 ^ _shr(z1, 27)) * M2C & M64
    z1 = z1 ^ _shr(z1, 31)
    s2 = (s1 + GOLD) & M64
    z2 = s2
    z2 = (z2 ^ _shr(z2, 30)) * M1C & M64
    z2 = (z2 ^ _shr(z2, 27)) * M2C & M64
    z2 = z2 ^ _shr(z2, 31)
    u1 = (torch.bitwise_right_shift(z1, 11) & ((1 << 53) - 1)).to(torch.float64) / 2.0**53
    u2 = (torch.bitwise_right_shift(z2, 11) & ((1 << 53) - 1)).to(torch.float64) / 2.0**53
    return s2, u1.clamp(max=1.0 - 1e-16), u2.clamp(max=1.0 - 1e-16)


class Policy:
    """alpha(sigma) = clip(cheb(theta_a), 0, AMAX); c/w = exp(clip(cheb(theta_c), -7, 1))."""

    def __init__(self, theta, deg):
        self.ta = torch.tensor(theta[:deg + 1], dtype=torch.float64, device=DEV)
        self.tc = torch.tensor(theta[deg + 1:2 * (deg + 1)], dtype=torch.float64, device=DEV)

    def _cheb(self, s):
        z = (2.0 * (s - SIG_LO) / (SIG_HI - SIG_LO) - 1.0)
        terms = self.ta.shape[0]
        acc = torch.zeros_like(z)
        t_prev = torch.ones_like(z)
        t_cur = z
        for i in range(terms):
            if i == 0:
                acc = acc + self.ta[i] * torch.ones_like(z)
                accc = self.tc[i] * torch.ones_like(z)
            elif i == 1:
                acc = acc + self.ta[i] * t_cur
                accc = accc + self.tc[i] * t_cur
            else:
                t_prev, t_cur = t_cur, 2.0 * z * t_cur - t_prev
                acc = acc + self.ta[i] * t_cur
                accc = accc + self.tc[i] * t_cur
        return acc, accc

    def alpha(self, sig):
        return self._cheb(sig)[0].clamp(0.0, AMAX)

    def cw(self, sig):
        return torch.exp(self._cheb(sig)[1].clamp(-7.0, 1.0))


SIG_LO = 0.05     # SGRID[0] из дизайна host-1
SIG_HI = 0.80     # SGRID[-1]


def ensemble_paths(policy, npath, dtype):
    """Эйлер-Маруяма для всех 32 блоков одним батчем в тензоре; возвращает
    чексумму с семантикой редукции host-1: суммы log(W) по блокам, накопленные
    в порядке блоков (сумма 32 поблочных сумм)."""
    odd = torch.arange(1, 2 * npath + 1, 2, dtype=torch.int64, device=DEV)
    seeds = torch.arange(NBLOCKS, dtype=torch.int64, device=DEV) + 9000
    bases = (seeds * (1 << 32)) & M64
    states = (bases[:, None] + odd[None, :]).reshape(-1) & M64
    B = NBLOCKS * npath
    W = torch.ones(B, dtype=dtype, device=DEV)
    S = torch.full((B,), SIG0, dtype=dtype, device=DEV)
    U = torch.zeros(B, dtype=dtype, device=DEV)
    for k in range(STEPS):
        states, u1, u2 = two_uniforms(states)
        u1 = u1.to(dtype)
        u2 = u2.to(dtype)
        r = torch.sqrt(-2.0 * torch.log(u1))
        n1 = r * torch.cos(2.0 * torch.pi * u2)
        n2 = r * torch.sin(2.0 * torch.pi * u2)
        a = policy.alpha(S).to(dtype)
        c = (policy.cw(S) * W).to(dtype)
        disc = float(np.exp(-RHO * k * DTMC))
        U = U + disc * torch.log(c.clamp(min=1e-300)) * DTMC
        W = W + ((R + a * (MU - R)) * W - c) * DTMC + a * S * W * (SQ * n1)
        S = S + THETA * (SBAR - S) * DTMC + XI * (SQ * n2)
        S = S.clamp(0.02, 1.5)
    U = U + float(np.exp(-RHO * NMCT)) * torch.log(W.clamp(min=1e-300))
    lw = torch.log(W.clamp(min=1e-300)).reshape(NBLOCKS, npath).sum(dim=1)
    return lw.sum().item(), float(U.mean().item())


def main():
    assert torch.cuda.is_available()
    theta_file = RES / "theta_star.csv"
    if not theta_file.exists():
        theta_file = RES / "theta_star_julia.csv"
    theta_star = np.loadtxt(theta_file)
    deg = (len(theta_star) // 2) - 1
    policy = Policy(theta_star, deg)
    print(f"policy: theta_star deg={deg}, {NBLOCKS} blocks, {STEPS} Euler steps")

    dest = RES
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for npath in (NPMT // NBLOCKS, 4096, 16384, 65536):
        times = []
        chk = None
        for rep in range(4):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            total, _u = ensemble_paths(policy, npath, torch.float64)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            if rep == 0:
                continue  # прогрев
            times.append(dt)
            chk = total
        med = statistics.median(times)
        rows.append((npath, "fp64", f"{med:.3f}", *(f"{t:.3f}" for t in times),
                     f"{chk:.10f}", npath * NBLOCKS))
        print(f"  npath/block={npath:6d} ({npath * NBLOCKS:>8d} paths): median {med:.2f} s, "
              f"checksum {chk:.10f}")
    with (dest / "gpu_73_python.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(("npath_per_block", "dtype", "seconds_median", "seconds_s1",
                    "seconds_s2", "seconds_s3", "checksum", "total_paths"))
        w.writerows(rows)
    print("wrote", dest / "gpu_73_python.csv")


if __name__ == "__main__":
    main()
