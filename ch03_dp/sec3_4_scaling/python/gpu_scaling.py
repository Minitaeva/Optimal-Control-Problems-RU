"""GPU-вариант двухбуферного стенсила беллмановских проходов sec3_4.

То же синтетическое ядро, что и scaling.py — 20 синхронных проходов на
периодической декартовой сетке, циклическая активная координата, стенсил
ближайших соседей с ценой 0.01 — вычисляется тензорными операциями над
целыми массивами на GPU (CUDA) без разбиения: SIMT параллелит проход
напрямую. Результат float64 содержит только точные сложения одного
порядка, поэтому fp64-массив GPU проверяется assert'ом на ПОБИТОВОЕ
совпадение с numpy-эталоном (сильнейшее утверждение детерминированности);
fp32 записывается как измеренный дрейф. Столбец bit_identical_to_cpu —
флаг точного равенства (fp64) и флаг согласия allclose (rtol 1e-6) для fp32.

Протокол на (dim, grid, dtype): один прогрев + три замера, медиана,
обрамление torch.cuda.synchronize(). Сетка 24^d воспроизводит таблицу host-1;
сетка запаса 48^4 показывает, как GPU сдвигает стену проклятия размерности.

Запуск:  python gpu_scaling.py
Пишет results/gpu_34_python.csv (dimension,grid,dtype,seconds_median,
seconds_s1,seconds_s2,seconds_s3,checksum,bit_identical_to_cpu).
"""
import csv
import statistics
import time
from pathlib import Path

import numpy as np
import torch

DEV = "cuda"
ITERATIONS = 20


def gpu_sweep(old, new, grid, stride):
    n = old.numel()
    ids = torch.arange(n, device=DEV, dtype=torch.int64)
    coord = (ids // stride) % grid
    best = old + 0.01
    for delta in (-1, 1):
        wrap = ((coord + delta) < 0) | ((coord + delta) >= grid)
        shift = torch.where(wrap,
                            torch.tensor(delta * (1 - grid), device=DEV),
                            torch.tensor(delta, device=DEV)) * stride
        best = torch.minimum(best, old[ids + shift] + 0.01)
    new.copy_(best)


def gpu_benchmark(dim, grid, dtype, iterations=ITERATIONS):
    n = grid ** dim
    # начальное значение i/n берётся из numpy дословно: CUDA arange/n в torch
    # округляет иначе (умножение на обратную) на 1 ulp на некоторых узлах
    base64 = np.arange(n, dtype=np.float64) / n
    old = torch.from_numpy(base64).to(DEV).to(dtype)
    new = torch.empty_like(old)
    for k in range(iterations):
        stride = grid ** (k % dim)
        gpu_sweep(old, new, grid, stride)
        old, new = new, old
    return old


def numpy_baseline(dim, grid, iterations=ITERATIONS):
    """Последовательный numpy-эталон (проход scaling.py без разбиения)."""
    n = grid ** dim
    old = np.arange(n, dtype=np.float64) / n
    new = np.empty_like(old)
    ids = np.arange(n, dtype=np.int64)
    for k in range(iterations):
        stride = grid ** (k % dim)
        coord = (ids // stride) % grid
        best = old + 0.01
        for delta in (-1, 1):
            shifted = ids + (np.where((coord + delta < 0) | (coord + delta >= grid),
                                      delta * (1 - grid), delta) * stride)
            best = np.minimum(best, old[shifted] + 0.01)
        new[:] = best
        old, new = new, old
    return old


def main():
    assert torch.cuda.is_available()
    cases = [(2, 24), (3, 24), (4, 24), (4, 48)]
    rows = []
    for dim, grid in cases:
        base = numpy_baseline(dim, grid)
        for label, dtype in (("fp64", torch.float64), ("fp32", torch.float32)):
            times = []
            result = None
            for rep in range(4):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                result = gpu_benchmark(dim, grid, dtype)
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                if rep == 0:
                    continue  # прогрев
                times.append(dt)
            med = statistics.median(times)
            if label == "fp64":
                identical = bool(torch.equal(result.cpu(), torch.from_numpy(base)))
                assert identical, f"fp64 GPU array differs from CPU baseline (d={dim}, grid={grid})"
            else:
                identical = bool(np.allclose(result.cpu().numpy(), base, rtol=1e-6, atol=1e-7))
            chk = float(result.to(torch.float64).sum().item())
            rows.append((dim, grid, label, f"{med:.6f}", *(f"{t:.6f}" for t in times),
                         f"{chk:.10f}", identical))
            print(f"  d={dim} grid={grid} {label}: median {med:.3f} s, checksum {chk:.10f}, "
                  f"bit_identical={identical}")
    dest = Path(__file__).resolve().parents[1] / "results"
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "gpu_34_python.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(("dimension", "grid", "dtype", "seconds_median", "seconds_s1",
                    "seconds_s2", "seconds_s3", "checksum", "bit_identical_to_cpu"))
        w.writerows(rows)
    print("wrote", dest / "gpu_34_python.csv")


if __name__ == "__main__":
    main()
