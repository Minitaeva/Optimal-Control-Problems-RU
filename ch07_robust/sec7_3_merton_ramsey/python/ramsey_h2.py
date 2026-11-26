# Оптимальный рост Рамсея (гл. 7 сек. 7.3, слой C) — детерминированная задача.
#
#     k' = A k^a - c - delta k,   max int_0^inf e^{-rho t} ln c dt,   k(0) = k0.
#
# Три взаимно проверяющих вычисления:
# 1. Магистраль (аналитически): A a k*^(a-1) = rho + delta, c* = A k*^a - delta k*.
# 2. Седловая траектория СТРЕЛЬБОЙ (пристрелкой) по канонической системе Понтрягина (аппарат гл. 2):
#        c'/c = A a k^(a-1) - rho - delta,
#    найти c(0) так, чтобы (k, c) -> (k*, c*); вилка brentq, rtol 1e-11.
#    (Интегрирование назад от устойчивого собственного вектора загрязняется дальше ~30 лет
#    через неустойчивое направление — используется только внутри горизонта применимости.)
# 3. Сеточные итерации по значению на k (слепая численность в стиле гл. 3, порог бедности ниже KMIN):
#    политика VI должна совпасть с обратной связью пристрелки в пределах шага кандидата
#    потребления, а замкнутый контур под ней должен сойтись к k* в пределах полшага сетки.
#
# Выходы (results/): saddle.csv (обратная связь (k, c) из пристрелки), vi_policy.csv,
# traj_ramsey.csv, summary_ramsey.json, speedup_73b_python.csv (--bench).
# Копия для Host-2 (Intel Core Ultra 9 275HX, 8 P-ядер + 16 E-ядер = 24 логических; сетка воркеров 1..24). Протокол в остальном идентичен бенчмарку host-1.
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

A_, AK, DELTA, RHO = 0.5, 0.3, 0.05, 0.03
K0 = 1.0
TEND = 40.0
NK = 400
DT = 0.01
NC = 60

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")

KSTAR = (A_ * AK / (RHO + DELTA)) ** (1.0 / (1.0 - AK))
CSTAR = A_ * KSTAR ** AK - DELTA * KSTAR


def canon_rhs(t, y):
    k, c = y
    return [A_ * k ** AK - c - DELTA * k,
            c * (A_ * AK * k ** (AK - 1.0) - RHO - DELTA)]


def shooting_feedback(k_eval):
    """Седловая обратная связь c(k) в запрошенных k: одна вилка brentq на точку."""
    out = []
    for k0 in k_eval:
        def miss(c0):
            s = solve_ivp(canon_rhs, [0, 60.0], [k0, c0], rtol=1e-11, atol=1e-13)
            return s.y[0][-1] - KSTAR
        c0 = brentq(miss, 0.05 * CSTAR, 2.0 * CSTAR, xtol=1e-12)
        out.append(c0)
    return np.array(out)


def value_iteration():
    KMIN = 0.02 * KSTAR
    KMAX = 3.0 * KSTAR
    KG = np.linspace(KMIN, KMAX, NK)
    vfloor = np.log(A_ * KMIN ** AK - DELTA * KMIN + 1e-12) / RHO
    disc = np.exp(-RHO * DT)
    CS = np.linspace(0.05 * CSTAR, 2.0 * CSTAR, NC)
    V = np.log(np.maximum(CS.mean() * np.ones_like(KG), 1e-9)) / RHO
    km = KG[:, None]
    KP = km + (A_ * KG[:, None] ** AK - CS[None, :] - DELTA * KG[:, None]) * DT
    below = KP < KG[0]
    KPc = np.clip(KP, KG[0], KG[-1])

    def interp(V, k):
        k = np.clip(k, KG[0], KG[-1])
        idx = np.clip(((k - KG[0]) / (KG[1] - KG[0])).astype(int), 0, NK - 2)
        t = (k - KG[idx]) / (KG[1] - KG[0])
        return V[idx] * (1 - t) + V[idx + 1] * t

    for it in range(60000):
        Vn = (np.log(CS[None, :]) * DT + disc * np.where(below, vfloor, interp(V, KPc))).max(axis=1)
        if np.max(np.abs(Vn - V)) < 1e-10:
            V = Vn
            break
        V = Vn
    Q = np.log(CS[None, :]) * DT + disc * np.where(below, vfloor, interp(V, KPc))
    cpol = CS[np.argmax(Q, axis=1)]
    return KG, cpol, it


def closed_loop(c_of_k):
    h = 0.01
    n = int(TEND / h)
    ks = np.empty(n + 1)
    cs = np.empty(n + 1)
    k = K0
    ks[0] = k
    cs[0] = c_of_k(k)
    for i in range(n):
        k = k + (A_ * k ** AK - cs[i] - DELTA * k) * h
        ks[i + 1] = k
        cs[i + 1] = c_of_k(k)
    return ks, cs


def one_traj(_):
    """Параллельная единица: прямая траектория канонической системы из K0 при начальном
    потреблении, найденном пристрелкой (детерминированная единица работы для бенчмарка ускорения)."""
    def miss(c0):
        s = solve_ivp(canon_rhs, [0, 60.0], [K0, c0], rtol=1e-11, atol=1e-13)
        return s.y[0][-1] - KSTAR
    c0 = brentq(miss, 0.05 * CSTAR, 2.0 * CSTAR, xtol=1e-12)
    s = solve_ivp(canon_rhs, [0, TEND], [K0, c0], rtol=1e-11, atol=1e-13,
                  dense_output=True)
    tt = np.linspace(0, TEND, 401)
    kk, cc = s.sol(tt)
    return float(np.sum(kk + cc))


def bench():
    rows = ["workers,median_s,checksum"]
    tasks = [i * 0 for i in range(32)]
    ref = None
    for workers in (1, 2, 4, 8, 12, 16, 20, 24):
        times = []
        chk = None
        for _ in range(3):
            t0 = time.perf_counter()
            if workers == 1:
                res = [one_traj(t) for t in tasks]
            else:
                with Pool(workers) as p:
                    res = p.map(one_traj, tasks)
            times.append(time.perf_counter() - t0)
            chk = "%.10f" % sum(res)
        if ref is None:
            ref = chk
        assert chk == ref, "checksum changed with worker count"
        med = sorted(times)[1]
        rows.append(f"{workers},{med:.3f},{chk}")
        print(f"  workers={workers}: median {med:.2f} s checksum {chk}")
    return rows


def main():
    os.makedirs(RES, exist_ok=True)
    if "--bench" in sys.argv:
        rows = bench()
        with open(os.path.join(RES, "speedup_73b_python_h2.csv"), "w") as f:
            f.write("\n".join(rows) + "\n")
        return
    t0 = time.perf_counter()
    summary = {"section": "sec7_3_merton_ramsey (Рамсей)", "platform": "python",
               "params": dict(A=A_, a=AK, delta=DELTA, rho=RHO, k0=K0)}
    summary["turnpike"] = dict(k_star=KSTAR, c_star=CSTAR)
    print(f"магистраль: k* = {KSTAR:.6f}  c* = {CSTAR:.6f}")

    # седловая обратная связь пристрелкой в точках сравнения + по полной сетке
    KG = np.linspace(0.02 * KSTAR, 3.0 * KSTAR, NK)
    saddle = shooting_feedback([0.5 * KSTAR, KSTAR, 2.0 * KSTAR])
    print("обратная связь пристрелкой: c(0.5k*)=%.6f c(k*)=%.6f c(2k*)=%.6f" % tuple(saddle))
    KG_s, c_saddle_grid = shooting_feedback(KG[KG > 0.15 * KSTAR][::10]), None
    full_ks = KG[KG > 0.15 * KSTAR][::10]
    np.savetxt(os.path.join(RES, "saddle_h2.csv"),
               np.column_stack([full_ks, shooting_feedback(full_ks)]),
               delimiter=",", header="k,c_saddle", comments="", fmt="%.12e")

    # сеточная политика VI + сравнение
    kg, cpol, iters = value_iteration()
    np.savetxt(os.path.join(RES, "vi_policy_h2.csv"),
               np.column_stack([kg, cpol]), delimiter=",", header="k,c_vi",
               comments="", fmt="%.12e")
    diffs = []
    for kf, cs_ref in zip((0.5 * KSTAR, KSTAR, 2.0 * KSTAR), saddle):
        iv = int(np.searchsorted(kg, kf))
        diffs.append(float(cpol[iv] - cs_ref))
    summary["shooting_feedback"] = [float(v) for v in saddle]
    summary["vi_vs_shooting"] = diffs
    summary["vi_iters"] = int(iters)
    summary["vi_candidate_step"] = float(CSTAR * 2.0 * 0.95 / NC)
    print("VI — пристрелка, разности:", ["%+.4f" % d for d in diffs],
          "(шаг кандидата %.4f)" % summary["vi_candidate_step"])

    # замкнутые контуры под обеими обратными связями из K0
    c_of_k_s = lambda k: float(np.interp(k, np.loadtxt(os.path.join(RES, "saddle.csv"),
                                                       delimiter=",", skiprows=1)[:, 0],
                                          np.loadtxt(os.path.join(RES, "saddle.csv"),
                                                     delimiter=",", skiprows=1)[:, 1]))
    ks_s, cs_s = closed_loop(c_of_k_s)
    c_of_k_v = lambda k: float(np.interp(k, kg, cpol))
    ks_v, cs_v = closed_loop(c_of_k_v)
    with open(os.path.join(RES, "traj_ramsey_h2.csv"), "w") as f:
        f.write("time,k_shoot,c_shoot,k_vi,c_vi\n")
        for i in range(0, len(ks_s), 100):
            f.write("%.12e,%.12e,%.12e,%.12e,%.12e\n"
                    % (i * 0.01, ks_s[i], cs_s[i], ks_v[i], cs_v[i]))
    summary["k_end_shooting"] = float(ks_s[-1])
    summary["k_end_vi"] = float(ks_v[-1])
    summary["h_step"] = float(KG[1] - KG[0])
    print(f"замкнутые контуры из k0={K0}: k(40) пристрелка={ks_s[-1]:.6f}, VI={ks_v[-1]:.6f} "
          f"(k* = {KSTAR:.6f}, полшага сетки = {0.5 * summary['h_step']:.4f})")
    summary["z_sum"] = "%.12f" % float(np.sum(cpol))
    summary["wall_s"] = time.perf_counter() - t0
    with open(os.path.join(RES, "summary_ramsey_h2.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print("z_sum=%s готово за %.1f с" % (summary["z_sum"], summary["wall_s"]))


if __name__ == "__main__":
    main()
