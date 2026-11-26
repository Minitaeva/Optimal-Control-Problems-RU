"""LQR-стабилизация системы «тележка–маятник»: ДАРЕ итерациями Риккати, замкнутый контур RK4.

Модель (единый источник истины: _work/ch04/SPEC.md, раздел 1):
    x = [x, dx, phi, dphi], phi отсчитывается от ВЕРХНЕГО положения равновесия (phi=0 — вверх),
    маятник = точечная масса m на невесомом стержне длины l, сила u приложена к тележке (Н).
    ddx   = (u + m*l*dphi^2*sin(phi) - m*g*sin(phi)*cos(phi)) / (M + m*sin(phi)^2)
    ddphi = (-cos(phi)*(u + m*l*dphi^2*sin(phi)) + (M+m)*g*sin(phi)) / (l*(M + m*sin(phi)^2))
Базовые веса Q = diag(1,0.1,10,0.1), R = 1; ДАРЕ итерациями значений из P=0.
Параллельный артефакт: пакет из 9 решений ДАРЕ по парам (q,r) + развёртки по начальным углам.
Копия для host-2 (Intel Core Ultra 9 275HX, 8 P-ядер + 16 E-ядер = 24 логических ядра; сетка воркеров 1..24). Протокол в остальном идентичен бенчмарку host-1.
"""
import argparse
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

M, MPOLE, L, G = 1.0, 0.1, 0.5, 9.81
USAT = 10.0
Q = np.diag([1.0, 0.1, 10.0, 0.1])
R = np.array([[1.0]])
DT_RIC, N_RIC = 0.01, 20000
TOL_RIC = 1e-12
DT_SIM, T_SIM = 0.01, 5.0
X0 = np.array([0.0, 0.0, 0.2, 0.0])
QS = (0.1, 1.0, 10.0)
RS = (0.1, 1.0, 10.0)


def rhs(x, u):
    """Нелинейная правая часть f(x,u)."""
    s, c = math.sin(x[2]), math.cos(x[2])
    den = M + MPOLE * s * s
    ddx = (u + MPOLE * L * x[3] ** 2 * s - MPOLE * G * s * c) / den
    ddphi = (-c * (u + MPOLE * L * x[3] ** 2 * s) + (M + MPOLE) * G * s) / (L * den)
    return np.array([x[1], ddx, x[3], ddphi])


def linear_ab():
    """Аналитическая линеаризация в верхнем положении равновесия."""
    A = np.array([[0.0, 1.0, 0.0, 0.0],
                  [0.0, 0.0, -MPOLE * G / M, 0.0],
                  [0.0, 0.0, 0.0, 1.0],
                  [0.0, 0.0, (M + MPOLE) * G / (L * M), 0.0]])
    B = np.array([[0.0], [1.0 / M], [0.0], [-1.0 / (L * M)]])
    return A, B


def jac_numeric(x, u, h=1e-6):
    """Якобианы rhs центральными разностями (проверка линеаризации V1)."""
    n = len(x)
    A = np.zeros((n, n))
    B = np.zeros((n, 1))
    for j in range(n):
        e = np.zeros(n)
        e[j] = h
        A[:, j] = (rhs(x + e, u) - rhs(x - e, u)) / (2 * h)
    B[:, 0] = (rhs(x, u + h) - rhs(x, u - h)) / (2 * h)
    return A, B


def discretize(A, B, Q, R, ts):
    """ZOH-дискретизация усечённым рядом Тейлора 2-го порядка (фиксированные формулы
    проектирования, одинаковые на всех платформах): Ad = I + ts*A + ts^2/2*A^2,
    Bd = ts*B + ts^2/2*A*B, Qd = ts*Q + ts^2/2*(A'Q + Q A), Rd = ts*R."""
    n = A.shape[0]
    A2 = A @ A
    Ad = np.eye(n) + ts * A + 0.5 * ts * ts * A2
    Bd = ts * B + 0.5 * ts * ts * (A @ B)
    Qd = ts * Q + 0.5 * ts * ts * (A.T @ Q + Q @ A)
    Rd = ts * R
    return Ad, Bd, Qd, Rd


def dare(Ad, Bd, Qd, Rd):
    """Дискретное ДАРЕ итерациями значений из P=0; возвращает (P, K, iters), где K —
    ZOH-усиление в каждом периоде. Итерации сходятся монотонно к стабилизирующему решению,
    если (Ad,Bd) стабилизируемо и (Ad, Qd**0.5) детектируемо; вызывающий код проверяет
    допуск, невязку ДАРЕ и rho(Ad - Bd K) для каждого набора параметров."""
    n = Ad.shape[0]
    P = np.zeros((n, n))
    iters = 0
    for _ in range(N_RIC):
        iters += 1
        S = Rd + Bd.T @ P @ Bd
        K = np.linalg.solve(S, Bd.T @ P @ Ad)
        Pn = Qd + Ad.T @ P @ (Ad - Bd @ K)
        err = np.linalg.norm(Pn - P) / max(np.linalg.norm(P), 1e-300)
        P = Pn
        if err < TOL_RIC:
            break
    S = Rd + Bd.T @ P @ Bd
    K = np.linalg.solve(S, Bd.T @ P @ Ad)
    return P, K, iters


def riccati_residual(Ad, Bd, Qd, Rd, P, K):
    """V2: норма невязки дискретного алгебраического уравнения Риккати."""
    return Qd + Ad.T @ P @ Ad - P - Ad.T @ P @ Bd @ K


def rk4(x, u, dt):
    k1 = rhs(x, u)
    k2 = rhs(x + 0.5 * dt * k1, u)
    k3 = rhs(x + 0.5 * dt * k2, u)
    k4 = rhs(x + dt * k3, u)
    return x + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0


def rollout(K, x0, dt=DT_SIM, t_end=T_SIM):
    """Замкнутый контур; возвращает (ts, xs, us, J), где us — u до насыщения."""
    n = int(round(t_end / dt)) + 1
    ts = np.linspace(0.0, t_end, n)
    xs = np.zeros((n, 4))
    us = np.zeros(n)
    x = x0.copy()
    J = 0.0
    xs[0] = x
    for k in range(n - 1):
        u_raw = float((-(K @ x))[0])
        J += dt * (float(x @ Q @ x) + u_raw * R[0, 0] * u_raw)  # прямоугольная сумма текущих затрат
        u = max(-USAT, min(USAT, u_raw))
        x = rk4(x, u, dt)
        xs[k + 1] = x
        us[k] = u_raw
    us[n - 1] = float((-(K @ x))[0])
    return ts, xs, us, J


def family_task(args):
    """Рабочая задача: ДАРЕ + развёртка для одной пары (q, r)."""
    q, r, phi0 = args
    A, B = linear_ab()
    Ad, Bd, Qd, Rd = discretize(A, B, q * Q, np.array([[r]]), DT_RIC)
    P, K, iters = dare(Ad, Bd, Qd, Rd)
    res = float(np.linalg.norm(riccati_residual(Ad, Bd, Qd, Rd, P, K)))
    ts, xs, us, J = rollout(K, np.array([0.0, 0.0, phi0, 0.0]))
    rho = max(abs(np.linalg.eigvals(Ad - Bd @ K)))
    return q, r, K, rho, J, xs[-1, 2], iters, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                     "..", "results"))
    ap.add_argument("--workers", type=int, default=1, choices=(1, 2, 4, 8, 12, 16, 20, 24))
    ap.add_argument("--bench", action="store_true", help="parallel speedup benchmark")
    args = ap.parse_args()
    os.makedirs(args.output, exist_ok=True)
    out = {}

    A, B = linear_ab()
    An, Bn = jac_numeric(np.zeros(4), 0.0)
    v1 = float(max(np.abs(A - An).max(), np.abs(B - Bn).max()))
    Ad, Bd, Qd, Rd = discretize(A, B, Q, R, DT_RIC)
    P, K, iters = dare(Ad, Bd, Qd, Rd)
    v2 = float(np.linalg.norm(riccati_residual(Ad, Bd, Qd, Rd, P, K)))
    v3 = float(max(abs(np.linalg.eigvals(Ad - Bd @ K))))
    print(f"V1_linearization_max={v1:.3e}")
    print(f"V2_riccati_residual={v2:.3e}")
    print(f"V3_spectral_radius={v3:.12f}")
    print(f"riccati_iters={iters}")
    out["checks"] = {"V1": v1, "V2": v2, "V3": v3, "riccati_iters": iters}
    out["K_baseline"] = K.ravel().tolist()
    out["P_baseline_sum"] = float(P.sum())

    t0 = time.perf_counter()
    ts, xs, us, J = rollout(K, X0)
    t1 = time.perf_counter()
    print(f"K_sum={K.sum():.12f} P_sum={P.sum():.12f} J_cost={J:.12f}")
    print(f"x_final=[{xs[-1,0]:.12f},{xs[-1,1]:.12f},{xs[-1,2]:.12f},{xs[-1,3]:.12f}]")
    print(f"u_max={np.abs(us).max():.9f} rollout_seconds={t1-t0:.6f}")
    out["K_sum"] = float(K.sum())
    out["P_sum"] = float(P.sum())
    out["J_cost"] = J
    out["x_final"] = xs[-1].tolist()
    out["u_max_abs"] = float(np.abs(us).max())

    traj = np.column_stack([ts, xs, us])
    np.savetxt(os.path.join(args.output, "traj_python_h2.csv"), traj, delimiter=",",
               header="time,x,dotx,phi,dotphi,u", comments="", fmt="%.12e")

    # Семейство Q/R: последовательный эталон, затем (опционально) параллельный бенчмарк.
    tasks = [(q, r, 0.2) for q in QS for r in RS]
    if not args.bench:
        rows = [family_task(t) for t in tasks]
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(family_task, tasks))
    fam_sum = float(sum(r[2].sum() for r in rows))
    fam_res = max(r[7] for r in rows)
    assert all(r[6] < N_RIC for r in rows), "family DARE did not reach tolerance"
    assert all(r[3] < 1.0 for r in rows), "family closed loop not stable"
    print(f"K_family_sum={fam_sum:.12f} K_family_residual_max={fam_res:.3e}")
    out["K_family_sum"] = fam_sum
    out["K_family_residual_max"] = fam_res
    if not args.bench:
            with open(os.path.join(args.output, "qr_family_h2.csv"), "w") as f:
            f.write("q,r,K1,K2,K3,K4,rho_cl,J_cost,phi_final,iters,residual\n")
            for q, r, Kf, rho, Jf, phif, it, res in rows:
                f.write(f"{q},{r}," + ",".join(f"{v:.12e}" for v in Kf.ravel()) +
                        f",{rho:.12e},{Jf:.12e},{phif:.12e},{it},{res:.3e}\n")

    if args.bench:
        reps, times = 3, []
        for _ in range(reps):
            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                list(pool.map(family_task, tasks))
            times.append(time.perf_counter() - t0)
        times.sort()
        med = times[1]
        out["bench"] = {"workers": args.workers, "median_seconds": med, "samples": times}
        print(f"workers={args.workers} median_seconds={med:.6f}")

    with open(os.path.join(args.output, "summary_h2.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
