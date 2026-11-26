"""LQR-стабилизация относительного движения (Hill-Clohessy-Wiltshire): замкнутый контур RK4.

Модель (единый источник истины: _work/ch04/SPEC.md, раздел 3.2, упражнение для книги):
    Главный аппарат: круговая орбита r0 = 7000 км, mu = 3.986004418e14 м^3/с^2, n = sqrt(mu/r0^3).
    Относительное состояние в LVLH z = [x, y, z, dx, dy, dz] (м, м/с; x — радиальное,
    y — вдоль трека, z — поперечное); тяга-ускорение a в R^3, |a_i| <= 0.1 м/с^2 (только при моделировании):
        x_dd = 3 n^2 x + 2 n dy + a_x
        y_dd = -2 n dx + a_y
        z_dd = -n^2 z + a_z
    A_cw = [[0,0,0,1,0,0],[0,0,0,0,1,0],[0,0,0,0,0,1],
            [3n^2,0,0,0,2n,0],[0,0,0,-2n,0,0],[0,0,-n^2,0,0,0]],  B_cw = [[0_3],[I_3]].
    Q_cw = diag(1,1,1,100,100,100), R_cw = 1e4*I_3, T_s = 1.0 с (ZOH-синтез Тейлора-2).
    НУ z0 = [50, -30, 20, 0.05, -0.02, 0.01]; T_sim = 2 орбитальных периода (T_orb = 2*pi/n).
Дискретное DARE методом value iteration (N=20000, tol 1e-12 относительная) как в разделе 4.1.
"""
import argparse
import json
import math
import os
import time

import numpy as np

MU = 3.986004418e14          # м^3/с^2
R0 = 7.0e6                   # м
N_ORB = math.sqrt(MU / R0 ** 3)   # среднее движение, рад/с
T_ORB = 2.0 * math.pi / N_ORB     # с
ASAT = 0.1                   # м/с^2, насыщение только при моделировании
Q_CW = np.diag([1.0, 1.0, 1.0, 100.0, 100.0, 100.0])
R_CW = 1e4 * np.eye(3)
DT_RIC, N_RIC, TOL_RIC = 1.0, 20000, 1e-12
DT_SIM = 1.0
N_STEPS = int(round(2.0 * T_ORB / DT_SIM))   # 2 орбитальных периода
Z0 = np.array([50.0, -30.0, 20.0, 0.05, -0.02, 0.01])


def cw_ab():
    """Непрерывные матрицы CW: A (6x6), B (6x3)."""
    n2 = N_ORB * N_ORB
    A = np.zeros((6, 6))
    A[0, 3] = 1.0
    A[1, 4] = 1.0
    A[2, 5] = 1.0
    A[3, 0] = 3.0 * n2
    A[3, 4] = 2.0 * N_ORB
    A[4, 3] = -2.0 * N_ORB
    A[5, 2] = -n2
    B = np.zeros((6, 3))
    B[3, 0] = 1.0
    B[4, 1] = 1.0
    B[5, 2] = 1.0
    return A, B


def discretize(A, B, Q, R, ts):
    """ZOH-дискретизация усечением ряда Тейлора 2-го порядка (фиксированные формулы синтеза),
    одинаковые на всех платформах: Ad = I + ts*A + ts^2/2*A^2, Bd = ts*B + ts^2/2*A*B,
    Qd = ts*Q + ts^2/2*(A'Q + Q A), Rd = ts*R."""
    n = A.shape[0]
    A2 = A @ A
    Ad = np.eye(n) + ts * A + 0.5 * ts * ts * A2
    Bd = ts * B + 0.5 * ts * ts * (A @ B)
    Qd = ts * Q + 0.5 * ts * ts * (A.T @ Q + Q @ A)
    Rd = ts * R
    return Ad, Bd, Qd, Rd


def dare(Ad, Bd, Qd, Rd):
    """Дискретное DARE методом value iteration из P=0; возвращает (P, K, iters), где K —
    ZOH-усиление, применяемое на каждом периоде. Итерации сходятся монотонно к стабилизирующему
    решению, если (Ad,Bd) стабилизируема и (Ad, Qd**0.5) детектируема; вызывающий код проверяет
    достижение точности, невязку DARE и rho(Ad - Bd K) для каждого набора параметров. Дискретный
    критерий J_d = sum T_s*(z'Qz + a'Ra) — самостоятельная формулировка (точная ZOH-дискретизация
    непрерывного критерия добавляет перекрёстный член состояние–управление, при T_s = 1 с
    с n*T_s ~ 1e-3 им пренебрегаем)."""
    P = np.zeros((Ad.shape[0], Ad.shape[0]))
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
    """V2: фробениусова норма невязки дискретного алгебраического уравнения Риккати."""
    return float(np.linalg.norm(Qd + Ad.T @ P @ Ad - P - Ad.T @ P @ Bd @ K))


def rk4_cw(z, u, dt):
    """Правая часть CW f(z, a)."""
    k1 = rhs_cw(z, u)
    k2 = rhs_cw(z + 0.5 * dt * k1, u)
    k3 = rhs_cw(z + 0.5 * dt * k2, u)
    k4 = rhs_cw(z + dt * k3, u)
    return z + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0


def rhs_cw(z, u):
    """Один шаг RK4 (линейной) модели CW с ZOH-ускорением."""
    n2 = N_ORB * N_ORB
    return np.array([z[3], z[4], z[5],
                     3.0 * n2 * z[0] + 2.0 * N_ORB * z[4] + u[0],
                     -2.0 * N_ORB * z[3] + u[1],
                     -n2 * z[2] + u[2]])


def rollout(K, z0):
    """Замкнутая траектория CW; возвращает (zs, us, J). a сохраняется и входит в стоимость
    до насыщения, J — прямоугольная сумма текущей стоимости."""
    zs = np.zeros((N_STEPS + 1, 6))
    us = np.zeros((N_STEPS + 1, 3))
    z = z0.copy()
    zs[0] = z
    J = 0.0
    for k in range(N_STEPS):
        u_raw = -(K @ z)
        J += DT_SIM * (float(z @ Q_CW @ z) + float(u_raw @ R_CW @ u_raw))
        u = np.maximum(-ASAT, np.minimum(ASAT, u_raw))
        z = rk4_cw(z, u, DT_SIM)
        zs[k + 1] = z
        us[k] = u_raw
    us[N_STEPS] = -(K @ z)
    return zs, us, J


def save_summary(output, part):
    """Дописывает контрольные суммы этой части в results/summary.json (файл общий для обеих частей)."""
    path = os.path.join(output, "summary.json")
    data = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    data.update(part)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="results")
    args = ap.parse_args()
    os.makedirs(args.output, exist_ok=True)
    out = {}

    print(f"n_orbital={N_ORB:.12e} T_orb={T_ORB:.12f} n_steps={N_STEPS}")

    # Синтез: ZOH-дискретизация при T_s = 1 с, дискретное DARE.
    A, B = cw_ab()
    Ad, Bd, Qd, Rd = discretize(A, B, Q_CW, R_CW, DT_RIC)
    P, K, iters = dare(Ad, Bd, Qd, Rd)
    v2 = riccati_residual(Ad, Bd, Qd, Rd, P, K)
    v3 = float(max(abs(np.linalg.eigvals(Ad - Bd @ K))))
    assert iters < N_RIC, "DARE tolerance not reached within N iterations"
    assert v3 < 1.0, "closed loop unstable: rho(Ad - Bd K) >= 1"
    print(f"dare_tol_reached={1 if iters < N_RIC else 0}")
    print(f"V2_riccati_residual={v2:.3e}")
    print(f"V3_spectral_radius={v3:.12f}")
    print(f"riccati_iters={iters}")
    out["checks"] = {"dare_tol_reached": iters < N_RIC, "V2": v2, "V3": v3,
                     "riccati_iters": iters}
    out["K"] = K.ravel().tolist()
    out["P_sum"] = float(P.sum())

    t0 = time.perf_counter()
    zs, us, J = rollout(K, Z0)
    t1 = time.perf_counter()
    print(f"K_sum={K.sum():.12f} P_sum={P.sum():.12f} J_cost={J:.12f}")
    print(f"z_final=[{zs[-1,0]:.12f},{zs[-1,1]:.12f},{zs[-1,2]:.12f},"
          f"{zs[-1,3]:.12f},{zs[-1,4]:.12f},{zs[-1,5]:.12f}]")
    print(f"a_max_abs={np.abs(us).max():.12f} rollout_seconds={t1 - t0:.6f}")
    out["K_sum"] = float(K.sum())
    out["J_cost"] = J
    out["z_final"] = zs[-1].tolist()
    out["a_max_abs"] = float(np.abs(us).max())

    traj = np.column_stack([np.arange(N_STEPS + 1) * DT_SIM, zs, us])
    np.savetxt(os.path.join(args.output, "traj_cw_python.csv"), traj, delimiter=",",
               header="time,x,y,z,dotx,doty,dotz,ax,ay,az", comments="", fmt="%.12e")

    save_summary(args.output, {"cw": out})


if __name__ == "__main__":
    main()
