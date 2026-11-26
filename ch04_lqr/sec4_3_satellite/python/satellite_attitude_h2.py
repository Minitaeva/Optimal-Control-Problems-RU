"""LQR-управление ориентацией твёрдого тела: перевод «из покоя в покой», замкнутый контур RK4.

Модель (единый источник истины: _work/ch04/SPEC.md, раздел 3.1):
    Твёрдое тело в главных осях, J = diag(200,150,100) кг·м^2, маховики u в R^3,
    |u_i| <= 2 Н·м (насыщение только при моделировании):
        J*w_dot = u - w x (J w)              (динамика Эйлера, связанные оси)
        q_dot   = 0.5 * q (x) [0; w]         (кватернион, скалярная компонента первая, body->inertial)
    Состояние для синтеза X = [2*qv; w] (линеаризация при q = тождественный, w = 0):
        A = [[0_3, I_3],[0_3, 0_3]],  B = [[0_3],[J^-1]]
    Q_att = diag(10,10,10,1,1,1), R_att = I_3, T_s = 0.01 с (A^2 = 0 ⇒ ZOH-дискретизация Тейлора-2 ТОЧНА).
    Дискретное DARE методом value iteration (N=20000, tol 1e-12 относительная) как в разделе 4.1.
Обратная связь на НЕЛИНЕЙНОЙ кватернионной модели: u = -K @ [2*sign(q0)*qv; w], ограничение ±2 Н·м.
Манёвр: поворот на 0.3 рад вокруг a = (1,1,1)/sqrt(3) к тождественной ориентации, dt = 0.01, T = 40 с.
Параллельный артефакт: ансамбль из 16 переворотов (4 угла × 4 оси), ускорение от числа процессов.
Копия для host-2 (Intel Core Ultra 9 275HX, 8 P-ядер + 16 E-ядер = 24 логических ядра; сетка воркеров 1..24). Протокол в остальном идентичен бенчмарку host-1.
"""
import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

JD = (200.0, 150.0, 100.0)          # главные моменты инерции, кг·м^2
USAT = 2.0                          # Н·м, насыщение только при моделировании
Q_ATT = np.diag([10.0, 10.0, 10.0, 1.0, 1.0, 1.0])
R_ATT = np.eye(3)
DT_RIC, N_RIC, TOL_RIC = 0.01, 20000, 1e-12
DT_SIM, T_SIM = 0.01, 40.0
N_STEPS = int(round(T_SIM / DT_SIM))          # 4000 шагов
THETA0 = 0.3                                   # рад, номинальный угол поворота
AXIS0 = (1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0))
THETAS = (0.1, 0.2, 0.3, 0.4)                  # углы ансамбля, рад
AXES = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
        (1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0)))

_K = None  # усиление, общее для воркеров пула


def qmul(a, b):
    """Кватернионное произведение a (x) b, скалярная компонента первая."""
    return np.array([
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]])


def design_ab():
    """Линейная модель для синтеза при q = тождественный, w = 0: A (6x6), B (6x3)."""
    A = np.zeros((6, 6))
    A[0:3, 3:6] = np.eye(3)
    B = np.zeros((6, 3))
    B[3, 0] = 1.0 / JD[0]
    B[4, 1] = 1.0 / JD[1]
    B[5, 2] = 1.0 / JD[2]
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
    критерий J_d = sum T_s*(x'Qx + u'Ru) — самостоятельная формулировка (точная ZOH-дискретизация
    непрерывного критерия добавляет перекрёстный член состояние–управление, при T_s = 0.01 с
    им пренебрегаем)."""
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


def rhs_att(q, w, u):
    """Нелинейная правая часть f((q, w), u): q_dot = 0.5*q (x) [0; w], J*w_dot = u - w x (J w)."""
    qd = 0.5 * qmul(q, np.array([0.0, w[0], w[1], w[2]]))
    jw = (JD[0] * w[0], JD[1] * w[1], JD[2] * w[2])
    wd = ((u[0] - (w[1] * jw[2] - w[2] * jw[1])) / JD[0],
          (u[1] - (w[2] * jw[0] - w[0] * jw[2])) / JD[1],
          (u[2] - (w[0] * jw[1] - w[1] * jw[0])) / JD[2])
    return qd, np.array(wd)


def rk4_att(q, w, u, dt):
    """Один шаг RK4 нелинейной модели ориентации с ZOH-управлением; кватернион
    нормируется ПОСЛЕ полного шага (фиксированный порядок операций на всех платформах)."""
    q1, w1 = rhs_att(q, w, u)
    q2, w2 = rhs_att(q + 0.5 * dt * q1, w + 0.5 * dt * w1, u)
    q3, w3 = rhs_att(q + 0.5 * dt * q2, w + 0.5 * dt * w2, u)
    q4, w4 = rhs_att(q + dt * q3, w + dt * w3, u)
    qn = q + dt * (q1 + 2.0 * q2 + 2.0 * q3 + q4) / 6.0
    wn = w + dt * (w1 + 2.0 * w2 + 2.0 * w3 + w4) / 6.0
    qn = qn / math.sqrt(qn[0] * qn[0] + qn[1] * qn[1] + qn[2] * qn[2] + qn[3] * qn[3])
    return qn, wn


def design_state(q, w):
    """X = [2*sign(q0)*qv; w]: ошибка ориентации, удерживаемая в ближайшей полусфере."""
    s = 1.0 if q[0] >= 0.0 else -1.0
    return np.array([2.0 * s * q[1], 2.0 * s * q[2], 2.0 * s * q[3], w[0], w[1], w[2]])


def rollout(K, q0, w0):
    """Замкнутый переворот; возвращает (qs, ws, us, J). u сохраняется и входит в стоимость
    до насыщения, J — прямоугольная сумма текущей стоимости с X из текущих (q, w)."""
    qs = np.zeros((N_STEPS + 1, 4))
    ws = np.zeros((N_STEPS + 1, 3))
    us = np.zeros((N_STEPS + 1, 3))
    q, w = q0.copy(), w0.copy()
    qs[0], ws[0] = q, w
    J = 0.0
    for k in range(N_STEPS):
        X = design_state(q, w)
        u_raw = -(K @ X)
        J += DT_SIM * (float(X @ Q_ATT @ X) + float(u_raw @ R_ATT @ u_raw))
        u = np.maximum(-USAT, np.minimum(USAT, u_raw))
        q, w = rk4_att(q, w, u, DT_SIM)
        qs[k + 1], ws[k + 1] = q, w
        us[k] = u_raw
    us[N_STEPS] = -(K @ design_state(q, w))
    return qs, ws, us, J


def v1_quat_angle(qs):
    """Проверка V1: максимум по траектории |2*acos(|q0|) - ||2 qv|||,
    т.е. расхождение истинного угла поворота и малоуглового состояния синтеза."""
    m = 0.0
    for q in qs:
        c = min(1.0, abs(q[0]))
        m = max(m, abs(2.0 * math.acos(c) - 2.0 * math.sqrt(q[1] * q[1] + q[2] * q[2] + q[3] * q[3])))
    return m


def _init_worker(K):
    global _K
    _K = K


def ensemble_task(task):
    """Воркер: замкнутый переворот для одной пары (theta0, axis); возвращает J манёвра."""
    theta, axis = task
    q0 = np.array([math.cos(0.5 * theta), axis[0] * math.sin(0.5 * theta),
                   axis[1] * math.sin(0.5 * theta), axis[2] * math.sin(0.5 * theta)])
    _, _, _, J = rollout(_K, q0, np.zeros(3))
    return J


def save_summary(output, part):
    """Дописывает контрольные суммы этой части в results/summary_h2.json (файл общий для обеих частей)."""
    path = os.path.join(output, "summary_h2.json")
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
    ap.add_argument("--workers", type=int, default=1, choices=(1, 2, 4, 8, 12, 16, 20, 24))
    ap.add_argument("--bench", action="store_true", help="parallel speedup benchmark (all worker counts)")
    args = ap.parse_args()
    os.makedirs(args.output, exist_ok=True)
    out = {}

    # Синтез: линейная модель, ZOH-дискретизация, дискретное DARE.
    A, B = design_ab()
    Ad, Bd, Qd, Rd = discretize(A, B, Q_ATT, R_ATT, DT_RIC)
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

    # Номинальный переворот: 0.3 рад вокруг (1,1,1)/sqrt(3).
    q0 = np.array([math.cos(0.5 * THETA0)] + [a * math.sin(0.5 * THETA0) for a in AXIS0])
    t0 = time.perf_counter()
    qs, ws, us, J = rollout(K, q0, np.zeros(3))
    t1 = time.perf_counter()
    v1 = v1_quat_angle(qs)
    print(f"V1_quat_angle_max={v1:.3e}")
    out["checks"]["V1"] = v1
    print(f"K_sum={K.sum():.12f} P_sum={P.sum():.12f} J_cost={J:.12f}")
    print(f"q_final=[{qs[-1,0]:.12f},{qs[-1,1]:.12f},{qs[-1,2]:.12f},{qs[-1,3]:.12f}]")
    print(f"w_final=[{ws[-1,0]:.12f},{ws[-1,1]:.12f},{ws[-1,2]:.12f}]")
    print(f"u_max_abs={np.abs(us).max():.12f} rollout_seconds={t1 - t0:.6f}")
    out["K_sum"] = float(K.sum())
    out["J_cost"] = J
    out["q_final"] = qs[-1].tolist()
    out["w_final"] = ws[-1].tolist()
    out["u_max_abs"] = float(np.abs(us).max())

    traj = np.column_stack([np.arange(N_STEPS + 1) * DT_SIM, qs, ws, us])
    np.savetxt(os.path.join(args.output, "traj_attitude_python_h2.csv"), traj, delimiter=",",
               header="time,q0,q1,q2,q3,w1,w2,w3,u1,u2,u3", comments="", fmt="%.12e")

    # Параллельный артефакт: ансамбль из 16 переворотов, сначала последовательный запуск.
    global _K
    _K = K
    tasks = [(th, ax) for th in THETAS for ax in AXES]
    js = [ensemble_task(t) for t in tasks]
    ens_sum = float(sum(js))
    print(f"ens_J_sum={ens_sum:.12f}")
    out["ens_J_sum"] = ens_sum

    if args.bench:
        reps = 3
        rows = {}
        for wcount in (1, 2, 4, 8, 12, 16, 20, 24):
            times = []
            for _ in range(reps):
                t0 = time.perf_counter()
                with ProcessPoolExecutor(max_workers=wcount, initializer=_init_worker,
                                         initargs=(K,)) as pool:
                    js_par = list(pool.map(ensemble_task, tasks))
                times.append(time.perf_counter() - t0)
            s = float(sum(js_par))
            if abs(s - ens_sum) > 1e-9 * max(1.0, abs(ens_sum)):
                raise SystemExit(f"checksum mismatch at workers={wcount}: {s} vs {ens_sum}")
            rows[wcount] = sorted(times)
            print(f"workers={wcount} median_seconds={rows[wcount][1]:.6f} "
                  f"samples={[f'{x:.6f}' for x in rows[wcount]]}")
        base = rows[1][1]
        path = os.path.join(args.output, "speedup_43_python_h2.csv")
        with open(path, "w", encoding="utf-8") as f:
            f.write("workers,median_seconds,speedup,sample1,sample2,sample3\n")
            for wcount in (1, 2, 4, 8, 12, 16, 20, 24):
                med = rows[wcount][1]
                f.write(f"{wcount},{med:.6f},{base / med:.6f},"
                        f"{rows[wcount][0]:.6f},{rows[wcount][1]:.6f},{rows[wcount][2]:.6f}\n")
        out["bench"] = {str(w): {"median_seconds": rows[w][1], "samples": rows[w]}
                        for w in rows}

    save_summary(args.output, {"attitude": out})


if __name__ == "__main__":
    main()
