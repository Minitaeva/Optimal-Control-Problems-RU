"""LQG-управление маятником на тележке: фильтр Калмана, EKF, стохастический замкнутый контур.

Модель (единый источник истины: _work/ch04/SPEC.md, разделы 0, 1, 2):
    x = [x, dx, phi, dphi], phi отсчитывается от ВЕРХНЕГО положения равновесия (phi=0),
    ddx   = (u + d + m*l*dphi^2*sin(phi) - m*g*sin(phi)*cos(phi)) / (M + m*sin(phi)^2)
    ddphi = (-cos(phi)*(u + d + m*l*dphi^2*sin(phi)) + (M+m)*g*sin(phi)) / (l*(M + m*sin(phi)^2))
Возмущение силы d(t) (Н) входит в силу тележки так же, как управление; вход объекта
u_total = u + d, где u = -K xhat (базовое дискретное LQR-усиление по схеме sec4_1:
ZOH-дискретизация Тейлора-2 при T_s = 0.01 с + итерации ДАРЕ, Q=diag(1,0.1,10,0.1), R=1).
Измерения: y = [x, phi] + v; оба шума читаются из ОБЩИХ CSV-файлов (python/gen_noise.py),
поэтому все платформы моделируют одинаковые реализации шума и случайности во время
исполнения нет.

Оценители (период T_s = dt = 0.01 с, оба стартуют из xhat0 = 0, P0 = I4):
    KF  : прогноз xhat- = Ad xhat + Bd u_applied; P- = Ad P Ad' + W_d,
          W_d = sig_d^2 * Ts * (Gd Gd'), Gd = Ts*G + Ts^2/2 * A G, G = B (возмущение
          входит как управление); стандартная коррекция с C = [[1,0,0,0],[0,0,1,0]],
          R_kf = diag(sig_x^2, sig_phi^2).
    EKF : прогноз состояния через нелинейную правую часть по RK4 (ZOH-управление, dt = 0.01);
          якобиан F = df/dx центральными разностями (h = 1e-6) в ПРОГНОЗИРУЕМОМ состоянии;
          дискретная матрица перехода Fd = I + Ts*F + Ts^2/2 * F F (та же конвенция Тейлора-2);
          P- = Fd P Fd' + W_d; коррекция та же, что у KF.
Оценителю подаётся ПРИМЕНЁННОЕ (после насыщения) управление; возмущение d ему неизвестно.

Метрики прогона: rmse_x, rmse_phi (ошибка оценки ПОСЛЕ КОРРЕКЦИИ относительно истинного
состояния при t >= 1 с), J_cost (сумма прямоугольников x'Qx + u'Ru вдоль ИСТИННОЙ
траектории с u = до насыщения -K xhat). Стоимость J_cost — САМОСТОЯТЕЛЬНЫЙ ДИСКРЕТНЫЙ
критерий J_d = sum_k T_s (x'Qx + u'Ru); точная ZOH-дискретизация непрерывного критерия
дала бы перекрёстное слагаемое x-u, которым при T_s = 0.01 с пренебрегаем. Агрегаты по
ансамблю из 32 прогонов + проверки ковариации V4 (max|P-P'| и мин. собственное значение
P в моменты t = 1, 5, 10 с).
Параллельный артефакт: параллельная единица — ОДИН ПОЛНЫЙ ансамбль из 32 прогонов
(--bench, workers 1/2/4/8/12/16/20/24, медиана 3 повторов, агрегированные контрольные суммы
проверяются на совпадение между числом воркеров).
Копия для host-2 (Intel Core Ultra 9 275HX, 8 P-ядер + 16 E-ядер = 24 логических ядра; сетка воркеров 1..24). Протокол в остальном идентичен бенчмарку host-1.
"""
import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np

M, MPOLE, L, G = 1.0, 0.1, 0.5, 9.81
USAT = 10.0
Q = np.diag([1.0, 0.1, 10.0, 0.1])
R = np.array([[1.0]])
DT_RIC, N_RIC = 0.01, 20000
TOL_RIC = 1e-12
TS, T_SIM = 0.01, 10.0
N_STEPS = int(round(T_SIM / TS))          # 1000
M_RUNS = 32
X0_TRUE = np.array([0.0, 0.0, 0.2, 0.0])  # истинное начальное состояние, каждый прогон
XHAT0 = np.zeros(4)
P0 = np.eye(4)
SIG_D, SIG_X, SIG_PHI = 0.5, 0.01, 0.01
SEED = 20260704                           # здесь только справочно; шум берётся из файлов
RMSE_T0 = 1.0                             # RMSE оценки при t >= 1 с
K_RMSE = int(round(RMSE_T0 / TS))         # первый индекс выборки (k+1 >= 100)
P_SAMPLES = (100, 500, 1000)              # индексы выборки V4 (t = 1, 5, 10 с)


def rhs(x, u):
    """Нелинейная правая часть f(x,u), u — ПОЛНАЯ сила на тележке (управление + возмущение)."""
    s, c = math.sin(x[2]), math.cos(x[2])
    den = M + MPOLE * s * s
    ddx = (u + MPOLE * L * x[3] ** 2 * s - MPOLE * G * s * c) / den
    ddphi = (-c * (u + MPOLE * L * x[3] ** 2 * s) + (M + MPOLE) * G * s) / (L * den)
    return np.array([x[1], ddx, x[3], ddphi])


def linear_ab():
    """Аналитическая линеаризация в верхнем положении равновесия (как в sec4_1)."""
    A = np.array([[0.0, 1.0, 0.0, 0.0],
                  [0.0, 0.0, -MPOLE * G / M, 0.0],
                  [0.0, 0.0, 0.0, 1.0],
                  [0.0, 0.0, (M + MPOLE) * G / (L * M), 0.0]])
    B = np.array([[0.0], [1.0 / M], [0.0], [-1.0 / (L * M)]])
    return A, B


def jac_numeric(x, u, h=1e-6):
    """Якобиан rhs центральными разностями в (x, u); используется EKF (и проверкой V1)."""
    n = len(x)
    A = np.zeros((n, n))
    for j in range(n):
        e = np.zeros(n)
        e[j] = h
        A[:, j] = (rhs(x + e, u) - rhs(x - e, u)) / (2 * h)
    return A


def discretize(A, B, Q, R, ts):
    """ZOH-дискретизация усечением ряда Тейлора 2-го порядка (фиксированные формулы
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
    """Дискретное ДАРЕ итерациями значения из P=0; возвращает (P, K, iters), где K —
    ZOH-усиление, прикладываемое каждый период. Сходится монотонно к стабилизирующему
    решению при стабилизируемости (Ad,Bd) и детектируемости (Ad, Qd**0.5); вызывающий
    код проверяет достижение точности (iters < N_RIC), невязку ДАРЕ (V2) и rho(Ad - Bd K) (V3)."""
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
    """V2: матрица невязки дискретного алгебраического уравнения Риккати."""
    return Qd + Ad.T @ P @ Ad - P - Ad.T @ P @ Bd @ K


def rk4(x, u, dt):
    """Один шаг RK4 с фиксированным шагом и ZOH-управлением (u постоянно на шаге)."""
    k1 = rhs(x, u)
    k2 = rhs(x + 0.5 * dt * k1, u)
    k3 = rhs(x + 0.5 * dt * k2, u)
    k4 = rhs(x + dt * k3, u)
    return x + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0


def inv2(S):
    """Аналитическая обратная матрица 2x2 (одинаковая формула на всех платформах;
    НЕ библиотечный вызов)."""
    det = S[0, 0] * S[1, 1] - S[0, 1] * S[1, 0]
    return np.array([[S[1, 1], -S[0, 1]], [-S[1, 0], S[0, 0]]]) / det


def kf_update(xhat, P, y):
    """Стандартная коррекция KF/EKF с фиксированными C и R_kf; возвращает (xhat, P, asym)."""
    C = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    Rkf = np.array([[SIG_X * SIG_X, 0.0], [0.0, SIG_PHI * SIG_PHI]])
    S2 = C @ P @ C.T + Rkf
    Kg = P @ C.T @ inv2(S2)                       # калмановское усиление 4x2
    innov = np.array([y[0] - (C @ xhat)[0], y[1] - (C @ xhat)[1]])
    xhat = xhat + Kg @ innov
    P = (np.eye(4) - Kg @ C) @ P
    asym = float(np.abs(P - P.T).max())
    return xhat, P, asym


def min_eig(P):
    """Минимальное собственное значение симметричной матрицы 4x4."""
    return float(np.linalg.eigvalsh(P).min())


def simulate_run(dist, xn, phin, Ad, Bd, K, Wd):
    """Один прогон Монте-Карло: истинный объект + контур KF + контур EKF на одном и том же шуме.
    Возвращает метрики прогона (KF и EKF) и выборки ковариации для V4."""
    C = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    out = {}
    for est in ("kf", "ekf"):
        x = X0_TRUE.copy()
        xhat = XHAT0.copy()
        P = P0.copy()
        J = 0.0
        sx = sph = 0.0
        nrm = 0
        asym_max = 0.0
        mineig_min = math.inf
        trace_min = math.inf
        for k in range(N_STEPS):
            u_raw = float((-(K @ xhat))[0])
            J += TS * (float(x @ Q @ x) + u_raw * R[0, 0] * u_raw)
            u = max(-USAT, min(USAT, u_raw))       # применённое управление (после насыщения)
            x = rk4(x, u + dist[k], TS)            # истинный объект с возмущением
            y = (x[0] + xn[k], x[2] + phin[k])     # зашумлённое измерение x и phi
            if est == "kf":
                xhat_m = Ad @ xhat + Bd.ravel() * u
                Pm = Ad @ P @ Ad.T + Wd
            else:
                xhat_m = rk4(xhat, u, TS)          # нелинейный прогноз, ZOH-управление
                F = jac_numeric(xhat_m, u)         # якобиан в ПРОГНОЗИРУЕМОМ состоянии
                Fd = np.eye(4) + TS * F + 0.5 * TS * TS * (F @ F)
                Pm = Fd @ P @ Fd.T + Wd
            xhat, P, asym = kf_update(xhat_m, Pm, y)
            asym_max = max(asym_max, asym)
            if k + 1 in P_SAMPLES:
                mineig_min = min(mineig_min, min_eig(P))
                trace_min = min(trace_min, float(np.trace(P)))
            if k + 1 >= K_RMSE:                    # ошибка оценки при t >= 1 с
                ex = x[0] - xhat[0]
                eph = x[2] - xhat[2]
                sx += ex * ex
                sph += eph * eph
                nrm += 1
        out[est] = (math.sqrt(sx / nrm), math.sqrt(sph / nrm), J,
                    asym_max, mineig_min, trace_min)
    return out


def run_ensemble(noise, Ad, Bd, K, Wd, workers=1, pool_kind="thread"):
    """Параллельная единица: один полный ансамбль из 32 прогонов. Детерминирован при
    любом числе воркеров."""
    tasks = [(noise[r - 1][0], noise[r - 1][1], noise[r - 1][2])
             for r in range(1, M_RUNS + 1)]
    fixed = (Ad, Bd, K, Wd)
    if workers == 1:
        rows = [simulate_run(*t, *fixed) for t in tasks]
    elif pool_kind == "process":
        from multiprocessing import get_context
        ctx = get_context("spawn") if os.name == "nt" else None
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            rows = list(pool.map(_worker, tasks, [fixed] * M_RUNS))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_worker, tasks, [fixed] * M_RUNS))
    return rows


def _worker(t, fixed):
    Ad, Bd, K, Wd = fixed
    return simulate_run(t[0], t[1], t[2], Ad, Bd, K, Wd)


def aggregate(rows):
    """Контрольные суммы/агрегаты по ансамблю (суммы и средние в порядке прогонов)."""
    agg = {}
    for est in ("kf", "ekf"):
        rx = [r[est][0] for r in rows]
        rp = [r[est][1] for r in rows]
        Js = [r[est][2] for r in rows]
        agg[f"rmse_x_sum_{est}"] = float(sum(rx))
        agg[f"rmse_x_mean_{est}"] = float(np.mean(rx))
        agg[f"rmse_x_std_{est}"] = float(np.std(rx, ddof=0))
        agg[f"rmse_phi_sum_{est}"] = float(sum(rp))
        agg[f"rmse_phi_mean_{est}"] = float(np.mean(rp))
        agg[f"rmse_phi_std_{est}"] = float(np.std(rp, ddof=0))
        agg[f"J_mean_{est}"] = float(sum(Js) / M_RUNS)
        agg[f"asym_max_{est}"] = max(r[est][3] for r in rows)
        agg[f"mineig_min_{est}"] = min(r[est][4] for r in rows)
        agg[f"trace_min_{est}"] = min(r[est][5] for r in rows)
    return agg


def print_checksums(agg):
    """Печать контрольных строк key=value в фиксированном межплатформенном формате."""
    for key in ("rmse_x_sum_kf", "rmse_phi_sum_kf", "J_mean_kf",
                "rmse_x_sum_ekf", "rmse_phi_sum_ekf", "J_mean_ekf",
                "rmse_x_mean_kf", "rmse_x_std_kf", "rmse_phi_mean_kf", "rmse_phi_std_kf",
                "rmse_x_mean_ekf", "rmse_x_std_ekf", "rmse_phi_mean_ekf", "rmse_phi_std_ekf",
                "asym_max_kf", "asym_max_ekf", "mineig_min_kf", "mineig_min_ekf"):
        val = agg[key]
        if key.startswith(("asym", "mineig")):
            print(f"{key}={val:.3e}")
        else:
            print(f"{key}={val:.12f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="results")
    ap.add_argument("--noise", default=None, help="каталог шума (по умолчанию <output>/noise)")
    ap.add_argument("--workers", type=int, default=1, choices=(1, 2, 4, 8, 12, 16, 20, 24))
    ap.add_argument("--bench", action="store_true", help="бенчмарк параллельного ускорения")
    args = ap.parse_args()
    noise_dir = args.noise or os.path.join(args.output, "noise")
    os.makedirs(args.output, exist_ok=True)
    out = {}

    # Схема проектирования идентична sec4_1: аналитическая линеаризация -> Taylor-2 ZOH -> ДАРЕ.
    A, B = linear_ab()
    v1 = float(np.abs(A - jac_numeric(np.zeros(4), 0.0)).max())
    Ad, Bd, Qd, Rd = discretize(A, B, Q, R, TS)
    P, K, iters = dare(Ad, Bd, Qd, Rd)
    v2 = float(np.linalg.norm(riccati_residual(Ad, Bd, Qd, Rd, P, K)))
    v3 = float(max(abs(np.linalg.eigvals(Ad - Bd @ K))))
    print(f"V1_linearization_max={v1:.3e}")
    print(f"V2_riccati_residual={v2:.3e}")
    print(f"V3_spectral_radius={v3:.12f}")
    print(f"riccati_iters={iters}")
    print(f"dare_tol_reached={str(iters < N_RIC).lower()}")
    print(f"K_sum={K.sum():.12f} P_sum={P.sum():.12f}")
    out["checks"] = {"V1": v1, "V2": v2, "V3": v3, "riccati_iters": iters}
    out["K_baseline"] = K.ravel().tolist()
    out["K_sum"] = float(K.sum())
    out["P_sum"] = float(P.sum())

    # Матрица входа возмущения G входит так же, как управление (здесь G = B):
    Gd = TS * B + 0.5 * TS * TS * (A @ B)
    Wd = SIG_D * SIG_D * TS * (Gd @ Gd.T)

    # Общие реализации шума из CSV-файлов (однократно сгенерированы gen_noise.py).
    noise = []
    for r in range(1, M_RUNS + 1):
        dist = np.loadtxt(os.path.join(noise_dir, f"run{r:02d}_dist.csv"), skiprows=1)
        meas = np.loadtxt(os.path.join(noise_dir, f"run{r:02d}_meas.csv"),
                          skiprows=1, delimiter=",")
        noise.append((dist, meas[:, 0], meas[:, 1]))

    rows = run_ensemble(noise, Ad, Bd, K, Wd, workers=args.workers)
    agg = aggregate(rows)
    print_checksums(agg)
    out.update(agg)
    out["per_run"] = [{"run": r + 1,
                       "rmse_x_kf": rows[r]["kf"][0], "rmse_phi_kf": rows[r]["kf"][1],
                       "J_kf": rows[r]["kf"][2],
                       "rmse_x_ekf": rows[r]["ekf"][0], "rmse_phi_ekf": rows[r]["ekf"][1],
                       "J_ekf": rows[r]["ekf"][2]} for r in range(M_RUNS)]

    with open(os.path.join(args.output, "lqg_python_h2.csv"), "w") as f:
        f.write("run,rmse_x_kf,rmse_phi_kf,J_kf,rmse_x_ekf,rmse_phi_ekf,J_ekf\n")
        for r in range(M_RUNS):
            kf, ekf = rows[r]["kf"], rows[r]["ekf"]
            f.write(f"{r + 1},{kf[0]:.12e},{kf[1]:.12e},{kf[2]:.12e},"
                    f"{ekf[0]:.12e},{ekf[1]:.12e},{ekf[2]:.12e}\n")

    if args.bench:
        bench(out, noise, Ad, Bd, K, Wd, args.output)

    with open(os.path.join(args.output, "summary_h2.json"), "w") as f:
        json.dump(out, f, indent=2)


def bench(out, noise, Ad, Bd, K, Wd, output):
    """Бенчмарк ускорения: параллельная единица — один полный ансамбль из 32 прогонов;
    workers из {1,2,4,8,12,16,20,24}, медиана 3 повторов, агрегированные контрольные суммы обязаны
    совпадать между числами воркеров (побитно, т.к. каждый прогон детерминирован и независим)."""
    ref = aggregate(run_ensemble(noise, Ad, Bd, K, Wd, workers=1))
    ref_key = (ref["rmse_x_sum_kf"], ref["rmse_x_sum_ekf"], ref["J_mean_kf"], ref["J_mean_ekf"])
    results = []  # (workers, median, samples)
    for workers in (1, 2, 4, 8, 12, 16, 20, 24):
        samples = []
        for _ in range(3):
            t0 = time.perf_counter()
            rows = run_ensemble(noise, Ad, Bd, K, Wd, workers=workers,
                                pool_kind="process")
            samples.append(time.perf_counter() - t0)
            agg = aggregate(rows)
            got = (agg["rmse_x_sum_kf"], agg["rmse_x_sum_ekf"],
                   agg["J_mean_kf"], agg["J_mean_ekf"])
            assert all(a == b for a, b in zip(got, ref_key)), \
                f"checksum mismatch at workers={workers}"
        med = sorted(samples)[1]
        results.append((workers, med, samples))
        print(f"bench workers={workers} median_seconds={med:.6f}")
    med1 = results[0][1]
    path = os.path.join(output, "speedup_42_python_h2.csv")
    with open(path, "w") as f:
        f.write("workers,median_seconds,speedup,sample1,sample2,sample3\n")
        for workers, med, s in results:
            f.write(f"{workers},{med:.6f},{med1 / med:.6f},"
                    f"{s[0]:.6f},{s[1]:.6f},{s[2]:.6f}\n")
    out["bench"] = {str(w): m for w, m, _ in results}


if __name__ == "__main__":
    main()
