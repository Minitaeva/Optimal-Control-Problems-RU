# Линейное MPC тележки с маятником при ограничениях (SPEC ch6 2): задача бегущего
# горизонта конденсируется в строго выпуклую QP с ограничениями-КОРОБКОЙ по N
# будущим управлениям (уравнение состояния исключается подстановкой) и решается
# СОБСТВЕННЫМ двойственным активным методом Голдфарба–Иднани (допустимое начальное
# приближение не нужно, конечное число итераций). Расчетная модель: аналитическая
# линеаризация в верхнем положении, ZOH-дискретизация усечением Тейлора 2-го
# порядка, дискретный критерий гл. 4 и решение DARE как ТЕРМИНАЛЬНЫЙ вес —
# при неактивных ограничениях MPC-последовательность совпадает с LQR гл. 4,
# и именно ограничения отличают MPC. Объект: нелинейный RK4, шаг на период, та же правая часть, что в гл. 4/5.
import os
import time
import numpy as np
from scipy.integrate import solve_ivp

# ---------------- объект (константы гл. 4 сек. 4_1; phi от ВЕРХНЕГО положения) ----------------
M = 1.0
MPOLE = 0.1
L = 0.5
G = 9.81
USAT = 10.0

def rhs(x, u):
    s, c = np.sin(x[2]), np.cos(x[2])
    den = M + MPOLE * s * s
    ddx = (u + MPOLE * L * x[3] ** 2 * s - MPOLE * G * s * c) / den
    ddphi = (-c * (u + MPOLE * L * x[3] ** 2 * s) + (M + MPOLE) * G * s) / (L * den)
    return np.array([x[1], ddx, x[3], ddphi])

def rk4(x, u, dt):
    k1 = rhs(x, u)
    k2 = rhs(x + 0.5 * dt * k1, u)
    k3 = rhs(x + 0.5 * dt * k2, u)
    k4 = rhs(x + dt * k3, u)
    return x + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0

def linear_ab():
    A = np.array([[0.0, 1.0, 0.0, 0.0],
                  [0.0, 0.0, -MPOLE * G / M, 0.0],
                  [0.0, 0.0, 0.0, 1.0],
                  [0.0, 0.0, (M + MPOLE) * G / (L * M), 0.0]])
    B = np.array([0.0, 1.0 / M, 0.0, -1.0 / (L * M)])
    return A, B

QMAT = np.diag([1.0, 0.1, 10.0, 0.1])
RVAL = 1.0

def discretize(A, B, ts):
    """ZOH усечением ряда Тейлора 2-го порядка (расчетные формулы гл. 4)."""
    A2 = A @ A
    Ad = np.eye(4) + ts * A + 0.5 * ts * ts * A2
    Bd = ts * B + 0.5 * ts * ts * (A @ B)
    Qd = ts * QMAT + 0.5 * ts * ts * (A.T @ QMAT + QMAT @ A)
    Rd = ts * RVAL
    return Ad, Bd, Qd, Rd

def dare(Ad, Bd, Qd, Rd):
    """DARE итерациями по значению из P=0 (гл. 4); возвращает P и K."""
    P = np.zeros((4, 4))
    for _ in range(20000):
        v = Bd.T @ P                     # (4,)
        S = Rd + v @ Bd                  # скаляр
        K = (v @ Ad) / S                 # (4,)
        Pn = Qd + Ad.T @ P @ (Ad - np.outer(Bd, K))
        Pn = 0.5 * (Pn + Pn.T)   # симметризация: убить асимметричную моду плавающей точки
        if np.abs(Pn - P).max() < 1e-12 * max(1.0, np.abs(P).max()):
            P = Pn
            break
        P = Pn
    v = Bd.T @ P
    K = (v @ Ad) / (Rd + v @ Bd)
    return P, K

# ---------------- собственная двойственная активная QP Голдфарба–Иднани ----------------
def gauss_jordan_inv(A):
    n = A.shape[0]
    W = np.array(A, dtype=float)
    iv = np.eye(n)
    for k in range(n):
        p = k + int(np.argmax(np.abs(W[k:, k])))
        if abs(W[p, k]) < 1e-300:
            raise ValueError("вырожденная")
        if p != k:
            W[[k, p]] = W[[p, k]]
            iv[[k, p]] = iv[[p, k]]
        piv = W[k, k]
        W[k] /= piv
        iv[k] /= piv
        for i in range(n):
            if i == k:
                continue
            c = W[i, k]
            if c != 0.0:
                W[i] -= c * W[k]
                iv[i] -= c * iv[k]
    return iv

def gi_qp(H, g, C, d, tol=1e-10, max_iter=1000):
    """min 1/2 x'Hx + g'x при C x <= d; возвращает (x, n_active, ok)."""
    n = len(g)
    m = C.shape[0]
    Hinv = gauss_jordan_inv(H)
    x = -Hinv @ g
    act = []
    mult = []
    for _ in range(max_iter):
        viol = C @ x - d
        p, vp = -1, tol
        for i in range(m):
            if i in act:
                continue
            if viol[i] > vp:
                vp = viol[i]; p = i
        if p < 0:
            return x, len(act), True
        npr = C[p].copy()
        u_p = 0.0
        while True:
            z = Hinv @ npr
            r = np.zeros(0)
            if act:
                Aact = C[act, :]
                r = np.linalg.solve(Aact @ Hinv @ Aact.T, Aact @ (Hinv @ npr))
                z = z - Hinv @ (Aact.T @ r)
            if np.max(np.abs(z)) < 1e-13:
                if not act or np.min(mult) >= -1e-12:
                    return x, len(act), False        # недопустимо (несовместно)
                j = int(np.argmin(mult))
                t = mult[j] / r[j] if r[j] > 1e-16 else 0.0
                for jj in range(len(act)):
                    mult[jj] -= t * r[jj]
                u_p += t
                act.pop(j); mult.pop(j)
                continue
            nz = npr @ z
            if nz <= 1e-14:
                return x, len(act), False            # недостижимая граница
            t2 = vp / nz
            t1 = np.inf; jdrop = -1
            for j in range(len(act)):
                if r[j] > 1e-16:
                    tt = mult[j] / r[j]
                    if tt < t1:
                        t1 = tt; jdrop = j
            t = min(t1, t2)
            x = x - t * z
            for jj in range(len(act)):
                mult[jj] -= t * r[jj]
            u_p += t
            vp = vp - t * nz
            if t2 <= t1:
                act.append(p); mult.append(u_p)
                break
            act.pop(jdrop); mult.pop(jdrop)
    return x, len(act), False

# ---------------- конденсированная QP для одного шага MPC ----------------
def build_condensed(Ad, Bd, Qd, Rd, P, N):
    """H = T' Qbar T + Rbar; линейный член добавляется на каждом шаге из x0.
    Qbar содержит N+1 блоков состояния: Qd в началах периодов k=0..N-1 и
    терминальный вес P в x_N."""
    nx = 4
    T = np.zeros(((N + 1) * nx, N))
    Sfree = np.zeros(((N + 1) * nx, nx))
    T[0:nx, :] = 0.0
    Sfree[0:nx] = np.eye(nx)
    Ak = np.eye(nx)
    for k in range(1, N + 1):
        Ak = Ak @ Ad
        Sfree[k * nx:(k + 1) * nx] = Ak
        for j in range(k - 1):
            T[k * nx:(k + 1) * nx, j] = Ad @ T[(k - 1) * nx:k * nx, j]
        T[k * nx:(k + 1) * nx, k - 1] = Bd
    Qbar = np.zeros(((N + 1) * nx, (N + 1) * nx))
    for k in range(N):
        Qbar[k * nx:(k + 1) * nx, k * nx:(k + 1) * nx] = Qd
    Qbar[N * nx:, N * nx:] = P
    Rbar = Rd * np.eye(N)
    H = T.T @ Qbar @ T + Rbar
    return H, T, Sfree, Qbar, Rbar

def run(setting, phi0, terminal, outdir, tag=None):
    """Один замкнутый контур. terminal=True использует решение DARE P как
    терминальный вес; terminal=False — исследование без терминальной стоимости
    (неустойчивый объект). tag != None дополнительно пишет файлы траектории и сводки."""
    N, ts = setting
    T_END = 5.0
    nstep = int(round(T_END / ts))
    A, B = linear_ab()
    Ad, Bd, Qd, Rd = discretize(A, B, ts)
    P, Klqr = dare(Ad, Bd, Qd, Rd) if terminal else (np.zeros((4, 4)), None)
    # флаг устойчивости: расчетный критерий гл. 4 rho(Ad - Bd K) < 1 для
    # расчета с терминальным P; для исследования без терминального веса флаг —
    # измеренное состояние в t_end (все прогоны расходятся — это и есть результат)
    if terminal:
        rho = float(np.max(np.abs(np.linalg.eigvals(Ad - np.outer(Bd, Klqr)))))
        stable = rho < 1.0
    else:
        rho = float("nan")
        stable = False   # переоценивается после цикла по конечному состоянию
    H, T, Sfree, Qbar, Rbar = build_condensed(Ad, Bd, Qd, Rd, P, N)
    C = np.vstack([np.eye(N), -np.eye(N)])
    d = np.full(2 * N, USAT)
    xs = np.empty((nstep + 1, 4))
    us_hist = np.empty(nstep)
    act_steps = 0
    solve_t = np.empty(nstep)
    status = []
    dev_lqr = 0.0
    x = np.array((0.0, 0.0, phi0, 0.0), float)
    xs[0] = x
    for k in range(nstep):
        g = T.T @ Qbar @ (Sfree @ x)
        t0 = time.perf_counter()
        u, nact, ok = gi_qp(H, g, C, d)
        solve_t[k] = time.perf_counter() - t0
        status.append("solved" if ok else "failed")
        if not ok:
            raise RuntimeError(f"QP не сошлась на шаге {k}")
        if terminal:
            # согласие с LQR: при терминальном P и неактивных ограничениях конденсированная
            # QP воспроизводит управление LQR гл. 4 В ТОМ ЖЕ СОСТОЯНИИ (измеренном)
            ulqr = float(-(Klqr @ x))
            if abs(ulqr) < USAT - 1e-9:
                dev_lqr = max(dev_lqr, abs(u[0] - ulqr))
        u1 = min(max(u[0], -USAT), USAT)   # защитная отсечка (QP соблюдает границу)
        if abs(abs(u[0]) - USAT) < 1e-9:
            act_steps += 1
        us_hist[k] = u1
        x = rk4(x, u1, ts)
        xs[k + 1] = x
    j_cl = float(sum(ts * (QMAT[0, 0] * xs[k, 0] ** 2 + QMAT[1, 1] * xs[k, 1] ** 2
                           + QMAT[2, 2] * xs[k, 2] ** 2 + QMAT[3, 3] * xs[k, 3] ** 2
                           + RVAL * us_hist[k] ** 2) for k in range(nstep)))
    stab = float(np.max(np.abs(xs[-10:])))
    if not terminal:
        stable = bool(abs(xs[nstep, 2]) < 1e-3 and abs(xs[nstep, 0]) < 1e-2)
    # времена решения по шагам + статус решателя (сливает sec6_3_timing)
    tname = tag if tag else f"{N}_{ts}_{'term' if terminal else 'noterm'}_python"
    with open(os.path.join(outdir, f"step_times_cartpole_{tname}.csv"), "w") as f:
        f.write("step,solve_time_s,status\n")
        for k in range(nstep):
            f.write("%d,%.9e,%s\n" % (k + 1, solve_t[k], status[k]))
    if tag is None:
        return dict(N=N, ts=ts, phi0=phi0, terminal=terminal, J=j_cl,
                    maxu=float(np.max(np.abs(us_hist))), active=act_steps,
                    stable=stable, margin=stab, dev=dev_lqr,
                    solve_med=float(np.median(solve_t[1:])))
    s2 = {"python": "", "constr_python": "_constr"}.get(tag, f"_{tag}")
    with open(os.path.join(outdir, f"traj_mpc{s2}_python.csv"), "w") as f:
        f.write("time,x,dotx,phi,dotphi,u\n")
        for k in range(nstep):
            f.write("%.12e,%.12e,%.12e,%.12e,%.12e,%.12e\n"
                    % (k * ts, xs[k, 0], xs[k, 1], xs[k, 2], xs[k, 3], us_hist[k]))
        f.write("%.12e,%.12e,%.12e,%.12e,%.12e,%.12e\n"
                % (T_END, xs[nstep, 0], xs[nstep, 1], xs[nstep, 2], xs[nstep, 3], us_hist[-1]))
    with open(os.path.join(outdir, f"summary_mpc{s2}.json"), "w") as f:
        f.write("{\n")
        f.write('  "setting": "N=%d Ts=%g phi0=%g terminal=%s", "Q": "diag(1,0.1,10,0.1)", "R": 1,\n'
                % (N, ts, phi0, terminal))
        f.write('  "solver": "own Goldfarb-Idnani dual active-set QP (condensed)",\n')
        f.write('  "J_closed_loop": %.12f,\n' % j_cl)
        f.write('  "max_abs_u": %.12f,\n' % float(np.max(np.abs(us_hist))))
        f.write('  "active_bound_steps": %d,\n' % act_steps)
        f.write('  "rho_Ad_BdK": %.12f, "stability_margin_last10": %.3e, "stable": %s,\n'
                % (rho, stab, "true" if stable else "false"))
        f.write('  "max_dev_from_LQR_inactive_steps": %.3e,\n' % dev_lqr)
        f.write('  "solve_median_s": %.6e, "solve_max_s": %.6e\n'
                % (float(np.median(solve_t[1:])), float(np.max(solve_t[1:]))))
        f.write("}\n")
    print("N=%d Ts=%g phi0=%g term=%s: J=%.9f max|u|=%.4f active=%d stable=%s devLQR=%.2e solve_med=%.2es"
          % (N, ts, phi0, terminal, j_cl, np.max(np.abs(us_hist)), act_steps,
             stable, dev_lqr, float(np.median(solve_t[1:]))))
    return dict(N=N, ts=ts, phi0=phi0, terminal=terminal, J=j_cl,
                maxu=float(np.max(np.abs(us_hist))), active=act_steps,
                stable=stable, margin=stab, dev=dev_lqr, rho=rho,
                solve_med=float(np.median(solve_t[1:])))

if __name__ == "__main__":
    outdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
    os.makedirs(outdir, exist_ok=True)
    SETTINGS = [(20, 0.01), (5, 0.01), (10, 0.01), (40, 0.01), (10, 0.02), (20, 0.02)]
    # (a) базовый эталон: расчет с терминальным P из phi0 = 0.2 (задача handoff)
    run((20, 0.01), 0.2, True, outdir, "python")
    # (b) демонстрация ограничения: phi0 = 0.5 делает границу активной (идет по ней)
    run((20, 0.01), 0.5, True, outdir, "constr_python")
    # (c) исследование настроек С терминальным P при phi0 = 0.2: замкнутый контур
    # не зависит от горизонта (J одинаково для всех N при фиксированном Ts) — измеренная таблица
    rows = [run(s, 0.2, True, outdir) for s in SETTINGS]
    with open(os.path.join(outdir, "summary_settings_study.json"), "w") as f:
        f.write("{\n  \"design\": \"терминальный P = решение DARE, phi0 = 0.2\",\n")
        f.write('  "runs": [\n')
        for i, r in enumerate(rows):
            f.write('    {"N": %d, "Ts": %g, "J": %.12f, "max_abs_u": %.12f, '
                    '"active_bound_steps": %d, "dev_from_LQR": %.3e}%s\n'
                    % (r["N"], r["ts"], r["J"], r["maxu"], r["active"], r["dev"],
                       "," if i < len(rows) - 1 else ""))
        f.write("  ]\n}\n")
    # (d) исследование горизонта БЕЗ терминального веса при phi0 = 0.5: классический
    # аргумент Мейна и др. — на этом неустойчивом объекте ЛЮБОЙ горизонт расходится
    rows = [run(s, 0.5, False, outdir) for s in [(2, 0.01), (5, 0.01), (10, 0.01),
                                         (20, 0.01), (40, 0.01), (10, 0.02), (20, 0.02)]]
    with open(os.path.join(outdir, "summary_horizon_study.json"), "w") as f:
        f.write("{\n  \"design\": \"БЕЗ терминального веса, phi0 = 0.5 (неустойчивый объект)\",\n")
        f.write('  "runs": [\n')
        for i, r in enumerate(rows):
            f.write('    {"N": %d, "Ts": %g, "J_over_5s": %.6f, "max_abs_u": %.6f, '
                    '"active_bound_steps": %d, "stable": %s}%s\n'
                    % (r["N"], r["ts"], r["J"], r["maxu"], r["active"],
                       "true" if r["stable"] else "false",
                       "," if i < len(rows) - 1 else ""))
        f.write("  ]\n}\n")
    print("исследование горизонта без терминального веса: все флаги устойчивости =",
          [r["stable"] for r in rows])
    # (e) независимое высокоточное воспроизведение примененного базового управления (SPEC 6)
    import csv
    with open(os.path.join(outdir, "traj_mpc_python.csv")) as f:
        rws = list(csv.reader(f))[1:]
    ts = 0.01
    nstep = len(rws) - 1
    us_hist = np.array([float(r[5]) for r in rws])
    x0 = np.array([float(v) for v in rws[0][:4]])
    def fr(t, y):
        u = us_hist[min(int(t / ts), nstep - 1)]
        return rhs(y, u)
    sol = solve_ivp(fr, (0.0, nstep * ts), x0, method="DOP853", rtol=1e-10, atol=1e-12,
                    dense_output=True, t_eval=np.arange(0.0, nstep * ts + 1e-9, 0.005))
    with open(os.path.join(outdir, "replay_continuous_python.csv"), "w") as f:
        f.write("time,x,dotx,phi,dotphi\n")
        for i in range(len(sol.t)):
            f.write("%.12e,%.12e,%.12e,%.12e,%.12e\n"
                    % (sol.t[i], sol.y[0, i], sol.y[1, i], sol.y[2, i], sol.y[3, i]))
    print("replay_continuous_python.csv записан")
