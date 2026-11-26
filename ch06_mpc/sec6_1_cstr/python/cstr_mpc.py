# Нелинейное MPC реактора CSTR с двумя состояниями (SPEC ch6 1): бегущий горизонт,
# одинарная пристрелка, Ts = 0.1 с, N = 10, квадратичный функционал слежения,
# коробочное управление u in [-0.4, 0.4], потолок температуры T <= 1.35 в узлах горизонта.
# Каждый шаг решает ОДНУ задачу НЛП методом scipy SLSQP со сдвинутым (теплым)
# приближением; первое управление применяется на один период, затем состояние
# измеряется заново.
# Базовый сценарий: x0 = (0.9, 1.0) -> равновесие (0.7, 1.15), 100 шагов.
# Второй сценарий (уточнение SPEC 1): N = 3, Q = diag(500, 1) — близорукий
# агрессивный пуск, чья оптимальная траектория ИДЕТ по потолку T = 1.35.
# Объект и прогноз используют одну номинальную модель (RK4, 4 подшага/период):
# контур номинален; воспроизведение по блочной модели Engee (гл. 6) дает независимую проверку.
import os
import time
import numpy as np
from scipy.optimize import minimize
from scipy.integrate import solve_ivp

# ---------------- модель (гл. 3 сек. 3_3 / гл. 5 сек. 5_2, безразмерная) ----------------
def rhs(x, u):
    c, T = x
    r = 3.0 / 7.0 * c * np.exp(3.0 * (1.0 / 1.15 - 1.0 / T))
    return np.array([1.0 - c - r, 1.0 - T + 0.5 * r + u])

def rk4(x, u, dt, nsub=4):
    h = dt / nsub
    for _ in range(nsub):
        k1 = rhs(x, u)
        k2 = rhs(x + 0.5 * h * k1, u)
        k3 = rhs(x + 0.5 * h * k2, u)
        k4 = rhs(x + h * k3, u)
        x = x + h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
    return x

# ---------------- константы (SPEC ch6 1, единый источник истины) ----------------
TS = 0.1            # период управления, с
NSUB = 4            # подшагов RK4 на период управления
USAT = 0.4          # |u| <= USAT
TMAX = 1.35         # температурный потолок
XB = np.array([0.7, 1.15])   # цель (неуправляемое равновесие)
T_END = 10.0        # длина замкнутого контура, с
SOLVER_FTOL = 1e-9  # допуск оптимальности SLSQP
SOLVER_MAXIT = 100  # бюджет итераций на шаг

def rollout(x0, us, N):
    xs = np.empty((N + 1, 2))
    xs[0] = x0
    for k in range(N):
        xs[k + 1] = rk4(xs[k], us[k], TS, NSUB)
    return xs

def mpc_step(x0, us_guess, N, qw):
    """Одна задача НЛП бегущего горизонта: переменные = N будущих управлений.
    Детерминированный мультистарт (SPEC ch6 0): сдвинутое предыдущее решение И
    прогноз полного нагрева; берется меньший функционал. Близорукие задачи
    мультимодальны (гребень воспламенения разделяет спокойный и агрессивный
    оптимумы), поэтому одиночный старт зависит от платформы — мультистарт делает
    замкнутый контур воспроизводимым между решателями."""
    def cost(us):
        xs = rollout(x0, us, N)
        return TS * sum(qw @ (xs[k] - XB) ** 2 + 0.05 * us[k] ** 2 for k in range(N))
    def cons_T(us):
        return TMAX - rollout(x0, us, N)[1:, 1]   # >= 0 в N узлах
    best = None
    for us0 in (np.asarray(us_guess, float), np.full(N, USAT)):
        res = minimize(cost, us0, method="SLSQP",
                       bounds=[(-USAT, USAT)] * N,
                       constraints=[{"type": "ineq", "fun": cons_T}],
                       options={"ftol": SOLVER_FTOL, "maxiter": SOLVER_MAXIT})
        if best is None or res.fun < best.fun:
            best = res
    return best

def run_scenario(tag, N, qw, x0, outdir):
    """tag задает имена файлов handoff: 'python' -> traj_mpc_python.csv +
    summary_mpc.json; '2_python' -> traj_mpc2_python.csv + summary_mpc2.json."""
    nstep = int(round(T_END / TS))
    xs = np.empty((nstep + 1, 2))
    us_hist = np.empty(nstep)
    iters = np.empty(nstep, dtype=int)
    solve_t = np.empty(nstep)
    status = []
    us = np.zeros(N)
    x = np.array(x0, float)
    xs[0] = x
    for k in range(nstep):
        t0 = time.perf_counter()
        res = mpc_step(x, us, N, qw)
        solve_t[k] = time.perf_counter() - t0
        status.append(str(res.message))
        iters[k] = res.nit
        us = np.r_[res.x[1:], res.x[-1]]          # теплый старт: сдвиг на один
        us_hist[k] = res.x[0]
        x = rk4(x, us_hist[k], TS, NSUB)          # объект = прогноз (номинальный)
        xs[k + 1] = x
    j_cl = TS * sum(qw @ (xs[k] - XB) ** 2 + 0.05 * us_hist[k] ** 2
                    for k in range(nstep))
    act_t = int(np.sum(np.abs(xs[:, 1] - TMAX) < 1e-6))
    act_u = int(np.sum(np.abs(np.abs(us_hist) - USAT) < 1e-7))
    stab = float(np.max(np.abs(xs[nstep - 9:] - XB)))
    checksum = float(np.sum(xs) + np.sum(us_hist))
    # независимое высокоточное воспроизведение примененного управления (эталон SPEC 6)
    def f(t, y):
        u = us_hist[min(int(t / TS), nstep - 1)]
        return rhs(y, u)
    sol = solve_ivp(f, (0.0, T_END), np.array(x0, float), method="DOP853",
                    rtol=1e-10, atol=1e-12, dense_output=True,
                    t_eval=np.arange(0.0, T_END + 1e-9, 0.01))
    s2 = "" if tag == "python" else "2"
    # времена решения по шагам + статус решателя (сливает sec6_3_timing)
    with open(os.path.join(outdir, f"step_times_cstr_{tag}.csv"), "w") as f:
        f.write("step,solve_time_s,status\n")
        for k in range(nstep):
            f.write("%d,%.9e,%s\n" % (k + 1, solve_t[k], status[k]))
    with open(os.path.join(outdir, f"replay_continuous{s2}_python.csv"), "w") as f:
        f.write("time,c,T\n")
        for i in range(len(sol.t)):
            f.write("%.12e,%.12e,%.12e\n" % (sol.t[i], sol.y[0, i], sol.y[1, i]))
    # эталонная траектория на сетке управления (состояние в НАЧАЛЕ шага, примененное u)
    with open(os.path.join(outdir, f"traj_mpc{s2}_python.csv"), "w") as f:
        f.write("time,c,T,u\n")
        for k in range(nstep):
            f.write("%.12e,%.12e,%.12e,%.12e\n" % (k * TS, xs[k, 0], xs[k, 1], us_hist[k]))
        f.write("%.12e,%.12e,%.12e,%.12e\n" % (T_END, xs[nstep, 0], xs[nstep, 1], us_hist[-1]))
    # сводка JSON (пишется вручную, без внешних зависимостей)
    with open(os.path.join(outdir, f"summary_mpc{s2}.json"), "w") as f:
        f.write("{\n")
        f.write('  "scenario": "%s", "N": %d, "Ts": %g, "Q": [%g, %g], "R": 0.05,\n'
                % (tag, N, TS, qw[0], qw[1]))
        f.write('  "solver": "scipy SLSQP ftol %g maxiter %d",\n' % (SOLVER_FTOL, SOLVER_MAXIT))
        f.write('  "iters_mean": %.2f, "iters_max": %d,\n' % (iters.mean(), iters.max()))
        f.write('  "iters_warm_first10": [%s],\n' % ", ".join(str(i) for i in iters[:10]))
        f.write('  "J_closed_loop": %.12f,\n' % j_cl)
        f.write('  "T_peak": %.12f,\n' % float(np.max(xs[:, 1])))
        f.write('  "active_T_steps": %d,\n' % act_t)
        f.write('  "active_u_steps": %d,\n' % act_u)
        f.write('  "stability_margin": %.3e, "stable": %s,\n' % (stab, "true" if stab < 1e-3 else "false"))
        f.write('  "solve_median_s": %.6e, "solve_max_s": %.6e,\n'
                % (float(np.median(solve_t[1:])), float(np.max(solve_t[1:]))))
        f.write('  "z_sum": %.12f\n' % checksum)
        f.write("}\n")
    print("%s: N=%d Q=(%g,%g) J=%.12f Tpeak=%.6f activeT=%d activeU=%d iters(m)=%.1f stable=%s"
          % (tag, N, qw[0], qw[1], j_cl, float(np.max(xs[:, 1])), act_t, act_u,
             iters.mean(), stab < 1e-3))
    return xs, us_hist

if __name__ == "__main__":
    outdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
    os.makedirs(outdir, exist_ok=True)
    run_scenario("python", 10, np.array([1.0, 1.0]), (0.9, 1.0), outdir)      # базовый сценарий
    run_scenario("2_python", 3, np.array([500.0, 1.0]), (0.9, 1.0), outdir)   # движение по потолку
