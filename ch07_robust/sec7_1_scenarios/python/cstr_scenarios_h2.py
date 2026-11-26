# Сценарная оптимизация CSTR с неопределенной кинетикой (гл. 7 сек. 7.1, слой A).
#
# Объект: безразмерный реактор гл. 3/5/6 с аррениусовым членом
# r = k0 * c * exp(dH * (1/1.15 - 1/T)); неопределенность — пара (k0, dH) в коробке
# [0.35, 0.50] x [2.80, 3.20] вокруг номинальной (3/7, 3). Задача перехода — задача
# гл. 6: (0.9, 1.0) -> (0.7, 1.15), u in [-0.4, 0.4], потолок T <= 1.35.
#
# Слой A (этот файл): одноразовое робастное разомкнутое проектирование. Программа
# управления — M = 20 кусочно-постоянных участков на Ts = 0.1 с (tf = 2 с). K = 32
# сценариев разыгрываются детерминированно (Halton по базам 2/3 в коробке, сценарий 0 =
# номинал). Робастная программа — эпиграфная форма задачи наихудшего случая
#     min_{u, t} t   при   J_k(u) - t <= 0 (k = 0..K-1),
#                           T_k(t_j) <= 1.35 в M узлах периодов для каждого сценария,
# где J_k — квадратичный критерий слежения гл. 6 на прогонке с одинарной пристрелкой RK4
# (4 подшага на период). Решается scipy SLSQP (производственный путь, как в гл. 6 сек. 6.1).
# Базовые линии: 32 сценарные задачи, решаемые по отдельности, и дизайн только по номиналу
# (решение только на сценарии 0), оцененный на всем ансамбле.
# Валидация: свежая выборка Halton из 512 точек (k0, dH) оценивает оба дизайна
# (наихудший J, число нарушений). Сама гарантия сценарного подхода теоретическая
# (Калафиоре-Кампи / Кампи-Гаратти); Монте-Карло лишь иллюстрирует ее эмпирически.
#
# Выходы (results/): scenarios_32.csv, u_robust.csv, u_nominal_design.csv,
# traj_robust_<k>.csv (все сценарии под робастной программой),
# summary_scenarios.json, mc_violations.json, replay_continuous_python.csv.
# --bench: параллельный ансамбль из K отдельных сценарных НЛП, воркеры 1/2/4/8,
# медиана из 3, инвариантность контрольной суммы -> speedup_71_python.csv (конвенция главы).
# Копия для Host-2 (Intel Core Ultra 9 275HX, 8 P-ядер + 16 E-ядер = 24 логических; сетка воркеров 1..24). Протокол в остальном идентичен бенчмарку host-1.
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize

TS = 0.1
NSUB = 4
M = 20
USAT = 0.4
TMAX = 1.35
XB = (0.7, 1.15)
QW = (1.0, 1.0)
RW = 0.05
K = 32
MC = 512
X0 = (0.9, 1.0)

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")


def rhs(x, u, k0, dH):
    c, T = x
    r = k0 * c * np.exp(dH * (1.0 / 1.15 - 1.0 / T))
    return np.array([1.0 - c - r, 1.0 - T + 0.5 * r + u])


def rollout(u, k0, dH):
    """Состояния в M+1 узлах периодов из X0 (одинарная пристрелка, RK4/NSUB)."""
    x = np.array(X0, float)
    h = TS / NSUB
    st = np.empty((M + 1, 2))
    st[0] = x
    for j in range(M):
        for _ in range(NSUB):
            k1 = rhs(x, u[j], k0, dH)
            k2 = rhs(x + 0.5 * h * k1, u[j], k0, dH)
            k3 = rhs(x + 0.5 * h * k2, u[j], k0, dH)
            k4 = rhs(x + h * k3, u[j], k0, dH)
            x = x + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        st[j + 1] = x
    return st


def cost_of(u, k0, dH):
    st = rollout(u, k0, dH)
    return TS * sum(QW[0] * (st[j, 0] - XB[0]) ** 2 + QW[1] * (st[j, 1] - XB[1]) ** 2
                    + RW * u[j] ** 2 for j in range(M))


def halton(n, base):
    """Собственная детерминированная радикально-обратная последовательность (конвенция гл. 5/6)."""
    out = np.zeros(n)
    for i in range(n):
        f, r, k = 1.0, 0.0, i + 1
        while k > 0:
            f /= base
            r += f * (k % base)
            k //= base
        out[i] = r
    return out


def make_scenarios():
    h2 = halton(K, 2)
    h3 = halton(K, 3)
    k0 = 0.35 + 0.15 * h2
    dH = 2.8 + 0.4 * h3
    k0[0] = 3.0 / 7.0
    dH[0] = 3.0
    return np.column_stack([k0, dH])


def solve_individual(k0, dH, u_start):
    cons = [{"type": "ineq", "fun": lambda u: USAT - u},
            {"type": "ineq", "fun": lambda u: u + USAT}]
    res = minimize(lambda u: cost_of(u, k0, dH), u_start, method="SLSQP",
                   bounds=[(-USAT, USAT)] * M, constraints=cons,
                   options={"maxiter": 200, "ftol": 1e-9})
    return res


def solve_robust(S, u_start):
    """Эпиграфная программа: переменные z = [u_0..u_{M-1}, t]."""
    def obj(z):
        return z[-1]

    def con(z):
        u, t = z[:-1], z[-1]
        out = np.empty(K + K * M)
        for k, (k0, dH) in enumerate(S):
            st = rollout(u, k0, dH)
            J = TS * sum(QW[0] * (st[j, 0] - XB[0]) ** 2 + QW[1] * (st[j, 1] - XB[1]) ** 2
                         + RW * u[j] ** 2 for j in range(M))
            out[k] = t - J
            out[K + k * M:K + (k + 1) * M] = TMAX - st[1:M + 1, 1]
        return out

    z0 = np.r_[u_start, cost_of(u_start, *S[0])]
    res = minimize(obj, z0, method="SLSQP",
                   bounds=[(-USAT, USAT)] * M + [(0.0, 2.0)],
                   constraints=[{"type": "ineq", "fun": con}],
                   options={"maxiter": 300, "ftol": 1e-9})
    return res


def score_design(u, S):
    """Наихудший/средний J, пиковая T и число нарушений на ансамбле."""
    Js = np.empty(len(S))
    viol = 0
    Tmax = 0.0
    for k, (k0, dH) in enumerate(S):
        st = rollout(u, k0, dH)
        Js[k] = TS * sum(QW[0] * (st[j, 0] - XB[0]) ** 2 + QW[1] * (st[j, 1] - XB[1]) ** 2
                         + RW * u[j] ** 2 for j in range(M))
        Tmax = max(Tmax, st[:, 1].max())
        if st[:, 1].max() > TMAX + 1e-9:
            viol += 1
    return dict(J_worst=float(Js.max()), J_mean=float(Js.mean()),
                T_peak=float(Tmax), violations=int(viol))


def _bench_one(args):
    k, k0, dH, u0 = args
    r = solve_individual(k0, dH, u0)
    return r.fun


def bench_ensemble(S):
    """32 независимые сценарные НЛП; конвенция ускорения главы."""
    starts = np.zeros((K, M))
    tasks = [(k, S[k, 0], S[k, 1], starts[k]) for k in range(K)]
    rows = ["workers,median_s,checksum"]
    ref_sum = None
    for workers in (1, 2, 4, 8, 12, 16, 20, 24):
        times = []
        chk = None
        for _ in range(3):
            t0 = time.perf_counter()
            if workers == 1:
                Js = [_bench_one(t) for t in tasks]
            else:
                with Pool(workers) as p:
                    Js = p.map(_bench_one, tasks)
            times.append(time.perf_counter() - t0)
            chk = "%.10f" % sum(Js)
        if ref_sum is None:
            ref_sum = chk
        assert chk == ref_sum, "checksum changed with worker count"
        med = sorted(times)[1]
        rows.append(f"{workers},{med:.3f},{chk}")
        print(f"  workers={workers}: median {med:.2f} s checksum {chk}")
    return rows


def main():
    os.makedirs(RES, exist_ok=True)
    if "--bench" in sys.argv:
        S = make_scenarios()
        rows = bench_ensemble(S)
        with open(os.path.join(RES, "speedup_71_python_h2.csv"), "w") as f:
            f.write("\n".join(rows) + "\n")
        return

    t_start = time.perf_counter()
    S = make_scenarios()
    np.savetxt(os.path.join(RES, "scenarios_32_h2.csv"), S, delimiter=",",
               header="k0,dH", comments="", fmt="%.12e")

    # (a) индивидуальные сценарные дизайны (последовательная цепочка с теплым стартом)
    Js_ind = np.empty(K)
    u_chain = np.zeros(M)
    for k in range(K):
        r = solve_individual(S[k, 0], S[k, 1], u_chain)
        Js_ind[k] = r.fun
        u_chain = r.x.copy()
    print("индивидуальные дизайны: J_worst %.6f J_mean %.6f" % (Js_ind.max(), Js_ind.mean()))

    # (b) дизайн только по номиналу (только сценарий 0), затем оцененный на всем ансамбле
    r_nom = solve_individual(S[0, 0], S[0, 1], np.zeros(M))
    u_nom = r_nom.x.copy()
    sc_nom = score_design(u_nom, S)
    print("дизайн только по номиналу на всем ансамбле:", sc_nom)

    # (c) робастный дизайн (эпиграф) — детерминированный протокол двух стартов (гл. 6):
    # программа невыпукла, поэтому решаются оба старта и сохраняется МЕНЬШИЙ наихудший случай
    best = None
    for u_start in (np.zeros(M), np.full(M, USAT)):
        r = solve_robust(S, u_start)
        cand = r.x[:-1]
        sc = score_design(cand, S)
        print("робастный старт", "zeros" if not u_start.any() else "+USAT",
              "-> J_worst %.6f статус %d" % (sc["J_worst"], r.status))
        if best is None or sc["J_worst"] < best[1]["J_worst"]:
            best = (cand, sc)
    u_rob, sc_rob = best
    slack = TMAX - max(rollout(u_rob, *S[k])[1:M + 1, 1].max() for k in range(K))
    print("робастный дизайн:", sc_rob, "зазор до потолка %.4f" % slack)

    np.savetxt(os.path.join(RES, "u_robust_h2.csv"), u_rob, delimiter=",", fmt="%.12e")
    np.savetxt(os.path.join(RES, "u_nominal_design_h2.csv"), u_nom, delimiter=",", fmt="%.12e")
    for k in range(K):
        st = rollout(u_rob, S[k, 0], S[k, 1])
        with open(os.path.join(RES, f"traj_robust_{k}_h2.csv"), "w") as f:
            f.write("time,c,T\n")
            for j in range(M + 1):
                f.write("%.12e,%.12e,%.12e\n" % (j * TS, st[j, 0], st[j, 1]))

    # высокоточное непрерывное воспроизведение робастной программы (эталон блочной модели Engee);
    # поправка 17.11.2026: первая версия растягивала программу в NSUB раз
    # (np.repeat(u_rob, NSUB) с шагом TS/NSUB); исправленное воспроизведение держит u_rob[j]
    # на [j*TS, (j+1)*TS), как и развёртка RK4
    def f(t, x):
        j = min(int(t / TS), M - 1)
        return rhs(x, u_rob[j], S[0, 0], S[0, 1])
    sol = solve_ivp(f, [0, M * TS], X0, method="DOP853", rtol=1e-10, atol=1e-12,
                    dense_output=True, max_step=TS / NSUB)
    tt = np.linspace(0, M * TS, 401)
    xx = sol.sol(tt)
    with open(os.path.join(RES, "replay_continuous_python_h2.csv"), "w") as fo:
        fo.write("time,c,T\n")
        for i in range(len(tt)):
            fo.write("%.12e,%.12e,%.12e\n" % (tt[i], xx[0, i], xx[1, i]))

    # (d) свежее Монте-Карло из 512 выборок обоих дизайнов
    h2 = halton(MC + K, 2)[K:]     # 1-базные индексы 33..544, идентичные на всех платформах
    h3 = halton(MC + K, 3)[K:]
    Smc = np.column_stack([0.35 + 0.15 * h2, 2.8 + 0.4 * h3])
    mc_nom = score_design(u_nom, Smc)
    mc_rob = score_design(u_rob, Smc)
    print("MC-512 только номинал:", mc_nom)
    print("MC-512 робастный:      ", mc_rob)

    # ансамблевая ссылка индивидуальных дизайнов для таблицы
    sc_ind = score_design(u_chain, S)  # цепное решение верно только для своего сценария
    Js_ind_max = float(Js_ind.max())
    Js_ind_mean = float(Js_ind.mean())

    summary = {
        "section": "sec7_1_scenarios слой A (робастный разомкнутый дизайн)",
        "platform": "python",
        "solver": "scipy SLSQP ftol 1e-9 maxiter 300",
        "M": M, "Ts": TS, "K": K, "box": [0.35, 0.50, 2.80, 3.20],
        "J_individual_worst": Js_ind_max,
        "J_individual_mean": Js_ind_mean,
        "nominal_design_ensemble": sc_nom,
        "robust_ensemble": sc_rob,
        "robust_ceiling_slack": float(slack),
        "protocol": "два старта (нули, +USAT), сохраняется меньший наихудший случай",
        "mc512_nominal": mc_nom, "mc512_robust": mc_rob,
        "J_robust": float(TS * sum(QW[0] * (rollout(u_rob, *S[0])[j, 0] - XB[0]) ** 2
                                   + QW[1] * (rollout(u_rob, *S[0])[j, 1] - XB[1]) ** 2
                                   + RW * u_rob[j] ** 2 for j in range(M))),
        "checksum_robust": "%.12f" % float(np.sum(u_rob)),
        "wall_s": time.perf_counter() - t_start,
    }
    with open(os.path.join(RES, "summary_scenarios_h2.json"), "w") as f:
        json.dump(summary, f, indent=1)
    with open(os.path.join(RES, "mc_violations_h2.json"), "w") as f:
        json.dump({"mc_draws": MC, "nominal": mc_nom, "robust": mc_rob}, f, indent=1)
    print("J=%.6f z_sum=%.12f" % (summary["J_robust"], float(np.sum(u_rob))))
    print("готово за %.1f с" % summary["wall_s"])


if __name__ == "__main__":
    main()
