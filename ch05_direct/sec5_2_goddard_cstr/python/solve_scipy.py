"""Производственные решения scipy (гибридный протокол, _work/ch05/SPEC.md 0).

Решает трапецеидальные НЛП через scipy.optimize.minimize (SLSQP, аналитические
якобианы из goddard_cstr.py): CSTR с T <= 1.35 на ПРОИЗВОДСТВЕННОМ размере
N=120 и задачу Годдара q <= q_max (свободное tf) с перекрестной проверкой без
ограничения на УМЕНЬШЕННОМ размере N=80.

Зафиксированное ограничение: плотная подзадача SLSQP стоимости O(n^3) делает
НЛП Годдара непрактичным на производственном N=400 (запуск N=400 со свободным
tf был прерван после >45 мин без сходимости; даже N=80 требует ~140 итераций /
~46 с), поэтому перекрестная проверка scipy для Годдара выполняется при N=80
и сравнивается с Ipopt НА ТОМ ЖЕ N (julia/solve_ipopt.jl 80). Производственные
решения N=400 — за Ipopt (julia/solve_ipopt.jl). Пишет results/scipy_*.csv и
summary_scipy.json.

Честное замечание: SLSQP не возвращает множители Лагранжа, поэтому CSV-файлы
множителей (q <= q_max, T <= 1.35) дает только ветка Ipopt.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import goddard_cstr as G

H_SHOOT = 1.0128369183192143  # съемочный эталон h(tf*) из гл. 2
N_GODDARD_SCIPY = 80          # уменьшенный размер (см. докстринг модуля)


def solve_slsqp(P, name, maxiter=500):
    z0 = P["z0"]()
    cons = [{"type": "eq", "fun": P["gE"], "jac": P["gE_jac"]}]
    if P["mI"]:
        cons.append({"type": "ineq", "fun": P["gI"], "jac": P["gI_jac"]})
    t0 = time.perf_counter()
    r = minimize(P["f_val"], z0, jac=P["f_grad"], constraints=cons,
                 bounds=P.get("bounds"), method="SLSQP",
                 options={"maxiter": maxiter, "ftol": 1e-9})
    dt = time.perf_counter() - t0
    z = r.x
    viol = float(np.abs(P["gE"](z)).max()) if P["mE"] else 0.0
    iviol = max(0.0, float((-P["gI"](z)).max())) if P["mI"] else 0.0
    J = P["f_val"](z)
    msg = r.message.decode() if isinstance(r.message, bytes) else r.message
    print(f"{name}: J={J:.12f} nit={r.nit} ok={bool(r.success)} viol={viol:.2e} "
          f"iviol={iviol:.2e} seconds={dt:.3f} ({msg})")
    return z, J, r.nit, bool(r.success), viol, iviol, dt


def save_goddard(P, z, path):
    N = P["N"]
    nx1 = N + 1
    xs = z[:3 * nx1].reshape(nx1, 3)
    Ts = z[3 * nx1:3 * nx1 + N]
    tf = z[-1]
    tk = np.linspace(0.0, tf, nx1)
    q = 0.155 * xs[:, 1] ** 2 * np.exp(-500.0 * (xs[:, 0] - 1.0))
    rows = [(tk[k], xs[k, 0], xs[k, 1], xs[k, 2], Ts[k] if k < N else Ts[-1], q[k])
            for k in range(nx1)]
    arr = np.array(rows)
    np.savetxt(path, arr, delimiter=",", header="time,h,v,m,T,q",
               comments="", fmt="%.12e")
    return arr


def save_cstr(z, path):
    N = (len(z) - 2) // 3
    dt = G.TF_CSTR / N
    xs = z[:2 * (N + 1)].reshape(N + 1, 2)
    us = z[2 * (N + 1):]
    rows = [(k * dt, xs[k, 0], xs[k, 1], us[k]) for k in range(N)]
    rows.append((G.TF_CSTR, xs[N, 0], xs[N, 1], us[N - 1]))
    arr = np.array(rows)
    np.savetxt(path, arr, delimiter=",", header="time,c,T,u", comments="", fmt="%.12e")
    return arr


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=os.path.join(here, "..", "results"))
    args = ap.parse_args()
    os.makedirs(args.output, exist_ok=True)
    out = {}

    # производственный размер: CSTR N=120 (tf = 4 фиксировано), T <= 1.35
    Pc = G.build_cstr(120)
    zc, Jc, nitc, okc, violc, iviolc, dtc = solve_slsqp(Pc, "scipy cstr N=120")
    arrc = save_cstr(zc, os.path.join(args.output, "scipy_cstr.csv"))
    out["cstr"] = {
        "N": 120, "J": Jc, "nit": int(nitc), "ok": okc, "viol": violc,
        "iviol": iviolc, "z_sum": float(np.sum(zc)),
        "T_max": float(arrc[:, 2].max()), "seconds": dtc}

    # уменьшенный размер (зафиксирован): Годдар N=80 с q <= q_max, свободное tf
    Pg = G.build_goddard(N_GODDARD_SCIPY)
    zg, Jg, nitg, okg, violg, iviog, dtg = solve_slsqp(
        Pg, f"scipy goddard constrained N={N_GODDARD_SCIPY}")
    arrg = save_goddard(Pg, zg, os.path.join(args.output, "scipy_goddard.csv"))
    h_constr = -Jg
    out["goddard_constrained"] = {
        "N": N_GODDARD_SCIPY, "h_tf": h_constr, "tf": zg[-1], "nit": int(nitg),
        "ok": okg, "viol": violg, "iviol": iviog,
        "T_max": float(arrg[:, 4].max()), "q_max": float(arrg[:, 5].max()),
        "z_sum": float(np.sum(zg)), "seconds": dtg}

    # перекрестная проверка Годдара без ограничения, тот же уменьшенный размер
    Pu = G.build_goddard(N_GODDARD_SCIPY, qmax=None)
    zu, Ju, nitu, oku, violu, iviolu, dtu = solve_slsqp(
        Pu, f"scipy goddard unconstrained N={N_GODDARD_SCIPY}")
    save_goddard(Pu, zu, os.path.join(args.output, "scipy_goddard_unconstrained.csv"))
    h_unconstr = -Ju
    out["goddard_unconstrained"] = {
        "N": N_GODDARD_SCIPY, "h_tf": h_unconstr, "tf": zu[-1], "nit": int(nitu),
        "ok": oku, "viol": violu, "iviol": iviolu, "z_sum": float(np.sum(zu)),
        "seconds": dtu, "vs_shooting_diff": abs(h_unconstr - H_SHOOT)}
    print(f"vs ch2 shooting h*={H_SHOOT:.16f}: unconstrained N={N_GODDARD_SCIPY} "
          f"diff={abs(h_unconstr - H_SHOOT):.3e} (discretization, O(dt^2)); "
          f"constrained below unconstrained: {h_constr < h_unconstr}")

    with open(os.path.join(args.output, "summary_scipy.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
