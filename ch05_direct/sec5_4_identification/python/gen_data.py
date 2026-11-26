"""Генерация зашумлённых данных измерений маятника для sec5_4 (ФИКСИРОВАННЫЙ
протокол, _work/ch05/SPEC.md, раздел 4). Файл генерируется ОДИН раз на данной
машине и затем ЧИТАЕТСЯ всеми тремя платформами (тот же протокол, что и шум
данных в ch4).

Модель (theta от НИЖНЕГО положения равновесия, без тележки):
    theta'' = -G*sin(theta) - B*theta',  истинные G = 19.62 [1/с^2], B = 0.35 [1/с].
Данные: theta(0) = 1.2 рад, theta'(0) = 0; RK4 с dt = 0.01 с на T = 8 с
(800 шагов); сохраняется каждый 10-й отсчёт -> 81 точка при t = 0, 0.1, ..., 8.0 с.
Шум измерений рисуется В СОХРАНЯЕМЫХ точках генератором numpy default_rng(seed=20260704),
порядок зафиксирован: один массив шума theta N(0, 0.005^2), затем один массив шума
dottheta N(0, 0.02^2) (по одному вызову на массив).
Выход: results/data_theta.csv, заголовок time,theta,dottheta, %.12e.
"""
import json
import os

import numpy as np

G_TRUE, B_TRUE = 19.62, 0.35
THETA0, OM0 = 1.2, 0.0
DT_DATA, T_END = 0.01, 8.0
SIG_TH, SIG_OM = 0.005, 0.02
SEED = 20260704


def rhs(theta, om):
    return om, -G_TRUE * np.sin(theta) - B_TRUE * om


def rk4_step(theta, om, h):
    k1t, k1o = rhs(theta, om)
    k2t, k2o = rhs(theta + 0.5 * h * k1t, om + 0.5 * h * k1o)
    k3t, k3o = rhs(theta + 0.5 * h * k2t, om + 0.5 * h * k2o)
    k4t, k4o = rhs(theta + h * k3t, om + h * k3o)
    theta = theta + h * (k1t + 2 * k2t + 2 * k3t + k4t) / 6.0
    om = om + h * (k1o + 2 * k2o + 2 * k3o + k4o) / 6.0
    return theta, om


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    outdir = os.path.join(here, "..", "results")
    os.makedirs(outdir, exist_ok=True)

    n_steps = int(round(T_END / DT_DATA))  # 800
    theta, om = THETA0, OM0
    keep_t, keep_th, keep_om = [], [], []
    for k in range(n_steps + 1):
        if k % 10 == 0:  # каждый 10-й отсчёт: 81 точка
            keep_t.append(k * DT_DATA)
            keep_th.append(theta)
            keep_om.append(om)
        if k < n_steps:
            theta, om = rk4_step(theta, om, DT_DATA)
    keep_th = np.array(keep_th)
    keep_om = np.array(keep_om)
    assert keep_th.size == 81

    rng = np.random.default_rng(SEED)
    th_meas = keep_th + rng.normal(0.0, SIG_TH, keep_th.size)   # массив шума theta
    om_meas = keep_om + rng.normal(0.0, SIG_OM, keep_om.size)   # массив шума dottheta

    arr = np.column_stack([np.array(keep_t), th_meas, om_meas])
    path = os.path.join(outdir, "data_theta.csv")
    np.savetxt(path, arr, delimiter=",", header="time,theta,dottheta",
               comments="", fmt="%.12e")
    chk = float(th_meas.sum() + om_meas.sum())
    print(f"data_theta.csv written: {arr.shape[0]} rows, "
          f"meas_checksum={chk:.12f}")
    with open(os.path.join(outdir, "data_gen_info.json"), "w") as f:
        json.dump({"seed": SEED, "G_true": G_TRUE, "B_true": B_TRUE,
                   "sigma_theta": SIG_TH, "sigma_dottheta": SIG_OM,
                   "rows": int(arr.shape[0]), "meas_checksum": chk}, f, indent=2)


if __name__ == "__main__":
    main()
