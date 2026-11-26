# -*- coding: utf-8 -*-
"""Навигация Цермело: минимальное время при ограниченной угловой скорости (разд. 2.2).

Аппарат движется с постоянной скоростью v относительно воды, курс theta(t);
равномерное поперечное течение W = (0, V); ограниченная угловая скорость
поворота thetadot = omega u, u в [-1, 1]. Динамика: xdot = v cos(theta),
ydot = v sin(theta) + V, thetadot = omega u. Начальный курс theta(0) = theta_i
фиксирован; конечный курс и конечное время свободны.

ПМП:  H = 1 + px v cos(theta) + py (v sin(theta) + V) + pth omega u
      pxdot = pydot = 0,  pthdot = px v sin(theta) - py v cos(theta),
      u*(t) = -sign(pth(t))  (bang-bang; sigma = pth — функция переключения).
На оптимальной крейсерской фазе pth == 0, и значение Филиппова (скользящего
режима) bang-bang закона есть u = -sign(0) = 0: постоянный крейсерский курс
theta*, прямая траектория относительно земли. Для базовых целей оптимальная
структура — ровно ОДНО переключение (поворот на максимальном управлении, затем
крейсерский ход).

СИСТЕМА СТРЕЛЬБЫ (SPEC_CANONICAL.md, принята дословно; заменяет некорректную
систему 4x4 из SPEC.md, у которой невязки H = 0 и единичной нормы сопряжённого
вектора не имеют общего корня, а конечно-разностное отображение разрывно на
складке касательного переключения):
  Неизвестные z = (c, s, q, t_s, tau) с T = t_s + tau, сопряжённый вектор
  p(0) = (c,s,q) НЕ нормирован. Фаза поворота 0..t_s при постоянном bang
  u_turn = -sign(q) (RK4, фиксированный шаг h = 0.01, ПОСЛЕДНИЙ шаг укорочен);
  в оптимуме pth сохраняет знак на всём повороте и касается нуля в t_s, поэтому
  внутри фазы поворота обработка событий не требуется. Крейсерская фаза
  t_s..T: pth == 0, курс зафиксирован в theta_s = theta(t_s), координаты
  вычисляются аналитически:
      x(T) = x(t_s) + v cos(theta_s) tau,  y(T) = y(t_s) + (v sin(theta_s)+V) tau.
  Невязки R(z) (все гладкие по z):
      r1 = x(T) - x1,  r2 = y(T) - y1,  r3 = pth(t_s)  (условие стыковки),
      r4 = pthdot(t_s) = v (c sin(theta_s) - s cos(theta_s))  (касание),
      r5 = H(T) = 1 + c v cos(theta_s) + s (v sin(theta_s) + V)  (свободное T).
  Ньютон: 5x5, якобиан центральными разностями (eps = 1e-6, каждый пробный
  запуск — одно полное детерминированное вычисление траектории), бэктрекинг
  (шаг делится пополам, пока норма невязки не убывает, не более 12 делений),
  остановка при ||R||_inf < 1e-10, не более 60 итераций, assert о сходимости.
  Начальное приближение (детерминированное, в этом порядке; из аналитического
  эталона):
      mu = -1/(v + V sin(theta*_an))
      seed 1: (c,s,q) = (mu cos(theta*_an), mu sin(theta*_an),
                          -1e-3 sign(theta*_an - theta_i)),  T = T_an
      seed 2: те же c, s, T, но q = +0.5;  seed 3: q = -0.5.
  Приёмка: ||R||_inf < 1e-10 И 0 < t_s < T И cos(theta_s) > 0; если сходится
  несколько seed'ов — минимальное T (замечание о детерминизме: с этими
  seed'ами для наших данных сходится не более одного).

Диагностический проход (SPEC) сохраняет заданный интегратор траектории
(RK4 с фиксированным шагом h = 0.01, u = -sign(pth) в ЛЕВОМ конце каждого
шага, момент переключения уточняется 50 бисекциями внутри шага, перезапуск
со сменой управления, моменты переключений записываются). Так как оптимальное
переключение касательное (pth не меняет знак), внутришаговая бисекция ведётся
по sign(pthdot) (трансверсально, без потери точности в точке касания), а при
перезапуске управление принимает крейсерское значение Филиппова u = 0 с
зафиксированным pth = 0 — единственное прочтение, при котором «поворот на
максимальном управлении, затем крейсерский ход» согласуется с замкнутой
формой эталона.

Вывод следует формату меток SPEC (t_switch = t_s); протокол ансамбля
(Halton(2,3), M = 64, элементы без допустимого аналитического корня пропускаются
и подсчитываются, контрольная сумма = sum_i (T_i + 0.01 t_s,i + 0.001 theta*_i)
побайтово идентична для всех P, замер времени для P из {1,2,4,8} разогрев +
3 повторения, медиана, multiprocessing.Pool) не изменён относительно SPEC.md.
"""

import math
import os
import time
from statistics import median

import numpy as np

# ----------------------------- константы задачи -----------------------------
v = 5.0            # скорость аппарата относительно воды
V = 2.0            # величина поперечного течения (толкает +y)
OMEGA = 0.5        # максимальная угловая скорость поворота
THETA_I = 0.3      # начальный курс
H = 0.01           # шаг RK4 (SPEC)
B1 = (100.0, 30.0)
B2 = (80.0, -40.0)
M = 64

FD_EPS = 1e-6      # шаг центральной разности для якобиана (SPEC)
TOL = 1e-10        # допуск по норме невязок Ньютона (SPEC, ||R||_inf)
MAXITER = 60       # предел итераций Ньютона (SPEC)
MAXHALV = 12       # максимум делений шага пополам в бэктрекинге (SPEC)
BISECT = 50        # число бисекций для локации события (SPEC)

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.join(HERE, "figures")


# ----------------------------- Halton(2,3) -----------------------------
def radical_inverse(i, base):
    """Радикальная инверсия i в данном основании (детерминированно, без RNG)."""
    f = 1.0 / base
    r = 0.0
    while i > 0:
        r += f * (i % base)
        i //= base
        f /= base
    return r


def halton23(m):
    """Пары Halton(2,3) для i = 1..m."""
    return np.array([(radical_inverse(i, 2), radical_inverse(i, 3))
                     for i in range(1, m + 1)], dtype=np.float64)


def ensemble_targets(m=M):
    """SPEC разд. 3: x1_i = 100 (1 + 0.3 (u_i - 0.5)), y1_i = 30 (1 + 0.6 (v_i - 0.5))."""
    hv = halton23(m)
    x1 = 100.0 * (1.0 + 0.3 * (hv[:, 0] - 0.5))
    y1 = 30.0 * (1.0 + 0.6 * (hv[:, 1] - 0.5))
    return np.stack([x1, y1], axis=1)


# ----------------------------- аналитический эталон -----------------------------
def _g_scalar(ths, x1, y1, branch):
    """g(theta*) для ветви поворота = +/-1; NaN, где крейсерская нога недопустима."""
    ts = branch * (ths - THETA_I) / OMEGA
    if ts < 0.0:
        return float("nan")
    x_turn = branch * (v / OMEGA) * (math.sin(ths) - math.sin(THETA_I))
    y_turn = branch * (v / OMEGA) * (math.cos(THETA_I) - math.cos(ths)) + V * ts
    c = math.cos(ths)
    if c <= 0.0:
        return float("nan")
    tau = (x1 - x_turn) / (v * c)
    if tau < 0.0:
        return float("nan")
    return y_turn + (v * math.sin(ths) + V) * tau - y1


def _analytic_brackets(x1, y1, ngrid=513):
    """Отрезки знакоперемены g(theta*) = 0 на обеих ветвях поворота, детерминированная сетка."""
    brackets = []
    for branch in (+1, -1):
        lo_b, hi_b = (THETA_I, math.pi / 2) if branch > 0 else (-math.pi / 2, THETA_I)
        for i in range(ngrid):
            a = lo_b + (hi_b - lo_b) * i / (ngrid - 1)
            b = lo_b + (hi_b - lo_b) * (i + 1) / (ngrid - 1)
            ga, gb = _g_scalar(a, x1, y1, branch), _g_scalar(b, x1, y1, branch)
            if math.isnan(ga) or math.isnan(gb):
                continue
            if ga == 0.0:
                brackets.append((a, a, branch))
            elif ga * gb < 0.0:
                brackets.append((a, b, branch))
    return brackets


def analytic_one(x1, y1):
    """Замкнутая форма эталона: все корни g на обеих ветвях, корень с минимальным T.

    Защищённое решение g(theta*) = 0 по theta* в (-pi/2 + 1e-6, pi/2 - 1e-6)
    с |g| < 1e-13 (бисекция по подотрезку знакоперемены, полировка Ньютона);
    кандидаты, нарушающие t_s >= 0, tau >= 0, cos(theta*) > 0, отвергаются,
    и проверяется другая ветвь поворота. Возвращает (theta*, t_s, T, branch)
    или None, если цель недостижима.
    """
    best = None
    for (a, b, branch) in _analytic_brackets(x1, y1):
        if a == b:
            xs = a
        else:
            fa = _g_scalar(a, x1, y1, branch)
            lo, hi = a, b
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                fm = _g_scalar(mid, x1, y1, branch)
                if fa * fm <= 0.0:
                    hi = mid
                else:
                    lo, fa = mid, fm
                if hi - lo < 1e-15:
                    break
            xs = 0.5 * (lo + hi)
            for _ in range(50):  # полировка Ньютоном до ~1e-13
                gx = _g_scalar(xs, x1, y1, branch)
                e = 1e-8
                d = (_g_scalar(xs + e, x1, y1, branch) - _g_scalar(xs - e, x1, y1, branch)) / (2 * e)
                if d == 0.0 or not math.isfinite(d):
                    break
                xs -= gx / d
                if abs(_g_scalar(xs, x1, y1, branch)) < 1e-13:
                    break
        if not (abs(_g_scalar(xs, x1, y1, branch)) < 1e-9):
            continue
        ts = branch * (xs - THETA_I) / OMEGA
        x_turn = branch * (v / OMEGA) * (math.sin(xs) - math.sin(THETA_I))
        tau = (x1 - x_turn) / (v * math.cos(xs))
        T = ts + tau
        if best is None or T < best[2]:
            best = (xs, ts, T, branch)
    return best


def analytic_grid(XY):
    """Аналитический эталон для массива (m,2) целей."""
    return [analytic_one(float(x1), float(y1)) for (x1, y1) in XY]


# --------------------- стрельба: канонический гладкий Ньютон 5x5 ---------------------
def smooth_residual(Z, XY):
    """Пакетные невязки для неизвестных Z (m,5) = (c,s,q,t_s,tau), T = t_s + tau
    (SPEC_CANONICAL.md).

    Фаза поворота 0..t_s при u_turn = -sign(q) (RK4, h = H, последний шаг
    укорочен); крейсерская фаза t_s..T аналитически с зафиксированным
    theta_s: x(T) = x(t_s) + v cos(theta_s) tau, y(T) = y(t_s) + (v sin(theta_s)+V) tau.
    Строки невязок: x(T)-x1, y(T)-y1, pth(t_s), pthdot(t_s) (касание), H(T).
    """
    Z = np.asarray(Z, dtype=np.float64)
    m = Z.shape[0]
    c = Z[:, 0]
    s = Z[:, 1]
    q = Z[:, 2]
    ts = Z[:, 3]
    tau = Z[:, 4]
    x1 = XY[:, 0]
    y1 = XY[:, 1]
    b = -np.sign(q)                       # u_turn = -sign(pth) = -sign(q)
    x = np.zeros(m)
    y = np.zeros(m)
    th = np.full(m, THETA_I)
    pth = q.copy()
    t = np.zeros(m)
    nsteps = np.ceil(np.maximum(ts, 0.0) / H).astype(int)
    nmax = int(nsteps.max()) if m else 0
    thdot = OMEGA * b
    for _ in range(nmax):
        rem = ts - t
        dt = np.minimum(H, np.maximum(rem, 0.0))
        if not (dt > 0.0).any():
            break
        co = np.cos(th)
        si = np.sin(th)
        k1x = v * co
        k1y = v * si + V
        k1p = v * (c * si - s * co)
        co = np.cos(th + 0.5 * dt * thdot)
        si = np.sin(th + 0.5 * dt * thdot)
        k2x = v * co
        k2y = v * si + V
        k2p = v * (c * si - s * co)
        # theta dot постоянна, поэтому стадии RK4 2 и 3 совпадают
        # (тот же аргумент theta); четвёртая стадия — в th + dt*thdot
        co = np.cos(th + dt * thdot)
        si = np.sin(th + dt * thdot)
        k4x = v * co
        k4y = v * si + V
        k4p = v * (c * si - s * co)
        x = x + dt / 6.0 * (k1x + 4.0 * k2x + k4x)
        y = y + dt / 6.0 * (k1y + 4.0 * k2y + k4y)
        pth = pth + dt / 6.0 * (k1p + 4.0 * k2p + k4p)
        th = th + dt * thdot
        t = t + dt
    xT = x + v * np.cos(th) * tau
    yT = y + (v * np.sin(th) + V) * tau
    HT = 1.0 + v * c * np.cos(th) + s * (v * np.sin(th) + V)
    R = np.empty((m, 5))
    R[:, 0] = xT - x1
    R[:, 1] = yT - y1
    R[:, 2] = pth                      # стыковка: функция переключения нуль в t_s
    R[:, 3] = v * (c * np.sin(th) - s * np.cos(th))   # касание: pthdot(t_s) = 0
    R[:, 4] = HT                       # свободное конечное время: H(T) = 0
    return R


def _feasible(Z):
    """Приёмка кандидата (SPEC_CANONICAL): 0 < t_s, tau и cos(theta_s) > 0
    (tau > 0 означает 0 < t_s < T, так как T = t_s + tau)."""
    ts = Z[:, 3]
    tau = Z[:, 4]
    b = -np.sign(Z[:, 2])
    th_s = THETA_I + OMEGA * b * ts
    return (ts > 0.0) & (tau > 0.0) & (np.cos(th_s) > 0.0)


def newton_batch(XY, Z0):
    """Пакетный Ньютон 5x5 (SPEC_CANONICAL): якобиан центральными разностями
    (eps = 1e-6, каждый пробный запуск — одно полное детерминированное
    вычисление траектории), бэктрекинг (деление пополам, пока ||R||_inf не
    убывает, не более 12 делений), остановка при ||R||_inf < 1e-10, не более
    60 итераций.

    Возвращает (Z, converged); элементы, застрявшие или получившие вырожденный
    якобиан, помечаются несошедшимися, чтобы вызывающий код мог повторить
    попытку со следующим детерминированным seed'ом канонической лестницы.
    """
    XY = np.asarray(XY, dtype=np.float64)
    Z = np.array(Z0, dtype=np.float64, copy=True)
    m = Z.shape[0]
    conv = np.zeros(m, dtype=bool)
    dead = np.zeros(m, dtype=bool)
    for _ in range(MAXITER):
        act = ~conv & ~dead
        if not act.any():
            break
        wid = np.where(act)[0]
        Zw = Z[wid]
        XYw = XY[wid]
        R = smooth_residual(Zw, XYw)
        nrm = np.max(np.abs(R), axis=1)          # ||R||_inf (SPEC_CANONICAL)
        newly = nrm < TOL
        if newly.any():
            conv[wid[newly]] = True
        work = ~newly
        if not work.any():
            continue
        Zw = Zw[work]
        XYw = XYw[work]
        Rw = R[work]
        nw = nrm[work]
        wid = wid[work]
        mw = Zw.shape[0]
        # --- пакетные центрально-разностные пробы: 10 строк на элемент, один вызов ---
        P = np.repeat(Zw, 10, axis=0)
        rows = np.arange(mw) * 10
        for j in range(5):
            P[rows + 2 * j, j] += FD_EPS
            P[rows + 2 * j + 1, j] -= FD_EPS
        RP = smooth_residual(P, np.repeat(XYw, 10, axis=0))
        Rr = RP.reshape(mw, 5, 2, 5)
        J = np.transpose((Rr[:, :, 0, :] - Rr[:, :, 1, :]) / (2.0 * FD_EPS), (0, 2, 1))
        # --- решение отдельных систем 5x5 для каждого элемента ---
        delta = np.zeros((mw, 5))
        failed = np.zeros(mw, dtype=bool)
        for i in range(mw):
            try:
                delta[i] = np.linalg.solve(J[i], Rw[i])
            except np.linalg.LinAlgError:
                failed[i] = True
        # --- векторизованный бэктрекинг: приёмка по строгому убыванию невязки ---
        cur = Zw.copy()
        curn = nw.copy()
        acc = np.zeros(mw, dtype=bool)
        alpha = 1.0
        for _lev in range(MAXHALV + 1):
            rem = ~acc
            if not rem.any():
                break
            cand = cur.copy()
            cand[rem] = cur[rem] - alpha * delta[rem]
            feas = _feasible(cand[rem])
            fidx = np.where(rem)[0][feas]
            if fidx.size:
                Rc = smooth_residual(cand[fidx], XYw[fidx])
                nc = np.max(np.abs(Rc), axis=1)
                good = nc < curn[fidx]
                gidx = fidx[good]
                cur[gidx] = cand[gidx]
                curn[gidx] = nc[good]
                acc[gidx] = True
            alpha *= 0.5
        Z[wid] = cur
        # элементы, не сумевшие уменьшить невязку (или с вырожденным
        # якобианом) на этой итерации, передаются следующему seed'у
        stuck = ~acc | failed
        dead[wid[stuck]] = True
    return Z, conv


def canonical_seeds(XY, an):
    """Каноническая детерминированная лестница начальных приближений
    (SPEC_CANONICAL.md), в этом порядке. Из аналитического эталона (theta*_an,
    t_s,an на ветви с u_turn = sign(theta*_an - theta_i), T_an = t_s,an + tau_an):
        mu = -1/(v + V sin(theta*_an))
        seed 1: (c,s,q) = (mu cos, mu sin, -1e-3 sign(theta*_an - theta_i)),
                t_s = t_s,an, tau = T_an - t_s,an
        seed 2: те же c, s, t_s, tau, но q = +0.5;  seed 3: q = -0.5.
    Элементы без допустимого аналитического корня получают нулевую строку
    (никогда не допустимую).
    """
    rows = [[], [], []]
    for (x1, y1), a in zip(XY, an):
        if a is None:
            for r in rows:
                r.append([0.0, 0.0, 0.0, 0.0, 0.0])
            continue
        ths, ts_a, T_a, br = a
        mu = -1.0 / (v + V * math.sin(ths))
        c0 = mu * math.cos(ths)
        s0 = mu * math.sin(ths)
        tau_a = T_a - ts_a
        q1 = -1e-3 * math.copysign(1.0, ths - THETA_I)
        rows[0].append([c0, s0, q1, ts_a, tau_a])
        rows[1].append([c0, s0, 0.5, ts_a, tau_a])
        rows[2].append([c0, s0, -0.5, ts_a, tau_a])
    return [np.array(r, dtype=np.float64) for r in rows]


def solve_targets(XY):
    """Полный конвейер для целей: аналитический эталон + каноническая лестница seed'ов.

    Пробуется каждый seed канонической лестницы; приёмка требует ||R||_inf <
    1e-10 с 0 < t_s < T и cos(theta_s) > 0. Если для одного элемента сходится
    несколько seed'ов, сохраняется кандидат с минимальным T (замечание о
    детерминизме: с этими seed'ами для наших данных сходится не более одного).
    """
    XY = np.asarray(XY, dtype=np.float64)
    an = analytic_grid(XY)
    m = XY.shape[0]
    cands = [[] for _ in range(m)]
    for S in canonical_seeds(XY, an):
        Z, conv = newton_batch(XY, S)
        feas = _feasible(Z)
        for i in range(m):
            if conv[i] and feas[i]:
                cands[i].append(Z[i])
    Z = np.zeros((m, 5))
    conv = np.zeros(m, dtype=bool)
    for i in range(m):
        if cands[i]:
            Z[i] = min(cands[i], key=lambda z: z[3] + z[4])   # минимальное T
            conv[i] = True
    return Z, conv, an


def solve_chunk(args):
    """Рабочий процесс Pool: решает кусок целей. Возвращает [(T, t_s, theta*), ...]."""
    XY = np.asarray(args, dtype=np.float64)
    Z, conv, _an = solve_targets(XY)
    if not conv.all():
        raise RuntimeError("стрельба не сошлась для некоторых элементов ансамбля")
    out = []
    for zi in Z:
        c, s, q, ts, tau = zi
        b = -1.0 if q > 0 else 1.0
        ths = THETA_I + OMEGA * b * ts
        out.append((ts + tau, ts, ths))
    return out


# --------------------- диагностический интегратор траектории SPEC ---------------------
def rk4_cruise(x, y, th, dt):
    """Крейсерская фаза (u = 0): RK4 точен для равномерного прямолинейного движения."""
    return (x + v * math.cos(th) * dt,
            y + (v * math.sin(th) + V) * dt,
            th, 0.0)


def diagnostic(z, x1, y1, record=False):
    """Диагностический проход по сошедшемуся решению (семантика интегратора SPEC).

    RK4 с фиксированным шагом h = H, u = -sign(pth) в ЛЕВОМ конце каждого шага.
    Оптимальное переключение касательное: pth касается нуля (без смены знака),
    а её производная pthdot = v (c sin(theta) - s cos(theta)) имеет там
    трансверсальный нуль и не страдает от потери значимости. Поэтому событие
    локализуется 50 бисекциями по sign(pthdot) внутри шага (детерминированный
    касательно-адаптированный вариант внутришаговой бисекции SPEC по sign(pth),
    который при касании поставлен некорректно). Состояние перезапуска берётся
    из RK4-интегрирования в локализованный момент переключения; при перезапуске
    управление принимает крейсерское значение Филиппова u = 0 с зафиксированным
    pth = 0. max|H(t)| замеряется каждые 10 шагов. Возвращает конечное
    состояние, записанные моменты переключений и (опционально) полный след шагов.
    """
    c, s, q, ts, tau = [float(a) for a in z]
    T = ts + tau
    b = -1.0 if q > 0 else (1.0 if q < 0 else 0.0)

    def pthdot(t_):
        th_ = THETA_I + b * OMEGA * t_
        return v * (c * math.sin(th_) - s * math.cos(th_))

    def rhs(th_):
        return v * (c * math.sin(th_) - s * math.cos(th_))

    def rk4(x, y, th, pth, dt):
        co = math.cos(th)
        si = math.sin(th)
        k1x = v * co
        k1y = v * si + V
        k1p = rhs(th)
        th2 = th + 0.5 * dt * OMEGA * b
        co = math.cos(th2)
        si = math.sin(th2)
        k2x = v * co
        k2y = v * si + V
        k2p = rhs(th2)
        th3 = th + 0.5 * dt * OMEGA * b
        co = math.cos(th3)
        si = math.sin(th3)
        k3x = v * co
        k3y = v * si + V
        k3p = rhs(th3)
        th4 = th + dt * OMEGA * b
        co = math.cos(th4)
        si = math.sin(th4)
        k4x = v * co
        k4y = v * si + V
        k4p = rhs(th4)
        return (x + dt / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x),
                y + dt / 6.0 * (k1y + 2 * k2y + 2 * k3y + k4y),
                th + dt * OMEGA * b,
                pth + dt / 6.0 * (k1p + 2 * k2p + 2 * k3p + k4p))

    x = y = 0.0
    th = THETA_I
    pth = q
    t = 0.0
    switches = []
    maxH = 0.0
    trace = [] if record else None
    touch_tol = 1e-6
    touched = False
    k = 0
    while t < T - 1e-15:
        dt = min(H, T - t)
        if touched:
            u = 0.0
            x, y, th, pth = rk4_cruise(x, y, th, dt)
            step = dt
        else:
            u = -1.0 if pth > 0 else (1.0 if pth < 0 else 0.0)
            xo, yo, tho, ptho = x, y, th, pth
            x, y, th, pth = rk4(x, y, th, pth, dt)
            step = dt
            if ptho < touch_tol and pth > ptho:
                # касательное переключение внутри [t, t+dt]: бисекция по sign(pthdot)
                lo, hi = max(0.0, t - H), t + dt
                if pthdot(lo) * pthdot(hi) > 0.0:
                    lo = t
                flo = pthdot(lo)
                for _ in range(BISECT):
                    mid = 0.5 * (lo + hi)
                    if flo * pthdot(mid) <= 0.0:
                        hi = mid
                    else:
                        lo, flo = mid, pthdot(mid)
                tau_sw = 0.5 * (lo + hi) - t
                x, y, th, pth = rk4(xo, yo, tho, ptho, tau_sw)
                pth = 0.0                      # перезапуск: зафиксированная функция переключения
                switches.append(t + tau_sw)    # записанный момент переключения
                touched = True
                step = tau_sw
        if k % 10 == 0:
            Hv = 1.0 + v * c * math.cos(th) + s * (v * math.sin(th) + V) + pth * OMEGA * u
            maxH = max(maxH, abs(Hv))
        if record:
            trace.append((t + step, th, pth, u, x, y))
        t += step
        k += 1
    if not touched:
        raise RuntimeError("диагностика: переключение не найдено (не структура поворот+крейсерский ход)")
    u_end = -1.0 if pth > 0 else (1.0 if pth < 0 else 0.0)
    HT = 1.0 + v * c * math.cos(th) + s * (v * math.sin(th) + V) + pth * OMEGA * u_end
    maxH = max(maxH, abs(HT))
    return dict(x=x, y=y, th=th, pth=pth, H=HT, maxH=maxH, T=T,
                switches=switches, trace=trace)


# ----------------------------- конвейер для одной цели -----------------------------
def solve_target(x1, y1):
    """Решить одну цель: стрельба + диагностический проход (источник данных меток SPEC)."""
    XY = np.array([[x1, y1]], dtype=np.float64)
    Z, conv, an = solve_targets(XY)
    assert conv[0], "Ньютон не сошёлся"
    a = an[0]
    assert a is not None, "аналитический эталон не нашёл корня"
    z = Z[0]
    q = float(z[2])
    ts = float(z[3])
    tau = float(z[4])
    b = -1.0 if q > 0 else 1.0
    ths = THETA_I + OMEGA * b * ts
    # ветвь поворота согласована со знаком q: u = -sign(q) ведёт theta от theta_i к theta*
    assert math.copysign(1.0, ths - THETA_I) == -math.copysign(1.0, q)
    d = diagnostic(z, x1, y1, record=True)
    assert len(d["switches"]) == 1, "ожидалось ровно одно переключение"
    ths_a, ts_a, T_a, br = a
    return dict(z=z, diag=d, T=ts + tau, t_s=d["switches"][0], theta_cruise=ths,
                theta_an=ths_a, ts_an=ts_a, T_an=T_a)


def print_res_block(res, x1, y1):
    d = res["diag"]
    rows = [
        ("T_star", f"{res['T']:.12f}"),
        ("theta_cruise", f"{res['theta_cruise']:.12f}"),
        ("t_switch", f"{res['t_s']:.12f}"),
        ("switches", f"{len(d['switches'])}"),
        ("|x(T)-x1|", f"{abs(d['x'] - x1):.2e}"),
        ("|y(T)-y1|", f"{abs(d['y'] - y1):.2e}"),
        ("|H(T)|", f"{abs(d['H']):.2e}"),
        ("max|H(t)|", f"{d['maxH']:.2e}"),
        ("|pth(T)|", f"{abs(d['pth']):.2e}"),
        ("T_analytic", f"{res['T_an']:.12f}   (замкнутая форма эталона)"),
        ("|T-T_analytic|", f"{abs(res['T'] - res['T_an']):.2e}"),
    ]
    for lab, val in rows:
        print(f"{lab:<13}= {val}")


# ----------------------------- рисунки -----------------------------
def make_figures(resB1, resB2, grid_an, timings):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(FIGDIR, exist_ok=True)

    # ---- рис. 1: структура переключений для B1 (theta, pth, u; касательное касание) ----
    tr = resB1["diag"]["trace"]
    tt = [r[0] for r in tr]
    th = [r[1] for r in tr]
    sg = [r[2] for r in tr]
    sw = resB1["diag"]["switches"][0]
    q = float(resB1["z"][2])
    b = -1.0 if q > 0 else 1.0          # u = -sign(q) на повороте, 0 на крейсерской
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(7, 7.5), sharex=True)
    ax1.plot(tt, th, "b-", lw=1.5)
    ax1.axvline(sw, color="r", ls="--", lw=1)
    ax1.set_ylabel(r"$\theta(t)$ [рад]")
    ax1.set_title("структура bang-bang: поворот на максимальном управлении, затем крейсерский ход (B1)")
    ax1.grid(alpha=0.3)
    ax2.plot(tt, sg, "g-", lw=1.5)
    ax2.axvline(sw, color="r", ls="--", lw=1)
    ax2.annotate("касательное касание\n$\\dot{\\sigma}=0$", xy=(sw, 0.0),
                 xytext=(sw + 0.8, 0.06), fontsize=8,
                 arrowprops=dict(arrowstyle="->", lw=0.8))
    ax2.set_ylabel(r"$\sigma(t) = p_\theta(t)$")
    ax2.grid(alpha=0.3)
    uu = [b if t_ <= sw else 0.0 for t_ in tt]
    ax3.step(tt, uu, where="post", color="k", lw=1.5)
    ax3.axvline(sw, color="r", ls="--", lw=1)
    ax3.set_ylabel(r"$u(t)$")
    ax3.set_xlabel("t [с]")
    ax3.set_yticks([-1.0, 0.0])
    ax3.set_ylim(-1.3, 0.3)
    ax3.grid(alpha=0.3)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, f"zermelo_switching.{ext}"), dpi=300)
    plt.close(fig)

    # ---- рис. 2: поле курсов;  рис. 3: изохроны (общая сетка эталона) ----
    xs = np.linspace(40.0, 160.0, 13)
    ys = np.linspace(-60.0, 80.0, 9)
    GX, GY = np.meshgrid(xs, ys)
    TH = np.full(GX.shape, np.nan)
    TT = np.full(GX.shape, np.nan)
    for j in range(GX.shape[0]):
        for i in range(GX.shape[1]):
            a = grid_an[j][i]
            if a is not None:
                TH[j, i] = a[0]
                TT[j, i] = a[2]

    fig, ax = plt.subplots(figsize=(7, 5))
    qv = ax.quiver(GX, GY, np.cos(TH), np.sin(TH), angles="xy", scale_units="xy",
                   scale=0.045, color="steelblue", width=0.0035)
    ax.quiverkey(qv, 0.9, 1.02, 1.0, r"направление $\theta^*$", labelpos="E")
    for res, mk, lab in ((resB1, "*", "B1"), (resB2, "s", "B2")):
        trj = res["diag"]["trace"]
        ax.plot([r[4] for r in trj], [r[5] for r in trj], "k-", lw=1.2, alpha=0.7)
        ax.plot(res["diag"]["x"], res["diag"]["y"], mk, ms=12, mfc="red",
                mec="k", label=f"стрельба {lab}")
    ax.plot(0.0, 0.0, "ko", ms=10, mfc="gold", mec="k", label="A (старт)")
    ax.set_xlabel("x [м]")
    ax.set_ylabel("y [м]")
    ax.set_title(r"поле курсов: аналитический $\theta^*(B)$ с решениями стрельбы")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_xlim(0, 170)
    ax.set_ylim(-70, 90)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, f"zermelo_courses.{ext}"), dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    cs = ax.contourf(GX, GY, TT, levels=15, cmap="viridis")
    cl = ax.contour(GX, GY, TT, levels=10, colors="w", linewidths=0.6)
    ax.clabel(cl, fmt="%.1f", fontsize=7)
    fig.colorbar(cs, ax=ax, label=r"$T^*$ [с]")
    for res, mk, lab in ((resB1, "*", "B1"), (resB2, "s", "B2")):
        ax.plot(res["diag"]["x"], res["diag"]["y"], mk, ms=12, mfc="red", mec="k",
                label=f"стрельба {lab} (T*={res['T']:.2f} с)")
    ax.plot(0.0, 0.0, "ko", ms=10, mfc="gold", mec="k", label="A (старт)")
    ax.set_xlabel("x [м]")
    ax.set_ylabel("y [м]")
    ax.set_title(r"изохроны: аналитический $T^*(B)$ со значениями стрельбы $T^*$")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, f"zermelo_isochrones.{ext}"), dpi=300)
    plt.close(fig)

    # ---- рис. 4: ускорение ----
    Ps = [t[0] for t in timings]
    sp = [t[2] for t in timings]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(Ps, sp, "o-", lw=1.5, color="darkorange", label="измерено")
    ax.plot(Ps, Ps, "k--", lw=1, label="идеально")
    for P, s in zip(Ps, sp):
        ax.annotate(f"{s:.2f}x", (P, s), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=8)
    ax.set_xlabel("P (рабочие процессы Pool)")
    ax.set_ylabel("ускорение относительно P=1")
    ax.set_title("решение ансамбля: измеренное ускорение")
    ax.set_xticks(Ps)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, f"zermelo_speedup.{ext}"), dpi=300)
    plt.close(fig)


# ----------------------------- main -----------------------------
def main():
    t_start = time.perf_counter()
    print("=== Навигация Цермело: минимальное время при ограниченной угловой скорости (разд. 2.2) ===")
    print(f"базовая задача: v={v:.1f} V={V:.1f} omega={OMEGA:.1f} theta_i={THETA_I:.1f}")

    results = {}
    for label, (x1, y1) in (("B", B1), ("B2", B2)):
        res = solve_target(x1, y1)
        results[label] = res
        print(f"цель {label:<6}= ({x1:.1f}, {y1:.1f})")
        print_res_block(res, x1, y1)
        # проверочные assert'ы (SPEC разд. 6 / SPEC_CANONICAL, «Диагностика»)
        d = res["diag"]
        assert abs(d["x"] - x1) < 1e-9 and abs(d["y"] - y1) < 1e-9
        assert abs(d["H"]) < 1e-8
        assert d["maxH"] < 1e-8
        assert abs(d["pth"]) < 1e-8
        assert len(d["switches"]) == 1
        assert abs(res["T"] - res["T_an"]) < 1e-8
        assert abs(res["theta_cruise"] - res["theta_an"]) < 1e-8
        assert abs(res["t_s"] - res["ts_an"]) < 1e-8

    # ---------------- ансамбль ----------------
    from multiprocessing import Pool
    XY = ensemble_targets(M)
    an_all = analytic_grid(XY)
    ok = [i for i, a in enumerate(an_all) if a is not None]
    skipped = M - len(ok)
    if skipped:
        print(f"ансамбль: {skipped} элемент(ов) недостижимы (нет аналитического корня), пропущены")
    XY_ok = XY[ok]

    def chunks_for(P):
        bounds = np.linspace(0, len(XY_ok), P + 1).astype(int)
        return [XY_ok[bounds[i]:bounds[i + 1]].tolist() for i in range(P)]

    timings = []
    checksum_ref = None
    t_ref = None
    for P in (1, 2, 4, 8):
        with Pool(P) as pool:
            chunks = chunks_for(P)
            pool.map(solve_chunk, chunks)  # разогрев (SPEC: разогрев + 3 повторения)
            ts = []
            for _ in range(3):
                t0 = time.perf_counter()
                out = pool.map(solve_chunk, chunks)
                ts.append(time.perf_counter() - t0)
        t = median(ts)
        flat = [r for chunk in out for r in chunk]
        cks = sum(T + 0.01 * ts_i + 0.001 * th for (T, ts_i, th) in flat)
        if checksum_ref is None:
            checksum_ref = cks
            t_ref = t
        else:
            assert cks == checksum_ref, "контрольная сумма не побайтово идентична для всех P"
        timings.append((P, t, t_ref / t))

    print(f"ансамбль: M={M} контрольная сумма = {checksum_ref:.12g}  (должна совпадать для всех P)")
    for (P, t, sp) in timings:
        print(f"P={P}  t={t:.3f}s  speedup={sp:.2f}x")

    # ---------------- рисунки ----------------
    xs = np.linspace(40.0, 160.0, 13)
    ys = np.linspace(-60.0, 80.0, 9)
    grid_an = [[analytic_one(float(gx), float(gy)) for gx in xs] for gy in ys]
    make_figures(results["B"], results["B2"], grid_an, timings)

    wall = time.perf_counter() - t_start
    print(f"общее время выполнения: {wall:.1f} с")


if __name__ == "__main__":
    main()
