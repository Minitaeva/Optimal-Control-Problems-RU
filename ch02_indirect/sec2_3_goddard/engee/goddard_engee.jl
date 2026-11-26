# goddard.jl — разд. 2.3, эталонная реализация: восхождение Годдарда на
# максимальную высоту при ограниченной тяге (Julia 1.13, только стандартная библиотека: Printf).
#
# Простой скрипт на Julia, без пакетов. Запуск:
#   julia -t 8 goddard.jl
#
# Этот файл ЗА ОДНОВРЕМЕННО является исходником тетради Engee (.ngscript собирается
# из него): сохраняйте его чистым линейным скриптом с секционными баннерами (см. ниже).
#
# Аппарат: состояние x = (h, v, m), управление T; максимизируем h(tf) при
# свободном конечном времени tf:
#   h' = v;  v' = (T - D(h,v))/m - g(h);  m' = -T/c;  0 <= T <= T_max
#   D(h,v) = D_c v^2 exp(-k(h-1))  (D_c = 310, k = 500);  g(h) = 1/h^2
#   c = 0.5, T_max = 3.5;  h(0) = 1, v(0) = 0, m(0) = 1,
#   m(tf) = m_f = 0.6, v(tf) = 0 (апогей, из H(tf) = 0).
#
# Реализует SPEC.md (заморожен после верификации прототипа на Python):
#   1. Непрямая стрельба 6x6 по канонической 3-дуговой структуре
#      ([0,t1] бэнг при T_max, [t1,t2] сингулярная дуга с замкнутой
#      обратной связью T_s(h,v,m), [t2,tf] дрейф после выгорания топлива),
#      неизвестные z = (p_h0, p_v0, p_m0, t1, t2, tf); дуга за дугой РК4 с
#      фиксированным шагом (steps_per_unit = 4000, детерминированно).
#      Невязки: sigma(t1) = 0, sigma_dot(t1) = 0 (касательный стык), m(t2)
#      = m_f, p_h(tf) = -1, p_v(tf) = 0, v(tf) = 0. Ньютон: якобиан
#      центральных разностей (eps = 1e-6), бэктрекинг (<= 12 дроблений,
#      отбраковка худших или не-конечных невязок), допуск 1e-10, макс.
#      60 итераций, единый старт z0 = (-1, -0.2, 0, 0.03, 0.075, 0.19).
#      (Лесенка гомотопии по сопротивлению прототипа УСТАРЕЛА — не возвращать её.)
#   2. Предохранители: показатель exp усечён на 600 в сопротивлении и его
#      производных; предохранитель порядка 1e-6 < t1 < t2-1e-6, t2 < tf-1e-6,
#      tf < 10 и не-конечные состояния оба возвращают штрафную невязку
#      1e3*(1+|z|) во всех 6 компонентах; гауссово исключение с частичным
#      выбором ведущего и предохранителем по в точности нулевому ведущему (тогда шаг Ньютона неудачен).
#   3. Диагностика плотным повторным интегрированием (2000/8000/6000
#      сэмплов на дугу): max|H| и max|sigma| по дугам (бэнг |sigma| до
#      4.98e-02, сингулярная ~1e-11, дрейф положителен до 1.88e-01,
#      max|H| ~5.6e-11); trajectory.csv с колонками t,h,v,m,T,sigma.
#   4. Наивные демо для книги: wrong-switch (детектор знака уходит в дрейф
#      от касательного касания t1, 0.23543 топлива застревает в баке,
#      потеря 1.08e-02) и бэнг-дрейф до выгорания топлива (теряет
#      сингулярную дугу, потеря 3.32e-04).
#   5. Детерминированный ансамбль Халтона(2,3,5,7,11,13) (M = 64): приближения
#      членов z* + 1e-3*(halton(i,j) - 0.5), j = 1..6; полный 6x6 Ньютон
#      для каждого члена с детерминированным запасным стартом из точного z*;
#      контрольная сумма = сумма по членам (t1 + t2 + tf + h(tf)), печать
#      %.11f, битово-идентична для любого числа рабочих P; протокол замеров
#      P in {1,2,4,8} через P порождённых задач по кускам; разогрев + 3 повтора, медиана, ускорение = t(1)/t(P).
#   6. Метки вывода совпадают с реализациями для других платформ.
#
# Детерминированность: никакого ГСЧ; контрольная сумма накапливается в
# фиксированном порядке членов i = 1..M, независимо от числа задач P.

using Printf

# ---------------------------------------------------------------- константы
const DC    = 310.0    # коэффициент сопротивления D_c
const K     = 500.0    # скорость спада плотности воздуха k
const C     = 0.5      # эффективная скорость истечения c
const TMAX  = 3.5      # максимальная тяга T_max
const MF    = 0.6      # заданная конечная масса m_f

const SPU     = 4000   # шагов РК4 на единицу времени на дугах стрельбы
const FD_EPS  = 1e-6   # шаг центральной разности для якобиана Ньютона
const TOL     = 1e-10  # допуск по инф-норме невязки Ньютона
const MAXITER = 60     # максимум итераций Ньютона
const MAXHALV = 12     # максимум дроблений шага в бэктрекинге
const M       = 64     # размер ансамбля
const HALTON_B = (2, 3, 5, 7, 11, 13)  # основания Халтона для 6 неизвестных
const Z_START = (-1.0, -0.2, 0.0, 0.03, 0.075, 0.19)  # замороженный детерминированный старт
const NAN3 = (NaN, NaN, NaN)   # сентинел-концы дуг для штрафных невязок

# --------------------------------------- секция 1: функции модели
# Аэродинамическое сопротивление D(h,v) = D_c v^2 exp(-k(h-1)); показатель
# усечён на 600: блуждания Ньютона ниже h = 1 остаются конечными (guard SPEC).
function drag(h, v)
    e = exp(min(600.0, -K * (h - 1.0)))
    return DC * v * v * e
end

# Гравитация g(h) = 1/h^2.
grav(h) = 1.0 / (h * h)

# Производные сопротивления и g'(h), точные при v = 0 (D ~ v^2); то же усечение exp.
function dphi(h, v)
    e = exp(min(600.0, -K * (h - 1.0)))
    return (-K * DC * v * v * e, 2.0 * DC * v * e, -2.0 / (h * h * h))
end

# Замкнутая форма сингулярной тяги (SPEC; выведена символьно и верифицирована —
# держит sigma ~1e-11 на дуге). Обратная связь по состоянию, без сопряжённых
# переменных; использует r = v^2/D = exp(k(h-1))/D_c, точно и безопасно при
# v = 0; c = 0.5, k = 500 подставлены в коэффициенты.
function T_singular(h, v, m)
    D = drag(h, v)
    r = exp(K * (h - 1.0)) / DC          # = v^2 / D в точности
    B = (125.0 * m * v * v + 250.0 * m * v * v * v + 0.5 * m / (h * h) +
         m * v / (h * h) - 0.5 * m * m * r / (h * h * h))
    return D + B / (v * v + 2.0 * v + 0.5)
end

# Переключающая функция sigma = p_v/m - p_m/c (T = T_max при sigma < 0,
# T = 0 при sigma > 0, сингулярный режим при sigma = 0) и её точная полная
# производная sigma_dot = -p_h/m + p_v D_v/m^2 + p_v D/(c m^2).
sigma(x, p) = p[2] / x[3] - p[3] / C

function sigma_dot(x, p)
    _, Dv, _ = dphi(x[1], x[2])
    D = drag(x[1], x[2])
    m = x[3]
    return -p[1] / m + p[2] * Dv / (m * m) + p[2] * D / (C * m * m)
end

# Гамильтониан H = p_h v + p_v((T - D)/m - g) - p_m T/c; автономная задача,
# поэтому H === 0 вдоль всей оптимальной траектории (SPEC: H(tf) = 0, а
# свободное конечное время делает H постоянным).
function H(x, p, u)
    h, v, m = x
    return p[1] * v + p[2] * ((u - drag(h, v)) / m - grav(h)) - p[3] * u / C
end

# Управления на дугах (обратная связь по состоянию, перевычисляется в каждой точке стадии РК).
u_bang(x) = TMAX
u_coast(x) = 0.0
u_sing(x) = T_singular(x[1], x[2], x[3])

# --------------------------- секция 2: непрямая стрельба 6x6
# Совмещённая правая часть состояния-сопряжённого при управлении u:
#   h' = v;  v' = (u - D)/m - g;  m' = -u/c
#   p_h' = p_v D_h/m + p_v g'(h);  p_v' = -p_h + p_v D_v/m;
#   p_m' = p_v (u - D)/m^2.
function rhs(x, p, u)
    h, v, m = x
    ph, pv, pm = p
    Dh, Dv, gp = dphi(h, v)
    g = grav(h)
    D = drag(h, v)
    return (v, (u - D) / m - g, -u / C),
           (pv * Dh / m + pv * gp, -ph + pv * Dv / m, pv * (u - D) / (m * m))
end

# Одна дуга РК4 с фиксированным шагом от t0 до t1 (число шагов задаёт
# вызывающий код, max(1, trunc(t*steps_per_unit)) по SPEC); ufun(x) —
# управление с обратной связью, перевычисляется в каждой точке стадии РК.
function rk4_arc(x0, p0, t0, t1, ufun, steps)
    x = x0
    p = p0
    dt = (t1 - t0) / steps
    sdt = 0.5 * dt
    for _ in 1:steps
        k1x, k1p = rhs(x, p, ufun(x))
        xt = x .+ sdt .* k1x
        pt = p .+ sdt .* k1p
        k2x, k2p = rhs(xt, pt, ufun(xt))
        xt = x .+ sdt .* k2x
        pt = p .+ sdt .* k2p
        k3x, k3p = rhs(xt, pt, ufun(xt))
        xt = x .+ dt .* k3x
        pt = p .+ dt .* k3p
        k4x, k4p = rhs(xt, pt, ufun(xt))
        x = x .+ (dt / 6.0) .* (k1x .+ 2.0 .* k2x .+ 2.0 .* k3x .+ k4x)
        p = p .+ (dt / 6.0) .* (k1p .+ 2.0 .* k2p .+ 2.0 .* k3p .+ k4p)
    end
    return x, p
end

# Невязка (6 вектор) для z = (p_h0, p_v0, p_m0, t1, t2, tf): интегрируем
# три дуги по порядку (бэнг, сингулярная, дрейф) и замыкаем условия стыка,
# массы, трансверсальности и апогея. Предохранитель порядка и предохранитель
# не-конечных состояний оба возвращают штрафную невязку 1e3*(1+|z|) во
# всех 6 компонентах (с сентинел-дугами NaN).
function residual(z::Vector{Float64})
    ph0, pv0, pm0, t1, t2, tf = z
    if !(1e-6 < t1 < t2 - 1e-6 && t2 < tf - 1e-6 && tf < 10.0)
        big = 1e3 * (1.0 + sum(abs, z))
        return (R = fill(big, 6), a1 = (NAN3, NAN3), a2 = (NAN3, NAN3),
                a3 = (NAN3, NAN3))
    end
    x1, p1 = rk4_arc((1.0, 0.0, 1.0), (ph0, pv0, pm0), 0.0, t1, u_bang,
                     max(1, trunc(Int, t1 * SPU)))
    x2, p2 = rk4_arc(x1, p1, t1, t2, u_sing,
                     max(1, trunc(Int, (t2 - t1) * SPU)))
    x3, p3 = rk4_arc(x2, p2, t2, tf, u_coast,
                     max(1, trunc(Int, (tf - t2) * SPU)))
    if !(all(isfinite, x1) && all(isfinite, x2) && all(isfinite, x3))
        big = 1e3 * (1.0 + sum(abs, z))
        return (R = fill(big, 6), a1 = (NAN3, NAN3), a2 = (NAN3, NAN3),
                a3 = (NAN3, NAN3))
    end
    return (R = [sigma(x1, p1),
                 sigma_dot(x1, p1),
                 x2[3] - MF,
                 p3[1] + 1.0,
                 p3[2],
                 x3[2]],
            a1 = (x1, p1), a2 = (x2, p2), a3 = (x3, p3))
end

# Ручной решатель 6x6 (гауссово исключение, частичный выбор ведущего,
# предохранитель по в точности нулевому ведущему): решает J*dz = b, J
# построчно в векторе из 36 элементов; возвращает nothing при в точности
# нулевом ведущем (тогда шаг Ньютона неудачен).
function gauss6(J::Vector{Float64}, b::Vector{Float64})
    n = 6
    aug = Matrix{Float64}(undef, n, n + 1)
    for i in 1:n
        for j in 1:n
            aug[i, j] = J[(i - 1) * n + j]
        end
        aug[i, n + 1] = b[i]
    end
    for col in 1:n
        piv = col
        for r in (col + 1):n
            if abs(aug[r, col]) > abs(aug[piv, col])
                piv = r
            end
        end
        if piv != col
            for j in col:(n + 1)
                tmp = aug[col, j]
                aug[col, j] = aug[piv, j]
                aug[piv, j] = tmp
            end
        end
        if aug[col, col] == 0.0
            return nothing
        end
        for r in (col + 1):n
            f = aug[r, col] / aug[col, col]
            for j in col:(n + 1)
                aug[r, j] -= f * aug[col, j]
            end
        end
    end
    dz = Vector{Float64}(undef, n)
    for i in n:-1:1
        acc = aug[i, n + 1]
        for j in (i + 1):n
            acc -= aug[i, j] * dz[j]
        end
        dz[i] = acc / aug[i, i]
    end
    return dz
end

# Стрельба Ньютона 6x6, точный порт верифицированного прототипа:
# численный якобиан центральными разностями (eps = FD_EPS, каждый пробный
# прогон = одно полное 3-дуговое интегрирование), гауссово решение
# J*dz = -R, бэктрекинг (дробление вдвое, пока инф-норма невязки не убывает,
# макс. MAXHALV дроблений; последняя проба берётся в любом случае),
# остановка при ||R||_inf < TOL, макс. MAXITER итераций. Возвращает (сошёлся, z, итерации, R).
function newton6(z0::Vector{Float64})
    z = copy(z0)
    R = residual(z).R
    n = 0
    while maximum(abs.(R)) > TOL && n < MAXITER
        n += 1
        J = Vector{Float64}(undef, 36)
        for j in 1:6
            zp = copy(z)
            zm = copy(z)
            zp[j] += FD_EPS
            zm[j] -= FD_EPS
            Rp = residual(zp).R
            Rm = residual(zm).R
            for i in 1:6
                J[(i - 1) * 6 + j] = (Rp[i] - Rm[i]) / (2.0 * FD_EPS)
            end
        end
        dz = gauss6(J, -R)            # решаем J * dz = -R; шаг: z + dz
        dz === nothing && return (false, z, n, R)
        nrm = maximum(abs.(R))
        a = 1.0
        zn = z
        Rn = R
        for _ in 1:MAXHALV
            zn = z .+ a .* dz
            Rn = residual(zn).R
            if maximum(abs.(Rn)) < nrm
                break
            end
            a *= 0.5
        end
        z = zn
        R = Rn
    end
    return (maximum(abs.(R)) <= TOL, z, n, R)
end

# --------------------------- секция 3: основное решение + диагностика + демо
# Решение базовой задачи из замороженного детерминированного старта (SPEC).
solve_main() = newton6(collect(Z_START))

# Сэмплирование одной дуги в N равноотстоящих точках: записываем
# (t, h, v, m, u, sigma, H) в начале каждого сэмпла и продвигаемся на один
# шаг РК4 между сэмплами. Возвращает (концы, max|sigma| на дуге, max|H| на дуге).
function sample_arc(a, b, ufun, N, x, p, rows)
    dt = (b - a) / N
    xa = x
    pa = p
    msig = 0.0
    mH = 0.0
    for i in 0:(N - 1)
        u = ufun(xa)
        Hv = H(xa, pa, u)
        sg = sigma(xa, pa)
        msig = max(msig, abs(sg))
        mH = max(mH, abs(Hv))
        push!(rows, (a + i * dt, xa[1], xa[2], xa[3], u, sg, Hv))
        xa, pa = rk4_arc(xa, pa, a + i * dt, a + (i + 1) * dt, ufun, 1)
    end
    return xa, pa, msig, mH
end

# Плотное диагностическое повторное интегрирование сошедшейся 3-дуговой
# траектории с N1/N2/N3 сэмплами на дугу; возвращает max|sigma| по дугам,
# глобальный max|H| и все сэмплы (t, h, v, m, T, sigma, H).
function sample_trajectory(z, N1::Int, N2::Int, N3::Int)
    x = (1.0, 0.0, 1.0)
    p = (z[1], z[2], z[3])
    rows = Vector{NTuple{7, Float64}}()
    x, p, ms1, mh1 = sample_arc(0.0, z[4], u_bang, N1, x, p, rows)
    x, p, ms2, mh2 = sample_arc(z[4], z[5], u_sing, N2, x, p, rows)
    x, p, ms3, mh3 = sample_arc(z[5], z[6], u_coast, N3, x, p, rows)
    return (maxsig_bang = ms1, maxsig_sing = ms2, maxsig_coast = ms3,
            maxH = max(mh1, mh2, mh3), rows = rows)
end

# Дрейф от состояния x до апогея (v = 0): биссектирование по длительности
# дрейфа в [0, 0.2] (80 делений), затем один финальный дрейф до середины —
# точная схема демо из эталона (сопряжённые для состояний не важны).
function coast_to_apogee(x)
    lo, hi = 0.0, 0.2
    for _ in 1:80
        mid = 0.5 * (lo + hi)
        xc, _ = rk4_arc(x, (0.0, 0.0, 0.0), 0.0, mid, u_coast,
                        max(1, trunc(Int, mid * SPU)))
        if xc[2] > 0.0
            lo = mid
        else
            hi = mid
        end
    end
    tm = 0.5 * (lo + hi)
    xc, _ = rk4_arc(x, (0.0, 0.0, 0.0), 0.0, tm, u_coast,
                    max(1, trunc(Int, tm * SPU)))
    return xc[1]
end

# Наивное демо 1 (книга): детектор переключения по ЗНАКУ ошибочен при
# касательном касании — sigma касается нуля с нулевой крутизной, поэтому
# детектор срабатывает лишь после того, как сингулярная дуга уже должна
# была начаться, и ракета дрейфует от t1 с 0.23543 застрявшего топлива.
# Бэнг до t1, дрейф до апогея; возвращает высоту апогея.
function naive_wrong_switch(t1)
    x, _ = rk4_arc((1.0, 0.0, 1.0), (0.0, 0.0, 0.0), 0.0, t1, u_bang,
                   max(1, trunc(Int, t1 * SPU)))
    return coast_to_apogee(x)
end

# Наивное демо 2 (книга): бэнг вплоть до выгорания топлива (m = m_f),
# полностью теряя сингулярную дугу, затем дрейф до апогея; возвращает
# высоту апогея.
function naive_bang_coast()
    tb = C * (1.0 - MF) / TMAX     # = 0.057142857..., m(tb) = m_f в точности
    x, _ = rk4_arc((1.0, 0.0, 1.0), (0.0, 0.0, 0.0), 0.0, tb, u_bang,
                   max(1, trunc(Int, tb * SPU)))
    return coast_to_apogee(x)
end

# --------------------------- секция 4: ансамбль + вывод
# Радикальное обращение Халтона по заданному основанию (детерминированно, без ГСЧ).
function radical_inverse(i::Int, base::Int)
    r = 0.0
    f = 1.0 / base
    while i > 0
        r += f * (i % base)
        i = i ÷ base
        f /= base
    end
    return r
end

# Один член ансамбля (индекс i = 1..M): начальное приближение z* +
# 1e-3*(halton(i,j) - 0.5), j = 1..6, полный 6x6 Ньютон; при несходимости —
# повтор из точного z* (детерминированный запасной старт — точному корню
# нужно ноль итераций). Возвращает (t1, t2, tf, h(tf)) из решения стрельбы члена.
function member_solve(i::Int, z_star::Vector{Float64})
    z0 = [z_star[j] + 1e-3 * (radical_inverse(i, HALTON_B[j]) - 0.5)
          for j in 1:6]
    conv, z, n, R = newton6(z0)
    if !conv
        conv, z, n, R = newton6(copy(z_star))
    end
    @assert conv "член ансамбля $i не сошёлся даже из точного z*"
    a3 = residual(z).a3
    return (z[4], z[5], z[6], a3[1][1])
end

# Весь ансамбль: P независимых порождённых задач по кускам M/P
# (M делится на все P из {1,2,4,8}). Результаты хранятся по индексу члена;
# контрольная сумма накапливается в фиксированном порядке i = 1..M, поэтому
# она битово-идентична для любого P (нет гонок порядка редукции).
function run_ensemble(P::Int, z_star::Vector{Float64})
    results = Vector{NTuple{4, Float64}}(undef, M)
    chunk = M ÷ P
    tasks = Vector{Task}(undef, P)
    for p in 1:P
        tasks[p] = Threads.@spawn begin
            for i in ((p - 1) * chunk + 1):(p * chunk)
                results[i] = member_solve(i, z_star)
            end
        end
    end
    fetch.(tasks)
    checksum = 0.0
    for i in 1:M
        t1i, t2i, tfi, hi = results[i]
        checksum += t1i + t2i + tfi + hi
    end
    return checksum
end

f12(x::Float64) = @sprintf("%.12f", x)
e3(x::Float64) = @sprintf("%.3e", x)

function write_trajectory_csv(path, rows)
    # строки — (t, h, v, m, T, sigma, H); CSV хранит (t,h,v,m,T,sigma)
    open(path, "w") do io
        println(io, "t,h,v,m,T,sigma")
        for r in rows
            println(io, @sprintf("%.10e,%.10e,%.10e,%.10e,%.10e,%.10e",
                                 r[1], r[2], r[3], r[4], r[5], r[6]))
        end
    end
end

function write_summary_json(path, h_star, z, v_burnout, Ts_entry, Ts_exit,
                            maxH, msb, mss, msc, checksum, med)
    open(path, "w") do io
        println(io, "{")
        println(io, "  \"h_star\": ", @sprintf("%.12g", h_star), ",")
        println(io, "  \"t1\": ", f12(z[4]), ",")
        println(io, "  \"t2\": ", f12(z[5]), ",")
        println(io, "  \"tf\": ", f12(z[6]), ",")
        println(io, "  \"p0\": [", f12(z[1]), ", ", f12(z[2]), ", ",
                f12(z[3]), "],")
        println(io, "  \"v_burnout\": ", f12(v_burnout), ",")
        println(io, "  \"Ts_entry\": ", f12(Ts_entry), ",")
        println(io, "  \"Ts_exit\": ", f12(Ts_exit), ",")
        println(io, "  \"max_H\": ", @sprintf("%.3e", maxH), ",")
        println(io, "  \"max_sigma_bang\": ", @sprintf("%.3e", msb), ",")
        println(io, "  \"max_sigma_sing\": ", @sprintf("%.3e", mss), ",")
        println(io, "  \"max_sigma_coast\": ", @sprintf("%.3e", msc), ",")
        println(io, "  \"checksum\": ", @sprintf("%.11f", checksum), ",")
        println(io, "  \"speedup\": {\"1\": ", @sprintf("%.3f", med[1]),
                ", \"2\": ", @sprintf("%.3f", med[2]),
                ", \"4\": ", @sprintf("%.3f", med[4]),
                ", \"8\": ", @sprintf("%.3f", med[8]), "}")
        println(io, "}")
    end
end

function main()
    println("=== Восхождение Годдарда: максимальная высота при ограниченной тяге (разд. 2.3) ===")
    println("базовая задача: D_c=310 k=500 c=0.5 T_max=3.5 m_f=0.6")

    # --- базовая задача: стрельба 6x6 из замороженного детерминированного старта ---
    conv, z, iters, R = solve_main()
    @assert conv "Ньютон базовой задачи не сошёлся (iters=$iters, max|R|=$(maximum(abs.(R))))"
    res = residual(z)
    x1e, p1e = res.a1
    x2e, p2e = res.a2
    x3e, p3e = res.a3
    z_star = copy(z)
    Ts_entry = T_singular(x1e[1], x1e[2], x1e[3])
    Ts_exit = T_singular(x2e[1], x2e[2], x2e[3])

    println("T_star       = ", f12(x3e[1]))
    println("t1           = ", f12(z[4]))
    println("t2           = ", f12(z[5]))
    println("tf           = ", f12(z[6]))
    println("v_burnout    = ", f12(x2e[2]))
    println("Ts_entry     = ", f12(Ts_entry))
    println("Ts_exit      = ", f12(Ts_exit))

    # --- диагностика: плотное повторное интегрирование (2000/8000/6000 сэмплов/дуга) ---
    diag = sample_trajectory(z, 2000, 8000, 6000)
    @assert diag.maxH < 1e-9 "Гамильтониан не сохраняется: max|H| = $(diag.maxH)"
    @assert diag.maxsig_sing < 1e-9 "переключающая функция сингулярной дуги не ~0: $(diag.maxsig_sing)"
    println("max_H        = ", e3(diag.maxH))
    println("max_sigma_bang  = ", e3(diag.maxsig_bang))
    println("max_sigma_sing  = ", e3(diag.maxsig_sing))
    println("max_sigma_coast = ", e3(diag.maxsig_coast))

    # --- trajectory.csv: 2000 строк (250 + 1000 + 750), t,h,v,m,T,sigma ---
    traj = sample_trajectory(z, 250, 1000, 750)
    @assert length(traj.rows) == 2000
    write_trajectory_csv("trajectory.csv", traj.rows)

    # --- параллельный ансамбль, протокол замеров (разогрев + 3 повтора
    #     для каждого P, медианное время, ускорение = t(1)/t(P)) ---
    Ps = (1, 2, 4, 8)
    med = Dict{Int, Float64}()
    all_checksums = Float64[]
    for P in Ps
        run_ensemble(P, z_star)   # разогрев (не замеряется)
        ts = Float64[]
        for _ in 1:3
            t0 = time_ns()
            c = run_ensemble(P, z_star)
            push!(ts, (time_ns() - t0) / 1e9)
            push!(all_checksums, c)
        end
        sort!(ts)
        med[P] = ts[2]   # медиана из 3 повторов
    end
    # Проверка детерминированности: контрольная сумма должна быть
    # битово-идентична для всех P и всех повторов.
    for c in all_checksums
        @assert c == all_checksums[1] "контрольная сумма не битово-идентична для разных P / повторов"
    end
    checksum = all_checksums[1]

    # --- наивные демо для книги (детерминированные схемы биссектирования) ---
    h_wrong = naive_wrong_switch(z[4])
    h_bc = naive_bang_coast()

    println("checksum     = ", @sprintf("%.11f", checksum))
    println("naive_wrong_switch_loss = ", @sprintf("%.6e", x3e[1] - h_wrong))
    println("naive_bangcoast_loss    = ", @sprintf("%.6e", x3e[1] - h_bc))

    t1m = med[1]
    for P in Ps
        @printf "P=%d  t=%.3fs  speedup=%.2fx\n" P med[P] t1m / med[P]
    end

    write_summary_json("summary.json", x3e[1], z, x2e[2], Ts_entry, Ts_exit,
                       diag.maxH, diag.maxsig_bang, diag.maxsig_sing,
                       diag.maxsig_coast, checksum, med)
end

# Режим бенчмарка: bench_parallel.jl определяет BENCH_INCLUDE = true перед
# включением этого файла, поэтому вызов main() на верхнем уровне там
# пропускается (прямой запуск и ноутбук Engee не затронуты).
if !@isdefined(BENCH_INCLUDE)
    main()
end
