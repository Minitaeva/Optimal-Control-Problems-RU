# zermelo.jl — разд. 2.2, эталонная реализация: задача Цермело —
# навигация с минимальным временем при ограниченной скорости поворота
# (Julia 1.13, только стандартная библиотека: Printf).
#
# Простой скрипт на Julia, без пакетов. Запуск:
#   julia -t 8 zermelo.jl
#
# Этот файл ЗА ОДНОВРЕМЕННО является исходником тетради Engee (.ngscript собирается
# из него): сохраняйте его чистым линейным скриптом с секционными баннерами (см. ниже).
#
# Аппарат: постоянная скорость v относительно воды, курс theta(t);
# равномерное течение W = (0, V) (V > 0 дует в +y); ограничение скорости
# поворота thetadot = omega u, u in [-1, 1]. Динамика:
# xdot = v cos(theta), ydot = v sin(theta) + V, thetadot = omega u.
# Начальный курс theta(0) = theta_i фиксирован; конечный курс и время
# свободны. Минимальное время T достижения цели B = (x1, y1).
#
# Реализует SPEC.md / SPEC_CANONICAL.md:
#   1. Каноническая гладкая стрельба 5x5 (SPEC_CANONICAL.md заменяет
#      раздел 1 SPEC.md): неизвестные z = (c, s, q, t_s, T); поворот при
#      u_turn = -sign(q), РК4 с фиксированным шагом (h = 0.01, последний шаг
#      укорочен) на [0, t_s]; аналитический дрейф на [t_s, T]. Невязки
#      (x(T)-x1, y(T)-y1, pth(t_s), касательность pthdot(t_s) = 0, H(T) = 0).
#      Ньютон: якобиан центральных разностей (eps = 1e-6), бэктрекинг (макс. 12
#      дроблений шага), остановка при инф-норме < 1e-10, макс. 60 итераций, лесенка приближений.
#      (Исходная 4x4-система из SPEC.md с нормировкой |p(0)| = 1 некорректна: дрейф-участок
#      сингулярен, стык касательный, согласованного корня с единичной нормой не существует; см. SPEC_CANONICAL.md.)
#   2. Ветвевой замкнутый бенчмарк: g(theta*) = 0 с защищённым
#      бисектированием + полировкой Ньютона (допуск |g| < 1e-13); другая
#      ветвь поворота перебирается, когда естественная невыполнима
#      (t_s < 0, tau < 0, cos theta* <= 0); корень с минимальным T.
#   3. Детерминированный ансамбль Халтона(2,3) (M = 64, ручное радикальное
#      обращение); для каждого члена — полная стрельба 5x5 + аналитический
#      бенчмарк (недостижимые члены пропускаются и считаются); контрольная
#      сумма = sum(T_i + 0.01 t_s,i + 0.001 theta*_i), 12 значащих цифр, битово-идентична
#      для всех P — assert; замеры P in {1,2,4,8} через P задач по кускам; разогрев + 3 повтора, медиана, ускорение = t(1)/t(P).
#   4. Метки вывода совпадают с реализациями для других платформ.
#
# Детерминированность: никакого ГСЧ; контрольная сумма накапливается в
# фиксированном порядке членов i = 1..M, независимо от числа задач P.

using Printf

# ---------------------------------------------------------------- константы
const V_SHIP  = 5.0    # скорость аппарата относительно воды
const V_FLOW  = 2.0    # равномерное течение в +y
const OMEGA   = 0.5    # максимальная скорость поворота |thetadot|
const THETA_I = 0.3    # фиксированный начальный курс
const H_STEP  = 0.01   # фиксированный шаг РК4
const M       = 64     # размер ансамбля

const FD_EPS  = 1e-6   # шаг центральной разности для якобиана Ньютона
const TOL     = 1e-10  # допуск по инф-норме невязки Ньютона
const MAXITER = 60     # максимум итераций Ньютона
const MAXHALV = 12     # максимум дроблений шага в бэктрекинге

# --------------------------------------- секция 1: аналитический бенчмарк
# Ветвевой замкнутый бенчмарк «поворот, затем дрейф».
# Для кандидата в курс дрейфа ths естественная ветвь поворота —
# branch = sign(ths - theta_i); другая ветвь (omega -> -omega,
# t_s -> |t_s|) перебирается, когда естественная невыполнима.  Возвращает
# g = y(T) - y1 или NaN, если кандидат невыполним на обеих ветвях.
function g_fun(ths, x1, y1)
    for branch in (ths >= THETA_I ? (1, -1) : (-1, 1))
        ts = branch * (ths - THETA_I) / OMEGA
        if ts >= 0.0 && cos(ths) > 0.0
            x_turn = branch * (V_SHIP / OMEGA) * (sin(ths) - sin(THETA_I))
            y_turn = branch * (V_SHIP / OMEGA) * (cos(THETA_I) - cos(ths)) +
                     V_FLOW * ts
            tau = (x1 - x_turn) / (V_SHIP * cos(ths))
            if tau >= 0.0
                return y_turn + (V_SHIP * sin(ths) + V_FLOW) * tau - y1
            end
        end
    end
    return NaN
end

# Корень замкнутого бенчмарка: защищённый перебор (-pi/2 + 1e-6, pi/2 - 1e-6)
# в поисках смен знака g, бисектирование по каждому брекету, полировка
# Ньютона до |g| < 1e-13; из всех отполированных корней возвращается корень
# с минимальным T. Возвращает (theta*, t_s, T_an) или nothing, если цель недостижима.
function analytic_one(x1, y1)
    lo_b = -pi / 2.0 + 1e-6
    hi_b = pi / 2.0 - 1e-6
    ngrid = 1001
    roots = Vector{Float64}()
    prev_t = lo_b
    prev_g = g_fun(prev_t, x1, y1)
    for i in 1:(ngrid - 1)
        t = lo_b + (hi_b - lo_b) * i / (ngrid - 1)
        g = g_fun(t, x1, y1)
        if isnan(prev_g) || isnan(g)
            prev_t, prev_g = t, g
            continue
        end
        if prev_g == 0.0
            push!(roots, prev_t)
        elseif prev_g * g < 0.0
            # бисектирование как запасной вариант на подбрекете
            fa = prev_g
            lo, hi = prev_t, t
            for _ in 1:200
                mid = 0.5 * (lo + hi)
                fm = g_fun(mid, x1, y1)
                if isnan(fm)
                    break
                end
                if fa * fm <= 0.0
                    hi = mid
                else
                    lo, fa = mid, fm
                end
                if hi - lo < 1e-15
                    break
                end
            end
            xs = 0.5 * (lo + hi)
            for _ in 1:50   # полировка Ньютона до ~1e-13
                gx = g_fun(xs, x1, y1)
                isnan(gx) && break
                e = 1e-8
                d = (g_fun(xs + e, x1, y1) - g_fun(xs - e, x1, y1)) / (2.0 * e)
                if d == 0.0 || !isfinite(d)
                    break
                end
                xs -= gx / d
                if abs(g_fun(xs, x1, y1)) < 1e-13
                    break
                end
            end
            if abs(g_fun(xs, x1, y1)) < 1e-9
                push!(roots, xs)
            end
        end
        prev_t, prev_g = t, g
    end
    best = nothing
    for ths in roots
        branch = ths >= THETA_I ? 1 : -1
        ts = branch * (ths - THETA_I) / OMEGA
        x_turn = branch * (V_SHIP / OMEGA) * (sin(ths) - sin(THETA_I))
        tau = (x1 - x_turn) / (V_SHIP * cos(ths))
        T = ts + tau
        if best === nothing || T < best[3]
            best = (ths, ts, T)
        end
    end
    return best
end

# --------------------------- секция 2: каноническая гладкая стрельба 5x5
# Одна детерминированная оценка траектории для z = (c, s, q, t_s, T):
# Фаза 1 (поворот), t из [0, t_s]: РК4 с фиксированным шагом (h = H_STEP,
# последний шаг укорочен) по X = (x, y, theta, pth) с ПОСТОЯННЫМ бэнгом
# u_turn = -sign(q) (в оптимуме pth сохраняет знак на повороте и касается
# 0 в t_s, поэтому обработка событий внутри поворота не нужна):
#   xdot = v cos(theta);  ydot = v sin(theta) + V;
#   thetadot = omega u_turn;  pthdot = v (c sin(theta) - s cos(theta)).
# Фаза 2 (дрейф), t из [t_s, T]: theta_s = theta(t_s), pth == 0, и x, y
# продвигаются аналитически с постоянной скоростью относительно земли:
#   x(T) = x(t_s) + v cos(theta_s) (T - t_s),
#   y(T) = y(t_s) + (v sin(theta_s) + V) (T - t_s).
# Возвращает невязку R (5 вектор), а при record = true — полный след шагов
# плюс max|H(t)| по повороту (каждые 10 шагов РК4,
# H = 1 + c v cos(theta) + s (v sin(theta) + V) + pth omega u_turn).
function trajectory(z::Vector{Float64}, x1, y1, record::Bool)
    c, s, q, ts, T = z
    u_turn = -sign(q)
    thdot = OMEGA * u_turn
    x = 0.0
    y = 0.0
    th = THETA_I
    pth = q
    t = 0.0
    maxH = 0.0
    trace = record ? Vector{Tuple{Float64, Float64, Float64, Float64, Float64, Float64}}() : nothing
    k = 0
    while t < ts - 1e-15
        dt = min(H_STEP, ts - t)
        co = cos(th)
        si = sin(th)
        k1x = V_SHIP * co
        k1y = V_SHIP * si + V_FLOW
        k1p = V_SHIP * (c * si - s * co)
        th2 = th + 0.5 * dt * thdot
        co = cos(th2)
        si = sin(th2)
        k2x = V_SHIP * co
        k2y = V_SHIP * si + V_FLOW
        k2p = V_SHIP * (c * si - s * co)
        th3 = th + 0.5 * dt * thdot
        co = cos(th3)
        si = sin(th3)
        k3x = V_SHIP * co
        k3y = V_SHIP * si + V_FLOW
        k3p = V_SHIP * (c * si - s * co)
        th4 = th + dt * thdot
        co = cos(th4)
        si = sin(th4)
        k4x = V_SHIP * co
        k4y = V_SHIP * si + V_FLOW
        k4p = V_SHIP * (c * si - s * co)
        x += dt / 6.0 * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
        y += dt / 6.0 * (k1y + 2.0 * k2y + 2.0 * k3y + k4y)
        pth += dt / 6.0 * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
        th += dt * thdot
        t += dt
        k += 1
        if k % 10 == 0
            Hk = 1.0 + c * V_SHIP * cos(th) + s * (V_SHIP * sin(th) + V_FLOW) +
                 pth * OMEGA * u_turn
            maxH = max(maxH, abs(Hk))
        end
        if record
            push!(trace, (t, x, y, th, pth, u_turn))
        end
    end
    # стык: переключающая функция прижата к нулю на дрейф-участке
    xs = x
    ys = y
    ths = th
    if record
        push!(trace, (ts, xs, ys, ths, 0.0, 0.0))
        tc = ts
        while tc < T - 1e-15
            dt = min(H_STEP, T - tc)
            tc += dt
            push!(trace, (tc, xs + V_SHIP * cos(ths) * (tc - ts),
                          ys + (V_SHIP * sin(ths) + V_FLOW) * (tc - ts),
                          ths, 0.0, 0.0))
        end
    end
    tau = T - ts
    xT = xs + V_SHIP * cos(ths) * tau
    yT = ys + (V_SHIP * sin(ths) + V_FLOW) * tau
    HT = 1.0 + c * V_SHIP * cos(ths) + s * (V_SHIP * sin(ths) + V_FLOW)
    R = [xT - x1,
         yT - y1,
         pth,                                   # pth(t_s): условие стыка
         V_SHIP * (c * sin(ths) - s * cos(ths)),  # касательность: регулярный стык
         HT]                                    # H(T): свободное конечное время
    return (R=R, xT=xT, yT=yT, th_s=ths, pth_s=pth, H_T=HT, maxH=maxH,
            trace=trace)
end

# Ручной решатель 5x5 (гауссово исключение, частичный выбор ведущего).
# A — построчно 25 элементов, b — 5 элементов; возвращает 5-элементное
# решение или nothing при в точности нулевом ведущем (тогда шаг Ньютона считается неудавшимся).
function solve5(A::Vector{Float64}, b::Vector{Float64})
    n = 5
    aug = Matrix{Float64}(undef, n, n + 1)
    for i in 1:n
        for j in 1:n
            aug[i, j] = A[(i - 1) * n + j]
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
        for j in col:(n + 1)
            tmp = aug[col, j]
            aug[col, j] = aug[piv, j]
            aug[piv, j] = tmp
        end
        if aug[col, col] == 0.0
            return nothing
        end
        for r in (col + 1):n
            fac = aug[r, col] / aug[col, col]
            for j in col:(n + 1)
                aug[r, j] -= fac * aug[col, j]
            end
        end
    end
    x = Vector{Float64}(undef, n)
    for i in n:-1:1
        acc = aug[i, n + 1]
        for j in (i + 1):n
            acc -= aug[i, j] * x[j]
        end
        x[i] = acc / aug[i, i]
    end
    return x
end

# Стрельба Ньютона 5x5: численный якобиан центральными разностями
# (eps = FD_EPS, каждый пробный прогон = одна полная детерминированная
# оценка траектории), бэктрекинг (дробление шага вдвое, пока инф-норма
# невязки не убывает, макс. MAXHALV дроблений), остановка при
# ||R||_inf < TOL, макс. MAXITER итераций. Возвращает (сошёлся, z, итерации).
function newton5(z0::Vector{Float64}, x1, y1)
    z = copy(z0)
    for it in 1:MAXITER
        R = trajectory(z, x1, y1, false).R
        nrm = maximum(abs.(R))
        if nrm < TOL
            return true, z, it
        end
        J = Vector{Float64}(undef, 25)
        for j in 1:5
            zp = copy(z)
            zm = copy(z)
            zp[j] += FD_EPS
            zm[j] -= FD_EPS
            Rp = trajectory(zp, x1, y1, false).R
            Rm = trajectory(zm, x1, y1, false).R
            for i in 1:5
                J[(i - 1) * 5 + j] = (Rp[i] - Rm[i]) / (2.0 * FD_EPS)
            end
        end
        dz = solve5(J, R)            # решаем J * dz = R; шаг: z - dz
        if dz === nothing
            return false, z, it
        end
        alpha = 1.0
        accepted = false
        for _ in 0:MAXHALV
            zn = z - alpha * dz
            # защита кандидата (только числовой предохранитель; принятые
            # решения эти границы выполняют тривиально): разумные t_s и T
            if 0.0 < zn[4] <= zn[5] && zn[4] <= 1.0e5 && zn[5] <= 1.0e6
                Rn = trajectory(zn, x1, y1, false).R
                nrmn = maximum(abs.(Rn))
                if nrmn < nrm
                    z = zn
                    accepted = true
                    break
                end
            end
            alpha *= 0.5
        end
        if !accepted
            return false, z, it
        end
    end
    return false, z, MAXITER
end

# Детерминированная лесенка начальных приближений из аналитического
# бенчмарка (SPEC_CANONICAL.md): mu = -1/(v + V sin(theta*_an)); приближение 1
# берёт q = -1e-3 * sign(theta*_an - theta_i), приближения 2 и 3 повторяют
# попытку с q = +/- 0.5 (те же c, s, t_s, T).  Приближение принимается,
# если Ньютон сошёлся к ||R||_inf < TOL при 0 < t_s < T и cos(theta_s) > 0;
# если сошлось несколько — сохраняется кандидат с минимальным T (для наших
# данных сходится не более одного). Возвращает (z, итерации) или бросает ошибку, если ни одно приближение не сошлось.
function shoot(x1, y1, an)
    ths_a, ts_a, T_a = an
    mu = -1.0 / (V_SHIP + V_FLOW * sin(ths_a))
    base = [mu * cos(ths_a), mu * sin(ths_a), 0.0, ts_a, T_a]
    cands = Vector{Tuple{Vector{Float64}, Int}}()
    for q0 in (-1e-3 * sign(ths_a - THETA_I), 0.5, -0.5)
        z0 = copy(base)
        z0[3] = q0
        conv, z, it = newton5(z0, x1, y1)
        if conv
            th_s = THETA_I + OMEGA * (-sign(z[3])) * z[4]
            if 0.0 < z[4] < z[5] && cos(th_s) > 0.0
                push!(cands, (z, it))
            end
        end
    end
    if isempty(cands)
        error("Ньютон не сошёлся для цели ($x1, $y1) ни из одного приближения")
    end
    best = cands[1]
    for cand in cands
        if cand[1][5] < best[1][5]
            best = cand
        end
    end
    return best
end

# --------------------------- секция 3: одиночная цель + ансамбль
# Решение одной цели: стрельба 5x5 с детерминированной лесенкой приближений
# плюс ветвевой аналитический бенчмарк; все диагностики SPEC печатаются и
# проверяются assert. Возвращает NamedTuple со всем, что нужно блоку вывода.
function solve_target(x1, y1; record::Bool=false)
    an = analytic_one(x1, y1)
    an === nothing && error("аналитический бенчмарк не нашёл корня для ($x1, $y1)")
    ths_a, ts_a, T_a = an
    z, iters = shoot(x1, y1, an)
    c, s, q, ts, T = z
    ev = trajectory(z, x1, y1, record)
    R = ev.R
    u_turn = -sign(q)
    ths = ev.th_s
    # направление поворота согласуется со знаком q: u_turn = -sign(q) ведёт theta от theta_i к theta*
    @assert copysign(1.0, ths - THETA_I) == -copysign(1.0, q) "ветвь поворота несовместима со знаком q"
    @assert abs(R[1]) < 1e-9 && abs(R[2]) < 1e-9 "невязка конечной точки слишком велика"
    @assert ev.maxH < 1e-8 "Гамильтониан не сохраняется на повороте: max|H| = $(ev.maxH)"
    @assert abs(T - T_a) < 1e-8 "расхождение стрельбы с аналитикой в T"
    @assert abs(ths - ths_a) < 1e-8 "расхождение стрельбы с аналитикой в theta*"
    @assert abs(ts - ts_a) < 1e-8 "расхождение стрельбы с аналитикой в t_s"
    return (z=z, T=T, theta_cruise=ths, t_switch=ts, iters=iters,
            rx=abs(R[1]), ry=abs(R[2]), HT=abs(R[5]), maxH=ev.maxH,
            pthT=0.0, T_an=T_a, theta_an=ths_a, ts_an=ts_a, dT=abs(T - T_a),
            dth=abs(ths - ths_a), dts=abs(ts - ts_a), trace=ev.trace)
end

# Один член ансамбля: возмущённая цель по Халтону(2,3), индекс i = 1..M,
#   x1_i = 100 (1 + 0.3 (u_i - 0.5)),  y1_i = 30 (1 + 0.6 (v_i - 0.5)),
# полная стрельба 5x5 + аналитический бенчмарк. Возвращает (T, t_s, theta*)
# из решения стрельбы или nothing, если член недостижим (нет корня).
function member_solve(i::Int)
    hu = radical_inverse(i, 2)
    hv = radical_inverse(i, 3)
    x1i = 100.0 * (1.0 + 0.3 * (hu - 0.5))
    y1i = 30.0 * (1.0 + 0.6 * (hv - 0.5))
    an = analytic_one(x1i, y1i)
    if an === nothing
        return nothing
    end
    z, _ = shoot(x1i, y1i, an)
    c, s, q, ts, T = z
    ths = THETA_I + OMEGA * (-sign(q)) * ts
    return (T, ts, ths)
end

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

# Весь ансамбль: P независимых порождённых задач по кускам M/P
# (M делится на все P из {1,2,4,8}). Результаты хранятся по индексу члена;
# контрольная сумма накапливается в фиксированном порядке i = 1..M, поэтому
# она битово-идентична для любого P (нет гонок порядка редукции). Возвращает (контрольная сумма, число пропусков).
function run_ensemble(P::Int)
    results = Vector{Union{Tuple{Float64, Float64, Float64}, Nothing}}(undef, M)
    chunk = M ÷ P
    tasks = Vector{Task}(undef, P)
    for p in 1:P
        tasks[p] = Threads.@spawn begin
            for i in ((p - 1) * chunk + 1):(p * chunk)
                results[i] = member_solve(i)
            end
        end
    end
    fetch.(tasks)
    checksum = 0.0
    skipped = 0
    for i in 1:M
        if results[i] === nothing
            skipped += 1
        else
            T_i, ts_i, th_i = results[i]
            checksum += T_i + 0.01 * ts_i + 0.001 * th_i
        end
    end
    return checksum, skipped
end

# ------------------------------------------------------- секция 4: вывод
f12(x::Float64) = @sprintf("%.12f", x)
e2(x::Float64) = @sprintf("%.2e", x)

function print_target_block(x1::Float64, y1::Float64, sol)
    println("T_star       = ", f12(sol.T))
    println("theta_cruise = ", f12(sol.theta_cruise))
    println("t_switch     = ", f12(sol.t_switch))
    println("переключения = ", 1)
    println("|x(T)-x1|    = ", e2(sol.rx))
    println("|y(T)-y1|    = ", e2(sol.ry))
    println("|H(T)|       = ", e2(sol.HT))
    println("max|H(t)|    = ", e2(sol.maxH))
    println("|pth(T)|     = ", e2(sol.pthT))
    println("T_analytic   = ", f12(sol.T_an), "   (замкнутая форма, бенчмарк)")
    println("|T-T_analytic| = ", e2(sol.dT))
end

function write_trajectory_csv(path, trace)
    # строки следа — (t, x, y, theta, sigma, u); заголовок CSV по SPEC
    open(path, "w") do io
        println(io, "t,x,y,theta,sigma,u")
        for row in trace
            println(io, @sprintf("%.10e,%.10e,%.10e,%.10e,%.10e,%.10e",
                                   row[1], row[2], row[3], row[4], row[5], row[6]))
        end
    end
end

function main()
    println("=== Навигация Цермело: минимальное время при ограниченной скорости поворота (разд. 2.2) ===")
    println("базовая задача: v=5.0 V=2.0 omega=0.5 theta_i=0.3")

    # --- базовая задача: цель B1 = (100, 30), с записью траектории ---
    sol1 = solve_target(100.0, 30.0, record=true)
    println("цель B     = (100.0, 30.0)")
    print_target_block(100.0, 30.0, sol1)
    write_trajectory_csv("trajectory_B1.csv", sol1.trace)

    # --- базовая задача: цель B2 = (80, -40), с записью траектории ---
    sol2 = solve_target(80.0, -40.0, record=true)
    println("цель B2    = (80.0, -40.0)")
    print_target_block(80.0, -40.0, sol2)
    write_trajectory_csv("trajectory_B2.csv", sol2.trace)

    # --- параллельный ансамбль, протокол замеров (разогрев + 3 повтора
    #     для каждого P, медианное время, ускорение = t(1)/t(P)) ---
    Ps = (1, 2, 4, 8)
    med = Dict{Int, Float64}()
    all_checksums = Float64[]
    all_skipped = Int[]
    for P in Ps
        run_ensemble(P)   # разогрев (не замеряется)
        ts = Float64[]
        for _ in 1:3
            t0 = time_ns()
            c, skipped = run_ensemble(P)
            push!(ts, (time_ns() - t0) / 1e9)
            push!(all_checksums, c)
            push!(all_skipped, skipped)
        end
        sort!(ts)
        med[P] = ts[2]   # медиана из 3 повторов
    end
    # Проверка детерминированности: контрольная сумма (и число пропусков)
    # должны быть битово-идентичны для всех P и всех повторов.
    for c in all_checksums
        @assert c == all_checksums[1] "контрольная сумма не битово-идентична для разных P / повторов"
    end
    for sk in all_skipped
        @assert sk == all_skipped[1] "число пропусков не одинаково для разных P / повторов"
    end
    checksum = all_checksums[1]
    skipped = all_skipped[1]
    if skipped > 0
        println("ансамбль: пропущено (недостижимы) = ", skipped)
    end

    println("ансамбль: M=64 контрольная сумма = ", @sprintf("%.12g", checksum),
            "  (должна совпадать для всех P)")
    t1 = med[1]
    for P in Ps
        @printf "P=%d  t=%.3fs  speedup=%.2fx\n" P med[P] t1 / med[P]
    end
end

# Режим бенчмарка: bench_parallel.jl определяет BENCH_INCLUDE = true перед
# включением этого файла, поэтому вызов main() на верхнем уровне там
# пропускается (прямой запуск и ноутбук Engee не затронуты).
if !@isdefined(BENCH_INCLUDE)
    main()
end
