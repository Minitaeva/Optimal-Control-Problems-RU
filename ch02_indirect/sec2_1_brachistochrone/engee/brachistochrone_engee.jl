# brachistochrone.jl — эталонная реализация разд. 2.1: непрямой метод /
# пристрелка по циклоиде для задачи о брахистохроне (Julia 1.13, только stdlib).
#
# Обычный скрипт Julia, без пакетов. Запуск:
#   julia -t 8 brachistochrone.jl
#
# Реализует разделы SPEC 1-4:
#   1. защищённый метод Ньютона для F(tau) = (tau - sin tau) - r (1 - cos tau) = 0
#      на отрезке [pi, 2*pi - 0.1] с возвратом к бисекции, восстановление
#      циклоиды и независимая проверка T* квадратурой Симпсона по tau
#      (N = 401 точка, устранимая особенность в tau = 0 обрабатывается
#      аналитическим пределом sqrt(a/g)).
#   2. Эталонные задачи: аналитическое время по хорде T_line и минимизация
#      золотым сечением пробного семейства y = y1 (x/x1)^alpha квадратурой
#      Симпсона с подстановкой x = x1 sin^2(phi), 400 панелей.
#   3. Детерминированный ансамбль Халтона(2,3) (M = 256, радикальное обращение
#      вручную); для каждого элемента — полный метод Ньютона + полная
#      оптимизация alpha* золотым сечением; checksum = sum(T*_i +
#      0.01 alpha*_i) должна быть бит-в-тождественна для всех P; P из {1,2,4,8}
#      реализуются как P порождённых задач по блокам M/P; разогрев + 3 прогона,
#      медианное_wall-время, ускорение = t(1)/t(P).
#   4. Метки вывода совпадают с реализациями на других платформах.
#
# Детерминированность: никакого ГПСЧ; контрольная сумма накапливается в
# фиксированном порядке индексов i = 1..M, независимо от числа задач P.

using Printf

# ---------------------------------------------------------------- константы
const X1 = 1.0   # координата x конечной точки B [м]
const Y1 = 0.5   # координата y конечной точки B [м], y положительна вниз
const G  = 9.81  # ускорение свободного падения [м/с^2]
const M  = 256   # размер ансамбля

# Фиксированная сетка Симпсона phi_j = j * (pi/2)/400, j = 0..400, для
# квадратуры пробного семейства; значения синуса/косинуса не зависят от alpha
# и от концов элементов, поэтому вычисляются один раз (детерминированно,
# только для чтения).
const NGRID = 400
const HGRID = (pi / 2.0) / NGRID
const SP = [sin(j * HGRID) for j in 0:NGRID]
const CP = [cos(j * HGRID) for j in 0:NGRID]

# ------------------------------------------- раздел 1: решение для циклоиды
# Приведённая краевая задача: F(tau) = (tau - sin tau) - r (1 - cos tau),
# r = x1 / y1. Защищённый метод Ньютона с нуля (без библиотечных методов
# поиска корней).
F(tau, r)  = (tau - sin(tau)) - r * (1.0 - cos(tau))
dF(tau, r) = (1.0 - cos(tau)) - r * sin(tau)

# Решает F(tau) = 0 с tau0 = pi на отрезке [pi, 2*pi - 0.1].
# Шаг Ньютона; если итерат Ньютона покидает отрезок, делается шаг бисекции.
# Остановка при |F| < 1e-13 или |dtau| < 1e-14 (максимум 100 итераций).
# Возвращает (tau_f, niter, history), где history — кортежи (k, tau_k, F(tau_k)).
function solve_tau_f(r::Float64)
    lo, hi = pi, 2.0 * pi - 0.1
    @assert F(lo, r) < 0.0 && F(hi, r) > 0.0 "отрезок должен удовлетворять F(lo) < 0 < F(hi)"
    tau = pi   # начальное приближение tau0
    hist = Tuple{Int, Float64, Float64}[(0, tau, F(tau, r))]
    niter = 0
    for k in 1:100
        tau_new = tau - F(tau, r) / dF(tau, r)
        if tau_new < lo || tau_new > hi
            tau_new = 0.5 * (lo + hi)   # возврат к бисекции (защита)
        end
        f_new = F(tau_new, r)
        if f_new < 0.0
            lo = tau_new
        else
            hi = tau_new
        end
        dtau = tau_new - tau
        tau = tau_new
        niter = k
        push!(hist, (k, tau, f_new))
        if abs(f_new) < 1e-13 || abs(dtau) < 1e-14
            break
        end
    end
    return tau, niter, hist
end

# Минимальное время спуска по восстановленной циклоиде:
#   x(tau) = a (tau - sin tau), y(tau) = a (1 - cos tau),  T* = tau_f sqrt(a/g).
function cycloid_T_star(tau_f::Float64, y1::Float64)
    a = y1 / (1.0 - cos(tau_f))
    return a, tau_f * sqrt(a / G)
end

# Независимая проверочная квадратура Симпсона времени T вдоль циклоиды,
# tau в [0, tau_f], N = 401 точка (400 панелей). Исходный подынтегральный
#   ds/v = sqrt(x'(tau)^2 + y'(tau)^2) / sqrt(2 g y(tau)),
# где x' = a (1 - cos tau), y' = a sin tau, y = a (1 - cos tau).
# ЗАМЕЧАНИЕ (устранимая особенность, намеренный учебный момент): в точке
# tau = 0 исходное отношение даёт 0/0. Аналитически sqrt(x'^2+y'^2) = 2 a sin(tau/2) и
# sqrt(2 g y) = 2 sqrt(g a) sin(tau/2), поэтому ds/v = sqrt(a/g) = const по всей
# циклоиде; поэтому в левом конце вычисляется аналитический предел sqrt(a/g), а
# исходное отношение — в каждой внутренней точке.
function cycloid_time_quad(tau_f::Float64, a::Float64)
    N = 401
    h = tau_f / (N - 1)
    s = 0.0
    for j in 0:(N - 1)
        tau = j * h
        if j == 0
            f = sqrt(a / G)   # аналитический предел исходного подынтегрального 0/0
        else
            dx = a * (1.0 - cos(tau))
            dy = a * sin(tau)
            y  = a * (1.0 - cos(tau))
            f = sqrt(dx * dx + dy * dy) / sqrt(2.0 * G * y)
        end
        w = (j == 0 || j == N - 1) ? 1 : (j % 2 == 1 ? 4 : 2)
        s += w * f
    end
    return s * h / 3.0
end

# ------------------------------------------- раздел 2: эталонные задачи
# Прямая хорда y = (y1/x1) x: аналитическое время спуска
#   T_line = sqrt( 2 x1 (1 + k^2) / (g k) ),  k = y1 / x1.
function T_line_chord(x1::Float64, y1::Float64)
    k = y1 / x1
    return sqrt(2.0 * x1 * (1.0 + k * k) / (G * k))
end

# Время спуска пробного семейства y_alpha(x) = y1 (x/x1)^alpha квадратурой
# Симпсона после подстановки x = x1 sin^2(phi), phi в [0, pi/2],
# dx = 2 x1 sin(phi) cos(phi) dphi; 400 панелей.
# Исходный подынтегральный выражение: sqrt((1 + y'^2) / (2 g y)) * dx/dphi, где
# y = y1 sin(phi)^(2 alpha), y' = (alpha y1 / x1) sin(phi)^(2 alpha - 2).
#
# ВАЖНОЕ ОТСТУПЛЕНИЕ (задокументировано): в SPEC утверждается, что после
# подстановки подынтегральный выражение «гладкое (конечное) в phi = 0 для
# любого alpha > 0». Это неверно: при alpha < 1 оно расходится как phi^(alpha - 1)
# (интегрируемо, но НЕ конечно), и тогда простая сумма Симпсона с 400 панелями
# занижает T(alpha) вплоть до нескольких 1e-2, что уводит минимум золотого
# сечения к границе поиска alpha = 0.3 и даёт T(alpha*) НИЖЕ T* —
# нарушая собственное обязательное условие SPEC «T(alpha*) должно быть немного
# ВЫШЕ T*». (При alpha >= 2 время спуска само расходится логарифмически, так что
# ни одна квадратура там не может быть верной; золотое сечение никогда не
# попадает в эту область, так как T(alpha) намного выше T*.)
#
# Поэтому для 0 < alpha < 1 особенность в конце устраняется аналитически
# ВЫЧИТАНИЕМ её точного асимптотического профиля
#   g(phi) = A cos(phi) sin(phi)^(alpha - 1),  A = 2 alpha sqrt(y1 / (2 g)),
# интеграл которого по [0, pi/2] в точности равен A/alpha = 2 sqrt(y1 / (2 g))
# (первообразная A sin(phi)^alpha / alpha). Остаток
# f - g = O(sin(phi)^(3 - 3 alpha)) гладок в phi = 0, поэтому обычная сумма
# Симпсона точна. Для alpha >= 1 используется исходный подынтегральный вид:
# берётся истинный предел в phi = 0, где он существует (0 при alpha > 1,
# конечное значение при alpha == 1, благодаря чему T(1) совпадает с
# аналитическим T_line с машинной точностью). Все соглашения фиксированы и
# детерминированы, следовательно, воспроизводимы на любой платформе, где
# применяется то же вычитание.
function T_trial(alpha::Float64, x1::Float64, y1::Float64)
    n = 400
    h = (pi / 2.0) / n
    c = alpha * y1 / x1
    if alpha < 1.0
        # Квадратура с вычитанием особенности для 0 < alpha < 1.
        A = 2.0 * alpha * sqrt(y1 / (2.0 * G))   # асимптотическая амплитуда
        s = 0.0
        for j in 0:n
            sp = SP[j + 1]
            if j == 0
                f = 0.0   # предел (f_raw - g) при phi = 0
            else
                y    = y1 * sp^(2.0 * alpha)
                dydx = c * sp^(2.0 * alpha - 2.0)
                dxdp = 2.0 * x1 * sp * CP[j + 1]
                f_raw = sqrt((1.0 + dydx * dydx) / (2.0 * G * y)) * dxdp
                f = f_raw - A * CP[j + 1] * sp^(alpha - 1.0)
            end
            w = (j == 0 || j == n) ? 1 : (j % 2 == 1 ? 4 : 2)
            s += w * f
        end
        return s * h / 3.0 + A / alpha   # прибавляем обратно аналитический интеграл g
    else
        # Простая квадратура Симпсона для alpha >= 1 (подынтегральный конечен:
        # предел 0 при alpha > 1, конечный при alpha == 1).
        s = 0.0
        for j in 0:n
            sp = SP[j + 1]
            if j == 0
                f = alpha > 1.0 ? 0.0 : 2.0 * x1 * sqrt((1.0 + c * c) / (2.0 * G * y1))
            else
                y    = y1 * sp^(2.0 * alpha)
                dydx = c * sp^(2.0 * alpha - 2.0)
                dxdp = 2.0 * x1 * sp * CP[j + 1]
                f = sqrt((1.0 + dydx * dydx) / (2.0 * G * y)) * dxdp
            end
            w = (j == 0 || j == n) ? 1 : (j % 2 == 1 ? 4 : 2)
            s += w * f
        end
        return s * h / 3.0
    end
end

# Минимизация золотым сечением f на [a, b], tol 1e-10 по ширине отрезка,
# максимум 200 итераций. Возвращает (x_min, f(x_min), niter).
function golden_section(f, a::Float64, b::Float64, tol::Float64, maxiter::Int)
    gr = (sqrt(5.0) - 1.0) / 2.0
    c = b - gr * (b - a)
    d = a + gr * (b - a)
    fc = f(c)
    fd = f(d)
    it = 0
    while (b - a) > tol && it < maxiter
        if fc < fd
            b = d; d = c; fd = fc
            c = b - gr * (b - a)
            fc = f(c)
        else
            a = c; c = d; fc = fd
            d = a + gr * (b - a)
            fd = f(d)
        end
        it += 1
    end
    x = 0.5 * (a + b)
    return x, f(x), it
end

# ------------------------------------- раздел 3: детерминированный ансамбль
# Радикальное обращение Халтона в заданном основании, реализованное вручную.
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

# Один элемент ансамбля: возмущённые концы из Халтона(2,3), индекс i = 1..M,
#   x1_i = x1 (1 + 0.1 (u_i - 0.2)),  y1_i = y1 (1 + 0.1 (v_i - 0.2)),
# затем полный защищённый метод Ньютона И полная оптимизация alpha* золотым
# сечением для этого элемента. Возвращает (T*_i, alpha*_i).
function member_solve(i::Int)
    u = radical_inverse(i, 2)
    v = radical_inverse(i, 3)
    x1i = X1 * (1.0 + 0.1 * (u - 0.2))
    y1i = Y1 * (1.0 + 0.1 * (v - 0.2))
    r = x1i / y1i
    tau_f, _, _ = solve_tau_f(r)
    _, Tstar = cycloid_T_star(tau_f, y1i)
    alpha_opt, _, _ = golden_section(al -> T_trial(al, x1i, y1i), 0.3, 3.0, 1e-10, 200)
    return Tstar, alpha_opt
end

# Запуск всего ансамбля с P независимыми порождёнными задачами по блокам M/P
# (M делится на все P из {1,2,4,8}). Каждый элемент вычисляется
# независимо; контрольная сумма затем накапливается в фиксированном порядке
# индексов i = 1..M, поэтому результат бит-в-тождественен для каждого P
# (нет гонок по порядку редукции).
function run_ensemble(P::Int)
    Tstars = Vector{Float64}(undef, M)
    alphas = Vector{Float64}(undef, M)
    chunk = M ÷ P
    tasks = Vector{Task}(undef, P)
    for p in 1:P
        tasks[p] = Threads.@spawn begin
            for i in ((p - 1) * chunk + 1):(p * chunk)
                Tstars[i], alphas[i] = member_solve(i)
            end
        end
    end
    fetch.(tasks)
    checksum = 0.0
    for i in 1:M
        checksum += Tstars[i] + 0.01 * alphas[i]
    end
    return checksum
end

# ------------------------------------------------------------- раздел 4: ввод-вывод
fmt(x::Float64) = @sprintf("%.12g", x)

function main()
    println("=== Брахистохрона: непрямой метод / пристрелка по циклоиде (разд. 2.1) ===")
    println("базовая задача: x1=1.0 y1=0.5 g=9.81")

    # --- раздел 1: базовая задача ---
    r = X1 / Y1
    tau_f, niter, hist = solve_tau_f(r)
    a, Tstar = cycloid_T_star(tau_f, Y1)
    Tquad = cycloid_time_quad(tau_f, a)

    println("tau_f        = ", fmt(tau_f))
    println("a            = ", fmt(a))
    println("T_star       = ", fmt(Tstar))
    println("|F(tau_f)|   = ", fmt(abs(F(tau_f, r))))
    println("x(tf)-x1     = ", fmt(a * (tau_f - sin(tau_f)) - X1))
    println("y(tf)-y1     = ", fmt(a * (1.0 - cos(tau_f)) - Y1))
    println("T_quad       = ", fmt(Tquad), "   (независимая проверка по Симпсону)")

    # --- раздел 2: эталонные задачи ---
    Tline = T_line_chord(X1, Y1)
    alpha_opt, Topt, _ = golden_section(al -> T_trial(al, X1, Y1), 0.3, 3.0, 1e-10, 200)
    println("T_line       = ", fmt(Tline))
    println("T_line/T_star= ", fmt(Tline / Tstar))
    println("alpha*       = ", fmt(alpha_opt), "  T(alpha*) = ", fmt(Topt), "  (выше T_star)")
    println("newton_iters = ", niter)

    # История итераций Ньютона для базовой задачи -> график сходимости.
    open("newton_history.csv", "w") do io
        println(io, "k,tau,F")
        for (k, tau, fv) in hist
            println(io, k, ",", @sprintf("%.17e", tau), ",", @sprintf("%.17e", fv))
        end
    end

    # Пробное семейство на сетке alpha = 0.4, 0.5, ..., 2.0 (17 значений).
    open("trial_family.csv", "w") do io
        println(io, "alpha,T")
        for j in 0:16
            al = 0.4 + 0.1 * j
            println(io, @sprintf("%.17e", al), ",", @sprintf("%.17e", T_trial(al, X1, Y1)))
        end
    end

    # --- раздел 3: параллельный ансамбль, протокол замера времени ---
    # Сначала один небольшой разогрев (не замеряется).
    run_ensemble(8)

    Ps = (1, 2, 4, 8)
    med = Dict{Int, Float64}()
    all_checksums = Float64[]
    for P in Ps
        ts = Float64[]
        for _ in 1:3
            t0 = time_ns()
            c = run_ensemble(P)
            push!(ts, (time_ns() - t0) / 1e9)
            push!(all_checksums, c)
        end
        sort!(ts)
        med[P] = ts[2]   # медиана из 3 прогонов
    end
    # Проверка детерминированности: контрольная сумма должна быть
    # бит-в-тождественна для всех P и всех повторов (она накапливается в
    # фиксированном порядке элементов).
    for c in all_checksums
        @assert c == all_checksums[1] "контрольная сумма не бит-в-тождественна для разных P / повторов"
    end
    checksum = all_checksums[1]

    println("ensemble: M=256 checksum = ", @sprintf("%.12e", checksum),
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
