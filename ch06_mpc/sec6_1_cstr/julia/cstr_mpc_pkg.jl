# Нелинейное MPC реактора CSTR с двумя состояниями через пакет ModelPredictiveControl.jl
# (v0.6.6, arXiv:2411.09764) — ДОПОЛНЕНИЕ НА ОСНОВЕ ПАКЕТА к собственной реализации
# JuMP+Ipopt из cstr_mpc.jl на том же базовом сценарии:
# x0 = (0.9, 1.0) -> (0.7, 1.15), N = 10, Ts = 0.1, 100 шагов.
# Модель предсказания — NonLinModel, у которого обновление состояния — ТА ЖЕ
# дискретизация RK4 с 4 подшагами на период управления, что и в собственной реализации,
# так что объект и прогноз используют одну номинальную модель и замкнутый контур
# номинален. Функции модели записаны в АБСОЛЮТНЫХ координатах с нулевыми
# рабочими точками (uop = yop = 0): пакет прогнозирует в отклонениях от
# uop/yop, поэтому при нулевых рабочих точках абсолютное состояние, измерение
# и уставки можно подавать в оценщик и в moveinput! напрямую.
# Соответствие дизайн-параметров (собственный критерий -> функционал пакета):
#   Q = I на (c - 0.7, T - 1.15)  ->  Mwt = [1, 1]  (поэтапные веса, ry = цель);
#   R = 0.05 на АБСОЛЮТНОЕ u    ->  Lwt = [0.05] при ru = 0
#       (пакет взвешивает ПРИРАЩЕНИЯ управления весом Nwt — положим Nwt = 0, в собственном
#       критерии подавления перемещений нет);
#   без терминального веса            ->  у пакета по умолчанию его тоже нет.
# Два честных отличия схемы пакета сохраняются и отражаются в отчете:
#   (i) поэтапные веса приходятся на прогнозы y(k+1)..y(k+Hp), тогда как
#   собственный горизонт штрафует состояния в НАЧАЛАХ периодов x(k)..x(k+N-1);
#   (ii) температурный потолок T <= 1.35 — ограничение на ПРОГНОЗИРУЕМЫЕ ВЫХОДЫ
#   yhat_max на ВСЕХ узлах прогноза Hp через setconstraint! (при
#   Cwt = Inf ограничения жесткие, как и в собственной реализации). Пакет
#   вычисляет нелинейные выходные ограничения через ForwardDiff, где
#   бесконечная граница дает NaN-частные производные (Y - Inf), поэтому
#   неактивные компоненты вместо буквальных бесконечностей несут щедрые КОНЕЧНЫЕ
#   замены +/-Inf (c в [0, 1.5], T >= 0.5).
# Оценщик — пакетный по умолчанию для NonLinModel, UnscentedKalmanFilter
# с отключенным интегральным действием (объект = модель номинально, поэтому
# астатизм не нужен); значение по умолчанию alpha = 1e-3 делает обновление
# ковариации неотрицательно-определенным в этом свободном от шума контуре, поэтому
# используется обычное alpha = 1.
# Пакет решает ОДНУ задачу НЛП на шаг (без протокола двух стартов из SPEC ch6 0);
# при бюджете Ipopt, общем с собственным кодом (tol 1e-8, max_iter 100), 100
# шагов завершаются: 75x LOCALLY_SOLVED, 21x ALMOST_LOCALLY_SOLVED, 4x
# ITERATION_LIMIT — при этом слежение остается в пределах 7e-3 от эталона.
using ModelPredictiveControl, JuMP, Ipopt, Printf
include(joinpath(@__DIR__, "cstr_mpc.jl"))   # rhs, rk4, TS, NSUB, USAT, TMAX, XB, T_END (main защищен)

# модель предсказания: дискретная f = RK4 с NSUB подшагами (как в cstr_mpc.jl),
# полное состояние измеряется -> h = тождественная; абсолютные координаты, нулевые рабочие точки
f_cstr(x, u, _) = rk4(x, u[1], TS, NSUB)     # пакет передает u как 1-вектор; rhs ждет скаляр
h_cstr(x, _)   = [x[1], x[2]]
model = NonLinModel(f_cstr, h_cstr, TS, 1, 2, 2)

estim = UnscentedKalmanFilter(model, nint_ym = 0, α = 1.0)   # без интегрального расширения
mpc = NonLinMPC(estim;
    Hp = 10, Hc = 10,                        # N = 10 свободных управлений, как в собственном коде
    Mwt = [1.0, 1.0],                        # Q = I на (c - 0.7, T - 1.15)
    Nwt = [0.0],                             # без подавления перемещений (собственный критерий)
    Lwt = [0.05],                            # R = 0.05 на абсолютное u (ru = 0)
    Cwt = Inf,                               # только жесткие ограничения, как в собственном коде
    ru  = [0.0],
    optim = JuMP.Model(optimizer_with_attributes(
        Ipopt.Optimizer, "sb" => "yes", "print_level" => 0,
        "tol" => 1e-8, "max_iter" => 100)))
# щедрые конечные замены +/-Inf для неактивной компоненты c (см. выше)
setconstraint!(mpc; umin = [-USAT], umax = [USAT], ŷmin = [0.0, 0.5], ŷmax = [1.5, TMAX])

function run_pkg(x0, nstep, outdir)
    x = Float64.(collect(x0))
    xs = zeros(nstep + 1, 2)
    us_hist = zeros(nstep)
    xs[1, :] .= x
    setstate!(mpc, copy(x))                  # оценщик стартует с измеренного состояния
    initstate!(mpc, [0.0], copy(x))          # lastu0 = 0, ковариация = P0
    for k in 1:nstep
        y = copy(x)                          # измерение полного состояния
        u = moveinput!(mpc, XB)              # ry = (0.7, 1.15), цель
        us_hist[k] = u[1]
        xs[k + 1, :] .= rk4(x, u[1], TS, NSUB)  # объект = прогноз (номинальный)
        x = xs[k + 1, :]
        updatestate!(mpc, u, y)              # обновление оценщика (после решения)
    end
    j_cl = TS * sum((xs[k, 1] - XB[1])^2 + (xs[k, 2] - XB[2])^2
                    + 0.05 * us_hist[k]^2 for k in 1:nstep)
    t_peak = maximum(xs[:, 2])
    max_u = maximum(abs.(us_hist))
    # сравнение с собственным эталоном Python в узлах периода управления
    ref = joinpath(outdir, "traj_mpc_python.csv")
    dc = dtmax = 0.0
    if isfile(ref)
        lines = collect(eachline(ref))[2:end]           # пропустить заголовок
        rows = [parse.(Float64, split(strip(l), ',')) for l in lines]
        dc   = maximum(abs(rows[k][2] - xs[k, 1]) for k in 1:min(length(rows), size(xs, 1)))
        dtmax = maximum(abs(rows[k][3] - xs[k, 2]) for k in 1:min(length(rows), size(xs, 1)))
    end
    open(joinpath(outdir, "traj_mpc_pkg_julia.csv"), "w") do f
        println(f, "time,c,T,u")
        for k in 1:nstep
            @printf(f, "%.12e,%.12e,%.12e,%.12e\n", (k - 1) * TS, xs[k, 1], xs[k, 2], us_hist[k])
        end
        @printf(f, "%.12e,%.12e,%.12e,%.12e\n", T_END, xs[nstep + 1, 1], xs[nstep + 1, 2], us_hist[nstep])
    end
    open(joinpath(outdir, "summary_mpc_pkg_julia.json"), "w") do f
        println(f, "{")
        println(f, "  \"design\": \"ModelPredictiveControl.jl NonLinMPC, RK4 4 подшага, Hp = Hc = 10, Mwt = [1, 1], Lwt = 0.05, жесткие umin/umax и yhat_max = 1.35\",")
        println(f, "  \"solver\": \"пакетный NonLinMPC (Ipopt tol 1e-8) + UnscentedKalmanFilter\",")
        @printf(f, "  \"J_closed_loop\": %.12f,\n", j_cl)
        @printf(f, "  \"T_peak\": %.12f,\n", t_peak)
        @printf(f, "  \"max_abs_u\": %.12f,\n", max_u)
        @printf(f, "  \"max_dc_vs_python\": %.3e,\n", dc)
        @printf(f, "  \"max_dT_vs_python\": %.3e\n", dtmax)
        println(f, "}")
    end
    @printf("pkg CSTR: J=%.12f Tpeak=%.6f max|u|=%.6f | vs own impl J=0.023952686255 Tpeak=1.162380 | max|dc|=%.3e max|dT|=%.3e\n",
            j_cl, t_peak, max_u, dc, dtmax)
end

if abspath(PROGRAM_FILE) == @__FILE__
    outdir = joinpath(dirname(@__DIR__), "results"); mkpath(outdir)
    run_pkg((0.9, 1.0), Int(round(T_END / TS)), outdir)
end
