# Линейное MPC тележки с маятником при ограничениях через пакет ModelPredictiveControl.jl
# (v0.6.6, arXiv:2411.09764) — ДОПОЛНЕНИЕ НА ОСНОВЕ ПАКЕТА к собственной реализации
# конденсированная QP + метод Голдфарба–Иднани из cartpole_mpc.jl на том же
# базовом сценарии: x0 = (0, 0, 0.2, 0), N = 20, Ts = 0.01, 500 шагов.
# Расчетная модель: ТА ЖЕ линеаризация в верхнем положении (M = 1, m = 0.1, l = 0.5) и
# ТА ЖЕ ZOH-дискретизация усечением Тейлора 2-го порядка, что и в собственном коде, в оболочке LinModel;
# объект — нелинейный RK4 из cartpole_mpc.jl (один шаг за период).
# Функции/матрицы модели в АБСОЛЮТНЫХ координатах с нулевыми рабочими
# точками, поэтому измеренное состояние и нулевая уставка подаются в пакет
# напрямую. Соответствие дизайн-параметров (собственный критерий -> функционал пакета):
#   Q = diag(1, 0.1, 10, 0.1) на состояния -> Mwt = [1, 0.1, 10, 0.1];
#   R = 1 на АБСОЛЮТНОЕ u -> Lwt = [1.0] при ru = 0
#       (пакет взвешивает ПРИРАЩЕНИЯ управления весом Nwt — положим Nwt = 0, в собственном
#       критерии подавления перемещений нет; равномерное масштабирование 1/Ts собственных
#       поэтапных весов Qd ~ Ts*Q, Rd = Ts*R не меняет оптимум);
#   |u| <= 10 -> жесткие границы на управление через setconstraint!.
# ЧЕСТНОЕ ОТЛИЧИЕ: в схеме пакета НЕТ терминального веса. В v0.6.6 аргумент
# Nwt взвешивает ПРИРАЩЕНИЯ управления по горизонту управления, а не терминальное
# состояние, и через публичный API терминальную стоимость присоединить нельзя;
# собственная реализация замыкает контур с решением DARE P как
# терминальным весом (J = 3.850146278, устойчиво). Без него задача бегущего
# горизонта — обычная N-этапная LQ-задача, и на этом НЕУСТОЙЧИВОМ объекте
# дизайн без терминального веса расходится — собственная реализация делает то же
# (исследование горизонта гл. 6: без терминального веса здесь расходится ЛЮБОЙ горизонт). Поэтому
# пакетный прогон ниже ТОЖЕ РАСХОДИТСЯ (граница |u| = 10 в итоге
# активна); его J отражен как измеренный и НЕ сравним с эталоном
# с терминальным P — само расхождение показывает, насколько терминальный вес
# важен на этом объекте.
# Оценщик — пакетный по умолчанию для LinModel, SteadyKalmanFilter
# с отключенным интегральным действием (астатизм здесь не нужен).
using ModelPredictiveControl, JuMP, Printf
# OSQP — (непрямая) зависимость ModelPredictiveControl; доступ через
# пространство имен пакета — ModelPredictiveControl.OSQP.Optimizer
const MPC = ModelPredictiveControl
include(joinpath(@__DIR__, "cartpole_mpc.jl"))   # rhs, rk4, linear_ab, discretize, USAT, QMAT, RVAL (main защищен)

TS_PKG = 0.01                                     # период управления, с (базовая настройка)
N_PKG = 20                                        # горизонт (прогноз и управление)
A, B = linear_ab()
Ad, Bd, _Qd, _Rd = discretize(A, B, TS_PKG)      # ZOH Тейлора-2, как в собственном коде
Bu = reshape(Bd, 4, 1)                           # LinModel требует матрицу входов

# LinModel из дискретных матриц: C = I (полное состояние измеряется), без возмущений
model = LinModel(Ad, Bu, Matrix{Float64}(I, 4, 4), zeros(4, 0), zeros(4, 0), TS_PKG, 1, 4, 4, 0)

estim = SteadyKalmanFilter(model, nint_ym = 0)   # без интегрального расширения
mpc = LinMPC(estim;
    Hp = N_PKG, Hc = N_PKG,                      # все N будущих управлений свободны, как в собственном коде
    Mwt = [1.0, 0.1, 10.0, 0.1],                 # Q = diag(1, 0.1, 10, 0.1)
    Nwt = [0.0],                                 # без подавления перемещений (собственный критерий)
    Lwt = [1.0],                                 # R = 1 на абсолютное u (ru = 0)
    Cwt = Inf,                                   # только жесткие ограничения, как в собственном коде
    ru  = [0.0],
    optim = JuMP.Model(optimizer_with_attributes(
        MPC.OSQP.Optimizer, "verbose" => false, "eps_abs" => 1e-9,
        "eps_rel" => 1e-9, "max_iter" => 200000, "polish" => true)))
setconstraint!(mpc; umin = [-USAT], umax = [USAT])

function run_pkg(phi0, nstep, outdir)
    x = [0.0, 0.0, phi0, 0.0]
    xs = zeros(nstep + 1, 4)
    us_hist = zeros(nstep)
    xs[1, :] .= x
    setstate!(mpc, copy(x))                      # оценщик стартует с измеренного состояния
    initstate!(mpc, [0.0], copy(x))              # lastu0 = 0, ковариация = P0
    for k in 1:nstep
        y = copy(x)                              # измерение полного состояния
        u = moveinput!(mpc, zeros(4))            # ry = верхнее положение в начале координат
        us_hist[k] = u[1]
        xs[k + 1, :] .= rk4(x, u[1], TS_PKG)     # объект = нелинейный RK4, шаг за период
        x = xs[k + 1, :]
        updatestate!(mpc, u, y)                  # обновление оценщика (после решения)
    end
    j_cl = sum(TS_PKG * (QMAT[1, 1] * xs[k, 1]^2 + QMAT[2, 2] * xs[k, 2]^2
                         + QMAT[3, 3] * xs[k, 3]^2 + QMAT[4, 4] * xs[k, 4]^2
                         + RVAL * us_hist[k]^2) for k in 1:nstep)
    max_u = maximum(abs.(us_hist))
    final = xs[nstep + 1, :]
    open(joinpath(outdir, "traj_mpc_pkg_julia.csv"), "w") do f
        println(f, "time,x,dotx,phi,dotphi,u")
        for k in 1:nstep
            @printf(f, "%.12e,%.12e,%.12e,%.12e,%.12e,%.12e\n",
                    (k - 1) * TS_PKG, xs[k, 1], xs[k, 2], xs[k, 3], xs[k, 4], us_hist[k])
        end
        @printf(f, "%.12e,%.12e,%.12e,%.12e,%.12e,%.12e\n",
                nstep * TS_PKG, final[1], final[2], final[3], final[4], us_hist[nstep])
    end
    open(joinpath(outdir, "summary_mpc_pkg_julia.json"), "w") do f
        println(f, "{")
        println(f, "  \"design\": \"ModelPredictiveControl.jl LinMPC, ZOH Тейлора-2 Ts = 0.01, Hp = Hc = 20, Mwt = [1, 0.1, 10, 0.1], Lwt = 1, жесткие |u| <= 10, БЕЗ терминального веса\",")
        println(f, "  \"solver\": \"пакетный LinMPC (OSQP eps 1e-9) + SteadyKalmanFilter\",")
        @printf(f, "  \"J_closed_loop\": %.12f,\n", j_cl)
        @printf(f, "  \"max_abs_u\": %.12f,\n", max_u)
        @printf(f, "  \"final_state\": [%.6e, %.6e, %.6e, %.6e],\n", final[1], final[2], final[3], final[4])
        println(f, "  \"note\": \"в схеме пакета нет терминального веса; замкнутый контур расходится, как в собственном исследовании горизонта без терминального веса; собственный расчет с терминальным P дает J = 3.850146278\"")
        println(f, "}")
    end
    @printf("pkg cartpole: J=%.9f max|u|=%.6f final phi=%.3e | vs own terminal-P impl J=3.850146278\n",
            j_cl, max_u, final[3])
end

if abspath(PROGRAM_FILE) == @__FILE__
    outdir = joinpath(dirname(@__DIR__), "results"); mkpath(outdir)
    run_pkg(0.2, Int(round(5.0 / TS_PKG)), outdir)
end
