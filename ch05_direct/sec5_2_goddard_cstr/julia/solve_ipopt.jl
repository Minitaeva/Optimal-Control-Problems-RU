# Производственные решения JuMP + Ipopt (гибридный протокол, _work/ch05/SPEC.md 0).
# Подъем Годдара С фазовым ограничением скоростного напора (трапеция N=400,
# свободное tf) и маневр CSTR (0.9,1.0) -> (0.63,1.20) с АКТИВНЫМ T <= 1.35
# (трапеция N=120, tf = 4 с; история переработки в python/goddard_cstr.py -
# промежуточные цели были тривиальны по дрейфу или LOCALLY_INFEASIBLE, а из
# равновесного старта (0.7,1.15) потолок T <= 1.35 вообще не может связаться), обе модели
# В ТОЧНОСТИ как в гл. 2 разд. 2.3 / гл. 3 разд. 3.3. Включен запуск Годдара без
# ограничения как перекрестная проверка по съемочному эталону гл. 2.
# Уменьшенный режим: julia solve_ipopt.jl 30 решает оба НЛП при N = 30 для
# сравнения с собственным движком (протокол sec5_2, тот же уменьшенный размер).
using JuMP, Ipopt, Printf, DelimitedFiles
const MOI = JuMP.MOI

# q_max = 0.95 * max_t q вдоль съемочной траектории гл. 2, вычислен ОДИН РАЗ из
# Repository/ch02_indirect/sec2_3_goddard/python/trajectory.csv (столбцы h, v):
# max_t q = 3.73461370691811e-4 -> q_max = 3.5478830215722045e-4 (АКТИВНО по построению).
const QMAX = 3.5478830215722045e-4
const C0 = 0.9; const T0S = 1.0; const CF = 0.63; const TFS = 1.20
const TF_CSTR = 4.0; const TMAX = 1.35; const USAT = 0.4
const H_SHOOT = 1.0128369183192143   # съемочный эталон h(tf*) из гл. 2

function goddard_rhs(x, T)
    h, v, m = x
    D = 310.0*v^2*exp(-500.0*(h-1.0))
    [v, (T-D)/m - 1.0/h^2, -T/0.5]
end
function cstr_rhs(x, u)
    c, T = x
    r = (3.0/7.0)*c*exp(3.0*(1.0/1.15 - 1.0/T))
    [1.0-c-r, 1.0-T+0.5*r+u]
end

function lininterp(t, y, tq)
    out = zeros(length(tq))
    for (j, tv) in enumerate(tq)
        if tv <= t[1]; out[j] = y[1]; continue; end
        if tv >= t[end]; out[j] = y[end]; continue; end
        k = 1
        while t[k+1] < tv; k += 1; end
        w = (tv - t[k])/(t[k+1]-t[k])
        out[j] = y[k] + w*(y[k+1]-y[k])
    end
    out
end

# начальное приближение для Годдара из съемочной траектории гл. 2 (интерполяция на узлы)
function goddard_guess(N)
    here = dirname(@__DIR__)
    csv = joinpath(here, "..", "..", "ch02_indirect", "sec2_3_goddard",
                   "python", "trajectory.csv")
    d = readdlm(csv, ',', Float64; header=true)[1]
    tf0 = d[end, 1]
    tk = collect(range(0.0, tf0, length=N+1))
    gxs = hcat(lininterp(d[:, 1], d[:, 2], tk), lininterp(d[:, 1], d[:, 3], tk),
               lininterp(d[:, 1], d[:, 4], tk), lininterp(d[:, 1], d[:, 5], tk))
    gxs, tf0
end

function base_model()
    m = Model(Ipopt.Optimizer)
    set_optimizer_attribute(m, "print_level", 0)
    set_optimizer_attribute(m, "tol", 1e-8)
    set_optimizer_attribute(m, "constr_viol_tol", 1e-8)
    set_optimizer_attribute(m, "max_iter", 3000)
    m
end

# ---- Годдар, трапеция N, свободное tf, q <= qmax (qmax = nothing -> без ограничения)
function solve_goddard(N; qmax=QMAX)
    gxs, tf0 = goddard_guess(N)
    m = base_model()
    # явные границы tf: свободное tf в задаче максимальной высоты на самом деле
    # ограничено, но патология обращенного во времени решения (урок sec5_1)
    # требует ящик, чтобы НЛП было заведомо ограничено: 0.01 <= tf <= 5.
    @variable(m, 0.01 <= tf <= 5.0, start = tf0)
    @variable(m, x[1:N+1, 1:3])
    @variable(m, 0 <= T[1:N] <= 3.5)
    for k in 1:N+1, i in 1:3; set_start_value(x[k, i], gxs[k, i]); end
    for k in 1:N; set_start_value(T[k], gxs[k, 4]); end
    dt = tf / N
    @objective(m, Max, x[N+1, 1])
    for k in 1:N   # трапецеидальные дефекты, нормированные на 1/dt (dt = tf/N — переменная)
        @NLconstraint(m, [i=1:3], (x[k+1, i]-x[k, i])/dt ==
            0.5*(goddard_rhs(x[k, :], T[k])[i] + goddard_rhs(x[k+1, :], T[k])[i]))
    end
    @constraint(m, x[1, 1] == 1.0)
    @constraint(m, x[1, 2] == 0.0)
    @constraint(m, x[1, 3] == 1.0)
    @constraint(m, x[N+1, 3] == 0.6)
    qc = nothing
    if qmax !== nothing   # фазовое ограничение скоростного напора q(h, v) <= q_max
        qc = @NLconstraint(m, [k=1:N+1],
            0.155*x[k, 2]^2*exp(-500.0*(x[k, 1]-1.0)) <= qmax)
    end
    t0 = time(); optimize!(m); secs = time() - t0
    ok = termination_status(m) == MOI.LOCALLY_SOLVED
    xs = [value(x[k, i]) for k in 1:N+1, i in 1:3]
    Ts = [value(T[k]) for k in 1:N]
    tfv = value(tf)
    qd = qc === nothing ? Float64[] : [dual(qc[k]) for k in 1:N+1]
    (h=xs[N+1, 1], tf=tfv, ok=ok, iters=MOI.get(m, MOI.BarrierIterations()),
     seconds=secs, xs=xs, Ts=Ts, qduals=qd, term=termination_status(m))
end

# ---- CSTR, трапеция N, tf = 4 фиксировано, T <= 1.35 --------------------------
function solve_cstr(N)
    dt = TF_CSTR / N
    m = base_model()
    @variable(m, x[1:N+1, 1:2])
    @variable(m, -USAT <= u[1:N] <= USAT)
    for k in 1:N+1   # начальное приближение линейной интерполяцией, u = 0
        set_start_value(x[k, 1], C0 + (CF - C0)*(k-1)/N)
        set_start_value(x[k, 2], T0S + (TFS - T0S)*(k-1)/N)
    end
    @objective(m, Min, 0.05*dt*sum(u[k]^2 for k in 1:N))
    for k in 1:N
        @NLconstraint(m, [i=1:2], x[k+1, i]-x[k, i] ==
            dt/2*(cstr_rhs(x[k, :], u[k])[i] + cstr_rhs(x[k+1, :], u[k])[i]))
    end
    @constraint(m, x[1, 1] == C0); @constraint(m, x[1, 2] == T0S)
    @constraint(m, x[N+1, 1] == CF); @constraint(m, x[N+1, 2] == TFS)
    tc = @constraint(m, [k=1:N+1], x[k, 2] <= TMAX)   # фазовое ограничение T <= 1.35
    t0 = time(); optimize!(m); secs = time() - t0
    ok = termination_status(m) == MOI.LOCALLY_SOLVED
    xs = [value(x[k, i]) for k in 1:N+1, i in 1:2]
    us = [value(u[k]) for k in 1:N]
    J = objective_value(m)
    # то же соглашение о знаках, что для множителей Годдара: nu = -dual >= 0 при активности
    td = [-dual(tc[k]) for k in 1:N+1]
    (J=J, ok=ok, iters=MOI.get(m, MOI.BarrierIterations()), seconds=secs,
     xs=xs, us=us, Tduals=td, term=termination_status(m))
end

function results_dir()
    out = joinpath(dirname(@__DIR__), "results"); mkpath(out); out
end

function save_goddard(res, N, path, multpath)
    out = results_dir()
    dt = res.tf / N
    open(path, "w") do f
        println(f, "time,h,v,m,T,q")
        for k in 1:N
            q = 0.155*res.xs[k, 2]^2*exp(-500.0*(res.xs[k, 1]-1.0))
            @printf(f, "%.12e,%.12e,%.12e,%.12e,%.12e,%.12e\n",
                (k-1)*dt, res.xs[k, 1], res.xs[k, 2], res.xs[k, 3], res.Ts[k], q)
        end
        q = 0.155*res.xs[N+1, 2]^2*exp(-500.0*(res.xs[N+1, 1]-1.0))
        @printf(f, "%.12e,%.12e,%.12e,%.12e,%.12e,%.12e\n",
            res.tf, res.xs[N+1, 1], res.xs[N+1, 2], res.xs[N+1, 3], res.Ts[N], q)
    end
    if multpath !== nothing
        # Соглашение о знаках (книга): L = f + lam'gE - nu'(gI - s), nu >= 0, где
        # gI = q_max - q >= 0. JuMP возвращает двойственную переменную ограничения
        # (q - q_max <= 0), которая для МАКСИМИЗАЦИИ ОТРИЦАТЕЛЬНА на активной дуге,
        # поэтому nu = -dual >= 0.
        open(multpath, "w") do f
            println(f, "time,nu_q")
            for k in 1:N+1
                @printf(f, "%.12e,%.12e\n", (k-1)*dt, -res.qduals[k])
            end
        end
    end
end

function save_cstr(res, N, path, multpath)
    out = results_dir()
    dt = TF_CSTR / N
    open(path, "w") do f
        println(f, "time,c,T,u")
        for k in 1:N
            @printf(f, "%.12e,%.12e,%.12e,%.12e\n",
                (k-1)*dt, res.xs[k, 1], res.xs[k, 2], res.us[k])
        end
        @printf(f, "%.12e,%.12e,%.12e,%.12e\n",
            TF_CSTR, res.xs[N+1, 1], res.xs[N+1, 2], res.us[N])
    end
    if multpath !== nothing
        open(multpath, "w") do f
            println(f, "time,nu_T")
            for k in 1:N+1
                @printf(f, "%.12e,%.12e\n", (k-1)*dt, res.Tduals[k])
            end
        end
    end
end

function run()
    out = results_dir()
    # необязательный уменьшенный режим: julia solve_ipopt.jl 30 -> оба НЛП при N = 30
    red = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 0
    if red > 0
        rg = solve_goddard(red)
        @printf("ipopt reduced goddard N=%d: h(tf)=%.12f tf=%.12f iters=%d ok=%s\n",
            red, rg.h, rg.tf, rg.iters, rg.ok)
        save_goddard(rg, red, joinpath(out, "ipopt_goddard_reduced.csv"),
                     joinpath(out, "ipopt_goddard_reduced_qmult.csv"))
        ru = solve_goddard(red; qmax=nothing)
        @printf("ipopt reduced goddard unconstrained N=%d: h(tf)=%.12f tf=%.12f iters=%d ok=%s\n",
            red, ru.h, ru.tf, ru.iters, ru.ok)
        save_goddard(ru, red, joinpath(out, "ipopt_goddard_unconstrained_reduced.csv"),
                     nothing)
        rc = solve_cstr(red)
        @printf("ipopt reduced cstr N=%d: J=%.12f iters=%d ok=%s\n",
            red, rc.J, rc.iters, rc.ok)
        save_cstr(rc, red, joinpath(out, "ipopt_cstr_reduced.csv"),
                  joinpath(out, "ipopt_cstr_reduced_Tmult.csv"))
        open(joinpath(out, "summary_ipopt_reduced.json"), "w") do f
            println(f, "{")
            @printf(f, "  \"goddard\": {\"N\": %d, \"h_tf\": %.12f, \"tf\": %.12f, \"iters\": %d, \"ok\": %s},\n",
                red, rg.h, rg.tf, rg.iters, rg.ok ? "true" : "false")
            @printf(f, "  \"goddard_unconstrained\": {\"N\": %d, \"h_tf\": %.12f, \"tf\": %.12f, \"iters\": %d, \"ok\": %s},\n",
                red, ru.h, ru.tf, ru.iters, ru.ok ? "true" : "false")
            @printf(f, "  \"cstr\": {\"N\": %d, \"J\": %.12f, \"iters\": %d, \"ok\": %s}\n",
                red, rc.J, rc.iters, rc.ok ? "true" : "false")
            println(f, "}")
        end
        return
    end
    # ---- производство: Годдар N=400 с фазовым ограничением ---------------------
    rg = solve_goddard(400)
    nu = -rg.qduals   # соглашение о положительных множителях (см. save_goddard)
    dt400 = rg.tf / 400
    numax = maximum(nu)
    act = [k for k in 1:401 if nu[k] > 0.01*numax]   # активная дуга: nu > 1% пика
    @printf("ipopt goddard constrained N=400: h(tf)=%.12f tf=%.12f iters=%d ok=%s seconds=%.2f\n",
        rg.h, rg.tf, rg.iters, rg.ok, rg.seconds)
    @printf("  q active nodes (nu>0.01*nu_max): %d, nu_max=%.3e, arc t=[%.6f, %.6f]\n",
        length(act), numax, length(act) > 0 ? (act[1]-1)*dt400 : 0.0,
        length(act) > 0 ? (act[end]-1)*dt400 : 0.0)
    save_goddard(rg, 400, joinpath(out, "ipopt_goddard.csv"),
                 joinpath(out, "ipopt_goddard_qmult.csv"))
    # ---- перекрестная проверка: Годдар N=400 без ограничения -------------------
    ru = solve_goddard(400; qmax=nothing)
    @printf("ipopt goddard unconstrained N=400: h(tf)=%.12f tf=%.12f iters=%d ok=%s seconds=%.2f\n",
        ru.h, ru.tf, ru.iters, ru.ok, ru.seconds)
    @printf("vs ch2 shooting h*=%.16f: unconstrained diff=%.3e; constrained below unconstrained: %s\n",
        H_SHOOT, abs(ru.h - H_SHOOT), rg.h < ru.h)
    # ---- производство: CSTR N=120 ----------------------------------------------
    rc = solve_cstr(120)
    @printf("ipopt cstr N=120: J=%.12f iters=%d ok=%s seconds=%.2f Tmax=%.12f nu_T_max=%.3e\n",
        rc.J, rc.iters, rc.ok, rc.seconds, maximum(rc.xs[:, 2]), maximum(rc.Tduals))
    save_cstr(rc, 120, joinpath(out, "ipopt_cstr.csv"),
              joinpath(out, "ipopt_cstr_Tmult.csv"))
    open(joinpath(out, "summary_ipopt.json"), "w") do f
        println(f, "{")
        @printf(f, "  \"goddard_constrained\": {\"N\": 400, \"h_tf\": %.12f, \"tf\": %.12f, \"iters\": %d, \"ok\": %s, \"seconds\": %.2f, \"q_active_nodes\": %d, \"nu_q_max\": %.3e},\n",
            rg.h, rg.tf, rg.iters, rg.ok ? "true" : "false", rg.seconds,
            length(act), maximum(nu))
        @printf(f, "  \"goddard_unconstrained\": {\"N\": 400, \"h_tf\": %.12f, \"tf\": %.12f, \"iters\": %d, \"ok\": %s, \"seconds\": %.2f, \"vs_shooting_diff\": %.3e},\n",
            ru.h, ru.tf, ru.iters, ru.ok ? "true" : "false", ru.seconds, abs(ru.h - H_SHOOT))
        @printf(f, "  \"cstr\": {\"N\": 120, \"J\": %.12f, \"iters\": %d, \"ok\": %s, \"seconds\": %.2f, \"T_max\": %.12f}\n",
            rc.J, rc.iters, rc.ok ? "true" : "false", rc.seconds, maximum(rc.xs[:, 2]))
        println(f, "}")
    end
end
run()
