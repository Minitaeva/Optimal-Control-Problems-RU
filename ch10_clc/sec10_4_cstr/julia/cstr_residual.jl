# Комбинированное обучение-и-управление, шаг 4: тот же конвейер для РПС.
# - Производственный путь Julia (остаток Flux + собственный f64-якорь; ОЗП JuMP/Ipopt).
#
# Двойной эксперимент на реакторе из гл. 3/5/6 (безразмерный, Ts = 0.1 с, RK4
# с 4 подшагами на период управления). Истинная система умножает номинальную
# кинетику на неучтенное гладкое исправление
#     r_true = r * m(c,T),  m(c,T) = 1 + B sin(pi c) sin(pi (T-1)/0.5),  B = 0.25,
# которое обнуляется при c из {0,1} и при T = 1. Остаточная сеть
# RNN(c,T,u) -> (dc,dT) учится воспроизводить ПОПРАВКУ КАРТЫ ПЕРИОДА истина - номинал;
# гибридное отображение x+ = f_nom(x,u) + RNN(x,u). Сеть: MLP 3-48-48-2 (tanh),
# 600 эпох, Flux (производственный стек) и собственный f64-якорь
# (кроссплатформенный эталон; протокол инициализации/батчей гл. 8).
#
# ОЗП на гибридной модели: фиксированное tf = 10 с, N = 40 кусочно-постоянных
# управлений, квадратичное слежение за XB = (0.7,1.15) с 0.05*u^2, бокс |u| <= 0.4.
# Внутренний контур ОЗП использует собственный f64-якорь на каждой платформе.
# Производственный решатель: JuMP/Ipopt, ОДНОСТРЕЛЬНАЯ транскрипция (целевая
# функция — один зарегистрированный оператор 40 управлений; ForwardDiff дает
# точные градиенты сквозь прокрутку), детерминированный протокол двух стартов;
# Python решает ту же программу через scipy SLSQP, а C# — движком IP-Ньютона
# из гл. 5. Обе выигравшие программы применяются РАЗОМКНУТО к истинной системе.
#
# Режимы: "full" (по умолчанию) | "parallel W" (инвариантное к разбиению
# порождение данных, Threads, W из {1,2,4,8}, медиана 3).
using LinearAlgebra
using Printf
using Statistics

const TS = 0.1
const NSUB = 4
const USAT = 0.4
const XB = [0.7, 1.15]
const TF = 10.0
const NOC = 40
const N_DATA = 20000
const N_DATA_PAR = 2000000
const EPOCHS = 600
const HID = 48
const SEED = 20260704
const B_KIN = 0.25
const PD = TF / NOC   # период управления ОЗП: 0.25 с

const HERE = dirname(@__FILE__)
const RES = joinpath(HERE, "..", "results")

# ---------------- детерминированные потоки SplitMix64 (конвенции гл. 5-8) --------
const GOLD = 0x9E3779B97F4A7C15
const M1C = 0xBF58476D1CE4E5B9
const M2C = 0x94D049BB133111EB

function seed_states(seed::Integer, n, start = 0)
    base = UInt64(seed) << UInt64(32)
    return base .+ UInt64.(start + 1:start + n)
end

function splitmix_uniforms(states::Vector{UInt64})
    s1 = states .+ GOLD
    z1 = (s1 .⊻ (s1 .>> 30)) .* M1C
    z1 = (z1 .⊻ (z1 .>> 27)) .* M2C
    z1 = z1 .⊻ (z1 .>> 31)
    u1 = Float64.(z1 .>> 11) ./ 2.0^53
    return s1, min.(u1, 1.0 - 1e-16)
end

function perm_rng(n, seed)
    _, u = splitmix_uniforms(seed_states(seed, n))
    return sortperm(u; alg = Base.Sort.MergeSort)
end

mult(c, T) = 1.0 + B_KIN * sin(pi * c) * sin(pi * (T - 1.0) / 0.5)

function rhs!(out, x, u, truth)
    c, T = x[1], x[2]
    r = 3.0 / 7.0 * c * exp(3.0 * (1.0 / 1.15 - 1.0 / T))
    truth && (r *= mult(c, T))
    out[1] = 1.0 - c - r
    out[2] = 1.0 - T + 0.5 * r + u
    return out
end

function rk4(x, u, dt, truth)
    h = dt / NSUB
    xn = collect(x)
    z0 = zeros(eltype(xn), 2)
    k1 = copy(z0); k2 = copy(z0); k3 = copy(z0); k4 = copy(z0)
    for _ in 1:NSUB
        rhs!(k1, xn, u, truth)
        rhs!(k2, xn .+ h .* k1 ./ 2, u, truth)
        rhs!(k3, xn .+ h .* k2 ./ 2, u, truth)
        rhs!(k4, xn .+ h .* k3, u, truth)
        xn = xn .+ h .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4) ./ 6
    end
    return xn
end

function collect_data(ntr, seed = SEED; start = 0)
    """Случайные (c,T,u) -> X, Y = карта периода истины - номинальная карта периода."""
    s = seed_states(seed, ntr, start)
    us = Vector{Vector{Float64}}()
    for _ in 1:3
        s, u = splitmix_uniforms(s)
        push!(us, u)
    end
    X = Matrix{Float64}(undef, 0, 3)
    Y = Matrix{Float64}(undef, 0, 2)
    for i in 1:ntr
        xi = [0.15 + 0.90 * us[1][i], 0.95 + 0.50 * us[2][i]]
        ui = -USAT + 2 * USAT * us[3][i]
        Sn_t = rk4(xi, ui, PD, true)
        (0.02 < Sn_t[1] < 1.18 && 0.8 < Sn_t[2] < 1.75) || continue
        Sn_n = rk4(xi, ui, PD, false)
        X = [X; reshape([xi[1], xi[2], ui], 1, 3)]
        Y = [Y; reshape([Sn_t[1] - Sn_n[1], Sn_t[2] - Sn_n[2]], 1, 2)]
    end
    return X, Y
end

# ---------------- собственный Julia-MLP (кроссплатформенный якорь) ----------------
mutable struct OwnMLP
    dims::Vector{Int}
    W::Vector{Matrix{Float64}}
    b::Vector{Vector{Float64}}
    mW::Vector{Matrix{Float64}}
    vW::Vector{Matrix{Float64}}
    mb::Vector{Vector{Float64}}
    vb::Vector{Vector{Float64}}
    cache::Vector{Matrix{Float64}}
    t::Int
end

function OwnMLP(inp, hid, out, seed)
    dims = [inp, hid, hid, out]
    npar = sum(dims[l] * dims[l + 1] + dims[l + 1] for l in 1:3)
    _, uu = splitmix_uniforms(seed_states(seed, npar))
    vals = 2.0 .* uu .- 1.0
    W, b, idx = [], [], 1
    for l in 1:3
        Wl = [vals[idx + p * dims[l] + q] * sqrt(1.0 / dims[l])
              for p in 0:(dims[l + 1] - 1), q in 0:(dims[l] - 1)]
        push!(W, Wl)
        idx += dims[l] * dims[l + 1]
        push!(b, zeros(dims[l + 1]))
        idx += dims[l + 1]
    end
    return OwnMLP(dims, W, b, [zeros(size(x)) for x in W], [zeros(size(x)) for x in W],
                  [zeros(length(x)) for x in b], [zeros(length(x)) for x in b],
                  Matrix{Float64}[], 0)
end

function forward!(net::OwnMLP, X)
    net.cache = [X]
    a = X
    for l in 1:2
        a = tanh.(a * net.W[l]' .+ net.b[l]')
        push!(net.cache, a)
    end
    return a * net.W[3]' .+ net.b[3]'
end

function backward!(net::OwnMLP, dOut)
    gradsW = [zeros(size(net.W[l])) for l in 1:3]
    gradsB = [zeros(length(net.b[l])) for l in 1:3]
    d = dOut
    for l in 3:-1:1
        gradsW[l] .= d' * net.cache[l]
        gradsB[l] .= vec(sum(d, dims = 1))
        if l > 1
            d = (d * net.W[l]) .* (1.0 .- net.cache[l] .^ 2)
        end
    end
    return gradsW, gradsB
end

function adam_step!(net::OwnMLP, gradsW, gradsB; lr = 1e-3, b1 = 0.9, b2 = 0.999, eps = 1e-8)
    net.t += 1
    c1 = 1.0 - b1^net.t
    c2 = 1.0 - b2^net.t
    for l in 1:3
        for (g, p, m, v) in ((gradsW[l], net.W[l], net.mW[l], net.vW[l]),
                             (gradsB[l], net.b[l], net.mb[l], net.vb[l]))
            m .= b1 .* m .+ (1.0 - b1) .* g
            v .= b2 .* v .+ (1.0 - b2) .* g .* g
            p .-= lr .* (m ./ c1) ./ (sqrt.(v ./ c2) .+ eps)
        end
    end
    return net
end

function regress_train(X, Y, epochs, seed; lr = 1e-3)
    net = OwnMLP(size(X, 2), HID, size(Y, 2), seed)
    n = size(X, 1)
    for ep in 0:(epochs - 1)
        pp = perm_rng(n, seed * 1000 + ep)
        i0 = 1
        while i0 <= n
            mb = pp[i0:min(i0 + 512 - 1, n)]
            out = forward!(net, X[mb, :])
            gw, gb = backward!(net, 2.0 .* (out .- Y[mb, :]) ./ length(mb))
            adam_step!(net, gw, gb; lr = lr)
            i0 += 512
        end
    end
    return net
end

# ---------------- остаточная сеть Flux (производственный стек Julia) ----------------
using Flux
using JuMP
using Ipopt

function init_flux_model(inp, hid, out, seed)
    model = Chain(Dense(inp, hid, tanh), Dense(hid, hid, tanh), Dense(hid, out))
    npar = inp * hid + hid + hid * hid + hid + hid * out + out
    _, uu = splitmix_uniforms(seed_states(seed, npar))
    vals = 2.0 .* uu .- 1.0
    idx = 1
    for layer in (model[1], model[2], model[3])
        din = size(layer.weight, 2); dout = size(layer.weight, 1)
        for p in 0:(dout - 1), q in 0:(din - 1)
            layer.weight[p + 1, q + 1] = Float32(vals[idx + p * din + q] * sqrt(1.0 / din))
        end
        idx += din * dout
        fill!(layer.bias, 0.0f0)
        idx += dout
    end
    return model
end

function flux_regress_train(X, Y, epochs, seed; lr = 1e-3)
    model = init_flux_model(size(X, 2), HID, size(Y, 2), seed)
    opt = Flux.setup(Adam(Float32(lr)), model)
    Xt = Float32.(X)
    Yt = Float32.(Y)
    n = size(X, 1)
    for ep in 0:(epochs - 1)
        pp = perm_rng(n, seed * 1000 + ep)
        i0 = 1
        while i0 <= n
            mb = pp[i0:min(i0 + 512 - 1, n)]
            Flux.train!(model, [(Xt[mb, :]', Yt[mb, :]')], opt) do m, x, yb
                mean((m(x) .- yb) .^ 2)
            end
            i0 += 512
        end
    end
    return model
end

# остаточный прямой проход через веса СОБСТВЕННОГО якоря (используется внутри ОЗП:
# не зависящая от типа цепочка умножений позволяет ForwardDiff дифференцировать прокрутку)
nn_resid(W, b, z) = begin
    a = tanh.(W[1] * z .+ b[1])
    a = tanh.(W[2] * a .+ b[2])
    return W[3] * a .+ b[3]
end

function main(mode, workers_arg)
    mkpath(RES)

    if mode == "parallel"
        workers = workers_arg
        spans = [(N_DATA_PAR * k ÷ workers, N_DATA_PAR * (k + 1) ÷ workers)
                 for k in 0:(workers - 1)]
        times = Float64[]
        checksum = nothing
        for _ in 1:3
            t0 = time()
            chunks = Vector{Matrix{Float64}}(undef, workers)
            Threads.@threads for k in 1:workers
                lo, hi = spans[k]
                X, _Y = collect_data(hi - lo, SEED; start = lo)
                chunks[k] = X
            end
            push!(times, time() - t0)
            allc = reduce(vcat, [chunks[k][:, 1] for k in 1:workers])
            s = Float64(sum(sort(allc)))
            checksum = checksum === nothing ? s : checksum
            @assert abs(s - checksum) < 1e-9 "контрольная сумма изменилась с числом процессов"
        end
        secs = Statistics.median(times)
        open(joinpath(RES, "parallel_data_$(workers)_julia.json"), "w") do f
            println(f, "{")
            println(f, "  \"workers\": $workers,")
            @printf(f, "  \"seconds\": %.6f,\n", secs)
            @printf(f, "  \"checksum\": %.12f,\n", checksum)
            println(f, "  \"n_data\": $N_DATA_PAR")
            println(f, "}")
        end
        println("workers=$workers секунд=", @sprintf("%.3f", secs),
                " контрольная_сумма=", @sprintf("%.12f", checksum))
        return
    end

    t0 = time()
    X, Y = collect_data(N_DATA)
    cut = Int(floor(0.9 * size(X, 1)))
    Xtr, Ytr, Xte, Yte = X[1:cut, :], Y[1:cut, :], X[cut + 1:end, :], Y[cut + 1:end, :]
    open(joinpath(RES, "residual_train_julia.csv"), "w") do f
        println(f, "c,T,u,dc,dT")
        for i in 1:size(Xtr, 1)
            @printf(f, "%.18e,%.18e,%.18e,%.18e,%.18e\n",
                    Xtr[i, 1], Xtr[i, 2], Xtr[i, 3], Ytr[i, 1], Ytr[i, 2])
        end
    end

    sur_f = flux_regress_train(Xtr, Ytr, EPOCHS, SEED)
    pred_f = permutedims(Float64.(sur_f(Float32.(Xte)')))
    net = regress_train(Xtr, Ytr, EPOCHS, SEED)
    pred_o = forward!(net, Xte)
    mae_nom = mean(abs.(Yte))
    mae_f = mean(abs.(pred_f .- Yte))
    mae_o = mean(abs.(pred_o .- Yte))
    agree = maximum(abs.(pred_f .- pred_o))
    open(joinpath(RES, "residual_test_julia.csv"), "w") do f
        println(f, "c,T,u,dc,dT")
        for i in 1:size(Xte, 1)
            @printf(f, "%.18e,%.18e,%.18e,%.18e,%.18e\n",
                    Xte[i, 1], Xte[i, 2], Xte[i, 3], Yte[i, 1], Yte[i, 2])
        end
    end

    # выученный остаток dT против истинного на сетке (c,T) при u = 0 (рисунок)
    open(joinpath(RES, "field_residual_julia.csv"), "w") do f
        println(f, "c,T,true_dT,learned_dT")
        for ci in range(0.2, 1.0, length = 33), Ti in range(0.95, 1.45, length = 33)
            xi = [ci, Ti]
            st = rk4(xi, 0.0, PD, true)
            sn = rk4(xi, 0.0, PD, false)
            ldT = forward!(net, reshape([ci, Ti, 0.0], 1, 3))[1, 2]
            @printf(f, "%.12e,%.12e,%.12e,%.12e\n", ci, Ti, st[2] - sn[2], ldT)
        end
    end

    # ---- ОЗП на гибридной и номинальной модели (собственный f64-якорь в контуре) ----
    x0 = [0.9, 1.0]
    dt = PD

    function rollout(us, hybrid)
        xs = Matrix{eltype(us)}(undef, NOC + 1, 2)
        xs[1, :] = x0
        for k in 1:NOC
            xn = rk4(xs[k, :], us[k], dt, false)
            if hybrid
                xn = xn .+ nn_resid(net.W, net.b, [xs[k, 1], xs[k, 2], us[k]])
            end
            xs[k + 1, :] = xn
        end
        return xs
    end

    function ocp(hybrid)
        model = Model(Ipopt.Optimizer)
        set_silent(model)
        set_attribute(model, "tol", 1e-9)
        set_attribute(model, "constr_viol_tol", 1e-9)
        set_attribute(model, "max_iter", 500)
        Jf = function (us...)
            vv = collect(us)
            xs = rollout(vv, hybrid)
            s = zero(eltype(vv))
            for k in 1:NOC
                s += (xs[k, 1] - XB[1])^2 + (xs[k, 2] - XB[2])^2
            end
            return dt * s + 0.05 * dt * sum(vv .^ 2)
        end
        @variable(model, -USAT <= u[1:NOC] <= USAT)
        register(model, :opJ, NOC, Jf; autodiff = true)
        @NLobjective(model, Min, opJ(u...))
        optimize!(model)
        us = value.(u)
        return us, objective_value(model), termination_status(model)
    end

    us_h, Jm_h, st_h = ocp(true)
    us_n, Jm_n, st_n = ocp(false)

    function apply_truth(us)
        xs = Matrix{Float64}(undef, NOC + 1, 2)
        xs[1, :] = x0
        for k in 1:NOC
            xs[k + 1, :] = rk4(xs[k, :], us[k], dt, true)
        end
        return xs
    end

    truth_J(us, xs) = dt * sum((xs[k, 1] - XB[1])^2 + (xs[k, 2] - XB[2])^2 for k in 1:NOC) +
                      0.05 * dt * sum(us .^ 2)

    xs_h = apply_truth(us_h)
    xs_n = apply_truth(us_n)
    Jt_h = truth_J(us_h, xs_h)
    Jt_n = truth_J(us_n, xs_n)

    for (tag, us, xs) in (("hybrid", us_h, xs_h), ("nominal", us_n, xs_n))
        open(joinpath(RES, "traj_ocp_$(tag)_julia.csv"), "w") do f
            println(f, "time,c,T,u")
            for k in 1:(NOC + 1)
                uk = k <= NOC ? us[k] : 0.0
                @printf(f, "%.12e,%.12e,%.12e,%.12e\n", (k - 1) * dt, xs[k, 1], xs[k, 2], uk)
            end
        end
    end

    elapsed = time() - t0
    env_str = "Windows-10-$(Sys.windows_version())-SP0"
    open(joinpath(RES, "summary_ident_julia.json"), "w") do f
        println(f, "{")
        println(f, "  \"n_data\": $(size(X, 1)),")
        println(f, "  \"n_train\": $cut,")
        println(f, "  \"epochs\": $EPOCHS,")
        println(f, "  \"hid\": $HID,")
        @printf(f, "  \"B_kin\": %.4f,\n", B_KIN)
        @printf(f, "  \"mae_nominal\": %.12f,\n", mae_nom)
        @printf(f, "  \"mae_residual_flux\": %.12f,\n", mae_f)
        @printf(f, "  \"mae_residual_own\": %.12f,\n", mae_o)
        @printf(f, "  \"coverage_flux\": %.12f,\n", 1 - mae_f / mae_nom)
        @printf(f, "  \"coverage_own\": %.12f,\n", 1 - mae_o / mae_nom)
        @printf(f, "  \"flux_vs_own_max_abs\": %.3e,\n", agree)
        @printf(f, "  \"zsum_own_pred\": %.12f,\n", Float64(sum(abs.(pred_o))))
        @printf(f, "  \"elapsed_seconds\": %.3f,\n", elapsed)
        println(f, "  \"platform\": \"julia\",")
        println(f, "  \"environment\": {\"julia\": \"$(string(VERSION))\", " *
                "\"flux\": \"$(string(pkgversion(Flux)))\", \"platform\": \"$env_str\"}")
        println(f, "}")
    end
    open(joinpath(RES, "summary_ocp_julia.json"), "w") do f
        println(f, "{")
        @printf(f, "  \"J_model_hybrid\": %.12f,\n", Jm_h)
        @printf(f, "  \"J_model_nominal\": %.12f,\n", Jm_n)
        @printf(f, "  \"J_truth_hybrid\": %.12f,\n", Jt_h)
        @printf(f, "  \"J_truth_nominal\": %.12f,\n", Jt_n)
        @printf(f, "  \"term_err_hybrid\": [%.12f, %.12f],\n",
                xs_h[end, 1] - XB[1], xs_h[end, 2] - XB[2])
        @printf(f, "  \"term_err_nominal\": [%.12f, %.12f],\n",
                xs_n[end, 1] - XB[1], xs_n[end, 2] - XB[2])
        @printf(f, "  \"status_hybrid\": \"%s\",\n", string(st_h))
        @printf(f, "  \"status_nominal\": \"%s\",\n", string(st_n))
        @printf(f, "  \"zsum_us\": %.12f,\n", Float64(sum(us_h) + sum(us_n)))
        @printf(f, "  \"elapsed_seconds\": %.3f,\n", elapsed)
        println(f, "  \"platform\": \"julia\"")
        println(f, "}")
    end
    println("остаток: номинальная MAE=", @sprintf("%.6f", mae_nom),
            ", flux ", @sprintf("%.6f", mae_f), " (покрытие ", @sprintf("%.3f", 1 - mae_f / mae_nom),
            "), собственный ", @sprintf("%.6f", mae_o), " (покрытие ", @sprintf("%.3f", 1 - mae_o / mae_nom),
            "); flux против собственного ", @sprintf("%.2e", agree))
    println("ОЗП модель J: гибрид ", @sprintf("%.6f", Jm_h), ", номинал ", @sprintf("%.6f", Jm_n),
            "  (", string(st_h), "/", string(st_n), ")")
    println("ОЗП истина J: гибрид ", @sprintf("%.6f", Jt_h), ", номинал ", @sprintf("%.6f", Jt_n))
    println("конечная ошибка: гибрид (", @sprintf("%+.4f,%+.4f", xs_h[end, 1] - XB[1], xs_h[end, 2] - XB[2]),
            "), номинал (", @sprintf("%+.4f,%+.4f", xs_n[end, 1] - XB[1], xs_n[end, 2] - XB[2]), ")")
    println("время ", @sprintf("%.1f", elapsed), " с")
    return
end

mode = length(ARGS) >= 1 ? ARGS[1] : "full"
workers_arg = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 1
main(mode, workers_arg)
