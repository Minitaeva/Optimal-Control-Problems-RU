# Параллельный бенчмарк ускорения (параллельный артефакт, _work/ch05/SPEC.md 0/2).
# Параллельная единица — ансамбль из 32 возмущенных НЛП Годдара: q_max масштабируется
# как 1 + 0.02*(Halton(i,2) - 0.5), i = 1..32, каждое решается JuMP + Ipopt
# (трапецеидальная коллокация, свободное tf). Работники 1/2/4/8 порциями
# Threads.@spawn, медиана 3; контрольная сумма = сумма h(tf) по 32 задачам,
# проверяется на идентичность между количествами работников. Честное замечание:
# ансамбль решается на УМЕНЬШЕННОМ размере N = 120 (производство N = 400), чтобы
# полный бенчмарк из 12 прогонов уместился на 2-ядерной машине; картина масштабирования
# та же (32 независимых решения НЛП).
# Запуск: JULIA_NUM_THREADS=8 julia bench_speedup.jl
# Копия для host-2 (Intel Core Ultra 9 275HX, 8 P-ядер + 16 E-ядер = 24 логических
# ядра; сетка воркеров 1..24). Протокол в остальном идентичен бенчмарку host-1.
using JuMP, Ipopt, Printf, DelimitedFiles
const MOI = JuMP.MOI

# q_max = 0.95 * max_t q вдоль съемочной траектории гл. 2, вычислен ОДИН РАЗ из
# Repository/ch02_indirect/sec2_3_goddard/python/trajectory.csv (столбцы h, v):
# max_t q = 3.73461370691811e-4 -> q_max = 3.5478830215722045e-4 (АКТИВНО по построению).
const QMAX = 3.5478830215722045e-4
const N_BENCH = 120

function halton(i, b)
    f = 1.0; r = 0.0
    while i > 0
        f /= b
        r += f * (i % b)
        i = div(i, b)
    end
    r
end

function goddard_rhs(x, T)
    h, v, m = x
    D = 310.0*v^2*exp(-500.0*(h-1.0))
    [v, (T-D)/m - 1.0/h^2, -T/0.5]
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

# одно возмущенное решение Годдара; возвращает h(tf) (и бросает исключение при неудаче)
function solve_goddard_h(N, qmax, gxs, tf0)
    m = Model(Ipopt.Optimizer)
    set_optimizer_attribute(m, "print_level", 0)
    set_optimizer_attribute(m, "tol", 1e-8)
    set_optimizer_attribute(m, "constr_viol_tol", 1e-8)
    set_optimizer_attribute(m, "max_iter", 3000)
    # явные границы tf (урок sec5_1: свободное tf нужно ограничить ящиком)
    @variable(m, 0.01 <= tf <= 5.0, start = tf0)
    @variable(m, x[1:N+1, 1:3])
    @variable(m, 0 <= T[1:N] <= 3.5)
    for k in 1:N+1, i in 1:3; set_start_value(x[k, i], gxs[k, i]); end
    for k in 1:N; set_start_value(T[k], gxs[k, 4]); end
    dt = tf / N
    @objective(m, Max, x[N+1, 1])
    for k in 1:N
        @NLconstraint(m, [i=1:3], (x[k+1, i]-x[k, i])/dt ==
            0.5*(goddard_rhs(x[k, :], T[k])[i] + goddard_rhs(x[k+1, :], T[k])[i]))
    end
    @constraint(m, x[1, 1] == 1.0)
    @constraint(m, x[1, 2] == 0.0)
    @constraint(m, x[1, 3] == 1.0)
    @constraint(m, x[N+1, 3] == 0.6)
    @NLconstraint(m, [k=1:N+1], 0.155*x[k, 2]^2*exp(-500.0*(x[k, 1]-1.0)) <= qmax)
    optimize!(m)
    if termination_status(m) != MOI.LOCALLY_SOLVED
        error("goddard bench solve failed: ", termination_status(m))
    end
    value(x[N+1, 1])
end

function main()
    out = joinpath(dirname(@__DIR__), "results"); mkpath(out)
    gxs, tf0 = goddard_guess(N_BENCH)
    qmaxs = [QMAX*(1.0 + 0.02*(halton(i, 2) - 0.5)) for i in 1:32]
    println("threads=", Threads.nthreads())
    hs0 = zeros(32)
    for i in 1:32   # последовательные эталонные решения (они же источник контрольной суммы)
        hs0[i] = solve_goddard_h(N_BENCH, qmaxs[i], gxs, tf0)
    end
    checksum0 = sum(hs0)
    @printf("reference checksum sum_h=%.12f\n", checksum0)
    rows = []
    for w in (1, 2, 4, 8, 12, 16, 20, 24)
        times = Float64[]; chk = 0.0
        for rep in 1:3
            hs = zeros(32)
            idx = [collect(i:w:32) for i in 1:w]
            t0 = time_ns()
            Threads.@sync for c in 1:w
                Threads.@spawn for i in idx[c]
                    hs[i] = solve_goddard_h(N_BENCH, qmaxs[i], gxs, tf0)
                end
            end
            push!(times, (time_ns() - t0) / 1e9)
            chk = sum(hs)
            if abs(chk - checksum0) > 1e-9 * (1.0 + abs(checksum0))
                error("checksum drift across worker counts: ", chk, " vs ", checksum0)
            end
        end
        sort!(times)
        push!(rows, (w, times[2], times[1], times[2], times[3]))
        @printf("workers=%d median_seconds=%.6f checksum=%.12f\n", w, times[2], chk)
    end
    open(joinpath(out, "speedup_52_julia_h2.csv"), "w") do f
        println(f, "workers,median_seconds,speedup,sample1,sample2,sample3")
        for (w, med, s1, s2, s3) in rows
            @printf(f, "%d,%.6f,%.6f,%.6f,%.6f,%.6f\n", w, med, rows[1][2]/med, s1, s2, s3)
        end
    end
    println("wrote speedup_52_julia_h2.csv")
end
main()
