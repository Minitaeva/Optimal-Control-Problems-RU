# Параллельный ансамблевый бенчмарк для сек. 6_1 (_work/ch06/SPEC.md 0/1,
# "параллельный артефакт"). Параллельная единица — один ансамбль из 32 прогонов
# БЛИЗОРУКОГО сценария движения по потолку (N = 3, Q = diag(500, 1), R = 0.05),
# усеченного до ПЕРВЫХ 10 шагов замкнутого контура: возмущенные начальные состояния
#     x0 = (0.9, 1.0) + 1e-2*(Halton(i,2)-0.5, Halton(i,3)-0.5),  i = 1..32
# (детерминированный Halton, стандартное радикальное обращение, базы 2 и 3). Каждый прогон:
# Ts = 0.1, RK4 с 4 подшагами на период управления, детерминированный
# протокол двух стартов из SPEC 0 (теплое приближение + прогноз полного нагрева u = +USAT,
# выигрывает меньший функционал; на первом шаге теплое приближение — нули), объект =
# прогноз (номинальный). Контрольная сумма = сумма c по ансамблю после шага 10,
# печать с %.12f; она инвариантна к числу воркеров, поскольку каждая задача
# пишет свой результат в фиксированный индекс, а редукция — последовательная сумма
# по упорядоченному по индексам массиву. BLAS закреплен за 1 потоком, чтобы внутренние
# редукции решателя оставались детерминированными.
# Запуск:  julia -t <workers> bench_parallel_h2.jl <workers>   (workers из 1,2,4,8,12,16,20,24)
# Строка данного числа воркеров в ../results/speedup_61_julia_h2.csv
# создается/обновляется (заголовок пишется при первом создании); столбец ускорения
# пересчитывается относительно сохраненной медианы workers = 1, поэтому сначала запустите workers = 1.
# Копия для host-2 (Intel Core Ultra 9 275HX, 8 P-ядер + 16 E-ядер = 24 логических ядра;
# сетка воркеров 1..24). Протокол в остальном идентичен бенчмарку host-1.
using JuMP, Ipopt, Printf, LinearAlgebra

include(joinpath(@__DIR__, "cstr_mpc.jl"))   # rhs, rk4, build_model, константы, MOI (main защищен)

BLAS.set_num_threads(1)                      # детерминированные BLAS-редукции внутри задач

const NBENCH_N = 3            # горизонт близорукого сценария
const NBENCH_QW = (500.0, 1.0)  # Q = diag(500, 1), R = 0.05 (захардкожено в модели)
const NBENCH_STEPS = 10       # шагов замкнутого контура на прогон

function halton(i, b)
    f = 1.0; r = 0.0
    while i > 0
        f /= b
        r += f * (i % b)
        i = div(i, b)
    end
    r
end

function bench_x0(i)
    (0.9 + 1e-2 * (halton(i, 2) - 0.5), 1.0 + 1e-2 * (halton(i, 3) - 0.5))
end

# Один возмущенный прогон: первые 10 шагов замкнутого контура близорукого сценария;
# возвращает c после последнего (10-го) шага.
function run_myopic_10(x0)
    m, u, x0c, x0T = build_model(NBENCH_N, NBENCH_QW)
    us = zeros(NBENCH_N)                      # теплое приближение первого шага = нули
    x = Float64.(collect(x0))
    for k in 1:NBENCH_STEPS
        set_value(x0c, x[1]); set_value(x0T, x[2])
        # детерминированный протокол двух стартов (SPEC ch6 0): теплый/сдвинутый
        # прогноз и прогноз полного нагрева; выигрывает меньший функционал
        for j in 1:NBENCH_N; set_start_value(u[j], us[j]); end
        optimize!(m)
        termination_status(m) == MOI.LOCALLY_SOLVED ||
            error("прогон бенчмарка с теплым стартом не сошелся на шаге $k для x0 = $x0")
        uv = [value(u[j]) for j in 1:NBENCH_N]
        jbest = objective_value(m)
        for j in 1:NBENCH_N; set_start_value(u[j], USAT); end
        optimize!(m)
        termination_status(m) == MOI.LOCALLY_SOLVED ||
            error("прогон бенчмарка с полным нагревом не сошелся на шаге $k для x0 = $x0")
        if objective_value(m) < jbest
            uv = [value(u[j]) for j in 1:NBENCH_N]
        end
        us = vcat(uv[2:end], uv[end])         # теплый старт: сдвиг на один
        x = rk4(x, uv[1], TS, NSUB)           # объект = прогноз (номинальный)
    end
    return x[1]
end

# Создает/обновляет строку числа воркеров w в CSV ускорения; столбец ускорения
# пересчитывается для всех строк относительно сохраненной медианы workers = 1.
function write_speedup_row(path, w, med, s1, s2, s3)
    rows = Dict{Int,NTuple{4,Float64}}()
    if isfile(path)
        for l in readlines(path)
            isempty(strip(l)) && continue
            startswith(l, "workers") && continue
            p = split(l, ",")
            rows[parse(Int, p[1])] = (parse(Float64, p[2]), parse(Float64, p[4]),
                                      parse(Float64, p[5]), parse(Float64, p[6]))
        end
    end
    rows[w] = (med, s1, s2, s3)
    base = get(rows, 1, (0.0, 0.0, 0.0, 0.0))[1]
    if w != 1 && base <= 0.0
        error("no workers=1 baseline in $path; run `julia -t 1 bench_parallel_h2.jl 1` first")
    end
    open(path, "w") do f
        println(f, "workers,median_seconds,speedup,sample1,sample2,sample3")
        for wv in sort(collect(keys(rows)))
            medv, a, b, c = rows[wv]
            sp = wv == 1 ? 1.0 : base / medv
            @printf(f, "%d,%.6f,%.6f,%.6f,%.6f,%.6f\n", wv, medv, sp, a, b, c)
        end
    end
end

function main()
    length(ARGS) >= 1 || error("usage: julia -t <workers> bench_parallel_h2.jl <workers>")
    w = parse(Int, ARGS[1])
    w in (1, 2, 4, 8, 12, 16, 20, 24) ||
        error("workers must be one of 1, 2, 4, 8, 12, 16, 20, 24 (got $w)")
    w <= Threads.nthreads() ||
        error("julia runs with $(Threads.nthreads()) thread(s); restart as julia -t $w bench_parallel_h2.jl $w")
    outdir = joinpath(dirname(@__DIR__), "results"); mkpath(outdir)

    x0s = [bench_x0(i) for i in 1:32]
    # последовательный опорный ансамбль: источник контрольной суммы и прогрев JIT
    ref = 0.0
    for i in 1:32
        ref += run_myopic_10(x0s[i])
    end
    @printf("reference checksum sum_c10=%.12f\n", ref)

    cs = zeros(32)
    times = Float64[]
    for rep in 1:3
        fill!(cs, 0.0)
        t0 = time_ns()
        if w == 1
            for i in 1:32                       # последовательный цикл (workers = 1)
                cs[i] = run_myopic_10(x0s[i])
            end
        else
            Threads.@threads for i in 1:32      # каждая задача = независимый замкнутый контур
                cs[i] = run_myopic_10(x0s[i])
            end
        end
        push!(times, (time_ns() - t0) / 1e9)
        chk = sum(cs)          # последовательная редукция по упорядоченному по индексам массиву
        if abs(chk - ref) > 1e-9 * (1.0 + abs(ref))
            error("дрейф контрольной суммы между повторами/числами воркеров: $chk против $ref")
        end
        @printf("workers=%d rep=%d checksum=%.12f seconds=%.6f\n", w, rep, chk, times[end])
    end
    sort!(times)
    write_speedup_row(joinpath(outdir, "speedup_61_julia_h2.csv"),
                      w, times[2], times[1], times[2], times[3])
    println("wrote speedup_61_julia_h2.csv (workers=$w)")
end

main()
