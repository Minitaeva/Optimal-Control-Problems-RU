# Копия для host-2 (Intel Core Ultra 9 275HX, 8 P-ядер + 16 E-ядер = 24 логических ядра;
# сетка воркеров 1..24). Протокол в остальном идентичен бенчмарку host-1.
# Бенчмарк параллельного ускорения для sec4_2 (LQG). Параллельная единица — ОДИН ПОЛНЫЙ
# ансамбль Монте-Карло из 32 прогонов; числа воркеров {1,2,4,8,12,16,20,24}; медиана 3 повторов;
# агрегированные контрольные суммы проверяются на совпадение между числами воркеров.
#
# Base.Threads фиксирует число потоков при старте, поэтому родительский процесс порождает
# самого себя как дочерний процесс для каждого числа воркеров:  julia -t W julia/bench_parallel_h2.jl child
# Родитель собирает медианы и пишет results/speedup_42_julia_h2.csv.
# Запуск из корня раздела (sec4_2_lqg/):  julia julia/bench_parallel_h2.jl
using Printf

ENV["LQG_BENCH"] = "1"                          # чтобы include() пропустил run()
include(joinpath(@__DIR__, "lqg_cartpole.jl"))

const MREPS = 3
const WORKERS = (1, 2, 4, 8, 12, 16, 20, 24)

function child()
    # Дочерний бенчмарк-процесс: разогрев (JIT), затем замер MREPS полных ансамблей.
    # Машиночитаемый вывод — по строке key=value на каждый ключ.
    _, Ad, Bd, _, K, _, _, _, _, Wd = design()
    noise = load_noise("results/noise")
    run_ensemble(noise, Ad, Bd, K, Wd)          # разогрев / JIT, без замера
    times = Float64[]
    local akf, aekf
    for _ in 1:MREPS
        t = @elapsed kf, ekf = run_ensemble(noise, Ad, Bd, K, Wd)
        push!(times, t)
        akf, aekf = agg_est(kf), agg_est(ekf)
    end
    @printf("checksum=%.15f,%.15f,%.15f,%.15f\n", akf.rmse_x_sum, akf.rmse_phi_sum,
            aekf.rmse_x_sum, aekf.rmse_phi_sum)
    @printf("median=%.6f\n", sort(times)[2])
    @printf("samples=%.6f,%.6f,%.6f\n", times...)
    @printf("threads=%d\n", nthreads())
end

function parent()
    jl = joinpath(Sys.BINDIR, "julia")
    rows = []
    local med1
    local ref = nothing
    for w in WORKERS
        out = read(setenv(`$jl -t $w $(@__DIR__())/bench_parallel_h2.jl child`), String)
        vals = Dict{String,String}()
        for line in split(strip(out), '\n')
            parts = split(line, '='; limit = 2)
            if length(parts) == 2
                vals[strip(parts[1])] = strip(parts[2])
            end
        end
        med = parse(Float64, vals["median"])
        s = Tuple(parse(Float64, v) for v in split(vals["samples"], ','))
        key = Tuple(parse(Float64, v) for v in split(vals["checksum"], ','))
        if ref === nothing
            ref = key
        elseif key != ref
            error("checksum mismatch at workers=$w: $key vs $ref")
        end
        if w == 1
            med1 = med
        end
        push!(rows, (w, med, s))
        println("workers=$w median_seconds=$med samples=($(s[1]),$(s[2]),$(s[3]))")
    end
    mkpath("results")
    open(joinpath("results", "speedup_42_julia_h2.csv"), "w") do f
        @printf(f, "workers,median_seconds,speedup,sample1,sample2,sample3\n")
        for (w, med, s) in rows
            @printf(f, "%d,%.6f,%.6f,%.6f,%.6f,%.6f\n", w, med, med1 / med, s...)
        end
    end
    println("results/speedup_42_julia_h2.csv written")
end

if length(ARGS) >= 1 && ARGS[1] == "child"
    child()
else
    parent()
end
