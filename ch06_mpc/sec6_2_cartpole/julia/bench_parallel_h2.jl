# Параллельный ансамблевый бенчмарк для сек. 6_2 (_work/ch06/SPEC.md 0/2/2b,
# "параллельный артефакт"). Параллельная единица — один ансамбль из 32 прогонов
# расчета с терминальным P, идущего по границе: возмущенные начальные углы
#     phi0 = 0.5 + 5e-3*(Halton(i,2)-0.5),  i = 1..32
# (детерминированный Halton, стандартное радикальное обращение, база 2; x0 = (0, 0, phi0, 0)),
# каждый прогон = ПЕРВЫЕ 100 шагов замкнутого контура базовой настройки
# (N = 20, Ts = 0.01, терминальный вес P = решение DARE, объект = нелинейный
# RK4 один шаг за период). Конденсированные матрицы QP (H, T, Sfree, Qbar из
# build_condensed, с P из dare) строятся внутри каждой задачи — dare и
# build_condensed дешевы; каждая задача полностью независима. Контрольная сумма = сумма
# по ансамблю phi после шага 100, печать с %.12f; она
# инвариантна к числу воркеров, поскольку каждая задача пишет свой результат в
# фиксированный индекс, а редукция — последовательная сумма по упорядоченному
# по индексам массиву. BLAS закреплен за 1 потоком, чтобы редукции линейной алгебры оставались
# детерминированными.
# Запуск:  julia -t <workers> bench_parallel_h2.jl <workers>   (workers из 1,2,4,8,12,16,20,24)
# Строка данного числа воркеров в ../results/speedup_62_julia_h2.csv
# создается/обновляется (заголовок пишется при первом создании); столбец ускорения
# пересчитывается относительно сохраненной медианы workers = 1, поэтому сначала запустите workers = 1.
# Копия для host-2 (Intel Core Ultra 9 275HX, 8 P-ядер + 16 E-ядер = 24 логических ядра;
# сетка воркеров 1..24). Протокол в остальном идентичен бенчмарку host-1.
using LinearAlgebra, Printf

include(joinpath(@__DIR__, "cartpole_mpc.jl"))   # rhs/rk4, discretize, dare, build_condensed, gi_qp (main защищен)

BLAS.set_num_threads(1)                          # детерминированные BLAS-редукции внутри задач

const NBENCH_N = 20          # горизонт базовой настройки
const NBENCH_TS = 0.01       # период управления базовой настройки
const NBENCH_STEPS = 100     # шагов замкнутого контура на прогон

function halton(i, b)
    f = 1.0; r = 0.0
    while i > 0
        f /= b
        r += f * (i % b)
        i = div(i, b)
    end
    r
end

function bench_phi0(i)
    0.5 + 5e-3 * (halton(i, 2) - 0.5)   # 0.5 = старт движения по границе (SPEC 2b)
end

# Один возмущенный прогон: первые 100 шагов замкнутого контура базовой настройки;
# возвращает phi после последнего (100-го) шага. Конденсированный расчет перестраивается
# для каждой задачи (dare + build_condensed дешевы, задачи остаются независимыми).
function run_phi100(phi0)
    N = NBENCH_N; ts = NBENCH_TS
    A, B = linear_ab()
    Ad, Bd, Qd, Rd = discretize(A, B, ts)
    P, _K = dare(Ad, Bd, Qd, Rd)         # терминальный вес = решение DARE
    H, T, Sfree, Qbar, _Rbar = build_condensed(Ad, Bd, Qd, Rd, P, N)
    C = vcat(Matrix{Float64}(I, N, N), -Matrix{Float64}(I, N, N))
    d = fill(USAT, 2 * N)
    x = [0.0, 0.0, phi0, 0.0]
    for k in 1:NBENCH_STEPS
        g = T' * Qbar * (Sfree * x)
        u, _nact, ok = gi_qp(H, g, C, d)
        ok || error("QP бенчмарка не сошлась на шаге $k для phi0 = $phi0")
        u1 = clamp(u[1], -USAT, USAT)    # защитная отсечка (QP соблюдает границу)
        x = rk4(x, u1, ts)               # объект = нелинейный RK4, шаг за период
    end
    return x[3]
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

    phi0s = [bench_phi0(i) for i in 1:32]
    # последовательный опорный ансамбль: источник контрольной суммы и прогрев JIT
    ref = 0.0
    for i in 1:32
        ref += run_phi100(phi0s[i])
    end
    @printf("reference checksum sum_phi100=%.12f\n", ref)

    ps = zeros(32)
    times = Float64[]
    for rep in 1:3
        fill!(ps, 0.0)
        t0 = time_ns()
        if w == 1
            for i in 1:32                       # последовательный цикл (workers = 1)
                ps[i] = run_phi100(phi0s[i])
            end
        else
            Threads.@threads for i in 1:32      # каждая задача = независимый замкнутый контур
                ps[i] = run_phi100(phi0s[i])
            end
        end
        push!(times, (time_ns() - t0) / 1e9)
        chk = sum(ps)          # последовательная редукция по упорядоченному по индексам массиву
        if abs(chk - ref) > 1e-9 * (1.0 + abs(ref))
            error("дрейф контрольной суммы между повторами/числами воркеров: $chk против $ref")
        end
        @printf("workers=%d rep=%d checksum=%.12f seconds=%.6f\n", w, rep, chk, times[end])
    end
    sort!(times)
    write_speedup_row(joinpath(outdir, "speedup_62_julia_h2.csv"),
                      w, times[2], times[1], times[2], times[3])
    println("wrote speedup_62_julia_h2.csv (workers=$w)")
end

main()
