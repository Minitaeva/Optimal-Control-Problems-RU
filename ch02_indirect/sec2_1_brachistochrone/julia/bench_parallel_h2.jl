# Параллельный ансамблевый бенчмарк для sec2_1 (книга, раздел 2.1, таблица
# tab:brach_speedup).  Параллельная единица — один полный детерминированный
# ансамбль из M = 256 брахистохронных задач, возмущённых по Холтону: член i
# возмущает концы
#     x1_i = x1 (1 + 0.1 (u_i - 0.2)),  y1_i = y1 (1 + 0.1 (v_i - 0.2)),
# u_i = Halton(i, 2), v_i = Halton(i, 3) (радикальная инверсия), затем для
# него выполняются полный защищённый ньютоновский решатель стрельбы И полная
# оптимизация alpha* золотым сечением.  Замороженная реализация принадлежит
# brachistochrone.jl и включается отсюда (её вызов main() на верхнем уровне
# пропускается защитой BENCH_INCLUDE).  Контрольная сумма
#     S = sum_i (T*_i + 0.01 alpha*_i)
# накапливается в фиксированном порядке членов, поэтому она побитово
# совпадает для любого числа воркеров P (значение книги: S = 148.952...).
#
# Протокол (замороженный, как в brachistochrone.main): один
# последовательный референсный ансамбль служит источником контрольной
# суммы и JIT-прогревом; затем для каждого P один нетаймированный
# разогревочный проход и 3 таймированных прохода ансамбля; медиана =
# средний из 3 замеров.  Числа воркеров задаются в командной строке (любые
# положительные целые, несколько можно перебрать за один запуск):
# Запуск:  julia -t <T> bench_parallel.jl <воркеры> [<воркеры> ...]   (T >= максимуму)
# Строка каждого числа воркеров в ../results/speedup_21_julia_h2.csv
# создаётся/обновляется (заголовок пишется при первом создании); столбец
# speedup пересчитывается относительно сохранённой медианы workers = 1,
# поэтому сначала запустите workers = 1.

BENCH_INCLUDE = true
include(joinpath(@__DIR__, "brachistochrone.jl"))   # замороженная эталонная реализация (main защищён)

# Один полный проход ансамбля с P порождёнными задачами-чанками по
# округлённым границам — для любого P, делящего M, разбиение в точности
# совпадает с замороженным run_ensemble (chunk = div(M, P)), а форма
# остаётся корректной для произвольных P (например, 12, 20, 24 на
# 24-ядерной машине).  Контрольная сумма накапливается в фиксированном
# порядке членов.
function bench_ensemble(P::Int)
    Tstars = Vector{Float64}(undef, M)
    alphas = Vector{Float64}(undef, M)
    bounds = [round(Int, M * p / P) for p in 0:P]
    tasks = Vector{Task}(undef, P)
    for p in 1:P
        tasks[p] = Threads.@spawn begin
            for i in (bounds[p] + 1):bounds[p + 1]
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

# Создать/обновить строку числа воркеров w в speedup-CSV; столбец speedup
# пересчитывается для всех строк относительно сохранённой медианы
# workers = 1.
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
        error("в $path нет базовой строки workers=1; сначала выполните `julia -t 1 bench_parallel.jl 1`")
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
    length(ARGS) >= 1 ||
        error("использование: julia -t <T> bench_parallel.jl <воркеры> [<воркеры> ...]")
    ps = try
        [parse(Int, a) for a in ARGS]
    catch
        error("числа воркеров должны быть целыми: $(ARGS)")
    end
    all(p -> p >= 1, ps) || error("числа воркеров должны быть >= 1 (получено $ps)")
    pmax = maximum(ps)
    pmax <= Threads.nthreads() ||
        error("julia запущена с $(Threads.nthreads()) поток(ами); перезапустите как julia -t $pmax bench_parallel.jl $(join(ps, " "))")
    outdir = joinpath(dirname(@__DIR__), "results"); mkpath(outdir)

    # последовательный референсный ансамбль: источник контрольной суммы и JIT-прогрев
    ref = 0.0
    for i in 1:M
        t_i, a_i = member_solve(i)
        ref += t_i + 0.01 * a_i
    end
    @printf("референсная контрольная сумма S=%.11e\n", ref)

    for w in ps
        bench_ensemble(w)                        # разогрев (без таймирования)
        times = Float64[]
        for _ in 1:3
            t0 = time_ns()
            cks = bench_ensemble(w)
            push!(times, (time_ns() - t0) / 1e9)
            cks == ref || error("контрольная сумма разошлась по reps/числам воркеров: $cks vs $ref")
        end
        @printf("workers=%d контрольная сумма=%.11e секунды=%s\n", w, ref,
                join([@sprintf("%.6f", t) for t in sort(times)], " "))
        sort!(times)
        write_speedup_row(joinpath(outdir, "speedup_21_julia_h2.csv") ,
                          w, times[2], times[1], times[2], times[3])
    end
    println("записан speedup_21_julia_h2.csv")
end

main()
