# Параллельный ансамблевый бенчмарк для sec2_2 (книга, раздел 2.2, таблица
# tab:zermelo_speedup).  Параллельная единица — один полный детерминированный
# ансамбль из M = 64 целей Цермело, возмущённых по Холтону: член i возмущает
# цель
#     x1_i = 100 (1 + 0.3 (u_i - 0.5)),  y1_i = 30 (1 + 0.6 (v_i - 0.5)),
# u_i = Halton(i, 2), v_i = Halton(i, 3) (радикальная инверсия), затем
# выполняется полный решатель стрельбы 5x5 по ПМП с детерминированной
# лестницей начальных приближений из аналитического бенчмарка.  Замороженная
# реализация принадлежит zermelo.jl и включается отсюда (её вызов main() на
# верхнем уровне пропускается защитой BENCH_INCLUDE); члены без
# аналитического корня пропускаются и считаются.  Контрольная сумма
#     S = sum_i (T_i + 0.01 t_s,i + 0.001 theta*_i)
# по достижимым членам в фиксированном порядке индексов побитово совпадает
# для любого числа воркеров P (значение книги: S = 1288.55696516).
#
# Протокол (замороженный, как в zermelo.main): один последовательный
# референсный ансамбль служит источником контрольной суммы и JIT-прогревом;
# затем для каждого P один нетаймированный разогревочный проход и
# 3 таймированных прохода ансамбля; медиана = средний из 3 замеров.  Числа
# воркеров задаются в командной строке (любые положительные целые,
# несколько можно перебрать за один запуск):
# Запуск:  julia -t <T> bench_parallel.jl <воркеры> [<воркеры> ...]   (T >= максимуму)
# Строка каждого числа воркеров в ../results/speedup_22_julia_h2.csv
# создаётся/обновляется (заголовок пишется при первом создании); столбец
# speedup пересчитывается относительно сохранённой медианы workers = 1,
# поэтому сначала запустите workers = 1.

BENCH_INCLUDE = true
include(joinpath(@__DIR__, "zermelo.jl"))   # замороженная эталонная реализация (main защищён)

# Один полный проход ансамбля с P порождёнными задачами-чанками по
# округлённым границам — для любого P, делящего M, разбиение в точности
# совпадает с замороженным run_ensemble (chunk = div(M, P)), а форма
# остаётся корректной для произвольных P (например, 12, 20, 24 на
# 24-ядерной машине).  Возвращает (checksum, skipped): контрольная сумма
# накапливается в фиксированном порядке индексов по достижимым членам.
function bench_ensemble(P::Int)
    results = Vector{Union{Tuple{Float64, Float64, Float64}, Nothing}}(undef, M)
    bounds = [round(Int, M * p / P) for p in 0:P]
    tasks = Vector{Task}(undef, P)
    for p in 1:P
        tasks[p] = Threads.@spawn begin
            for i in (bounds[p] + 1):bounds[p + 1]
                results[i] = member_solve(i)
            end
        end
    end
    fetch.(tasks)
    checksum = 0.0
    skipped = 0
    for i in 1:M
        if results[i] === nothing
            skipped += 1
        else
            T_i, ts_i, th_i = results[i]
            checksum += T_i + 0.01 * ts_i + 0.001 * th_i
        end
    end
    return checksum, skipped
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
    skipped_ref = 0
    for i in 1:M
        r = member_solve(i)
        if r === nothing
            skipped_ref += 1
        else
            T_i, ts_i, th_i = r
            ref += T_i + 0.01 * ts_i + 0.001 * th_i
        end
    end
    skipped_ref > 0 && println("ансамбль: пропущено (недостижимых) = ", skipped_ref)
    @printf("референсная контрольная сумма S=%.12g\n", ref)

    for w in ps
        bench_ensemble(w)                        # разогрев (без таймирования)
        times = Float64[]
        for _ in 1:3
            t0 = time_ns()
            cks, sk = bench_ensemble(w)
            push!(times, (time_ns() - t0) / 1e9)
            cks == ref || error("контрольная сумма разошлась по reps/числам воркеров: $cks vs $ref")
            sk == skipped_ref ||
                error("число пропущенных изменилось по reps/числам воркеров: $sk vs $skipped_ref")
        end
        @printf("workers=%d контрольная сумма=%.12g секунды=%s\n", w, ref,
                join([@sprintf("%.6f", t) for t in sort(times)], " "))
        sort!(times)
        write_speedup_row(joinpath(outdir, "speedup_22_julia_h2.csv") ,
                          w, times[2], times[1], times[2], times[3])
    end
    println("записан speedup_22_julia_h2.csv")
end

main()
