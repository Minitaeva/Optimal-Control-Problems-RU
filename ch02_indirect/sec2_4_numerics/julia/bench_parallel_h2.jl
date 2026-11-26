# Параллельный бенчмарк эксперимента sec2_4 (книга, раздел 2.4.3, "Parallel
# Shooting and Reproducibility").  Параллельная единица — замороженный
# эксперимент раздела: 64 независимые цели стрельбы
#     q_i = 0.3 + 0.005 i,  i = 1, ..., 64,
# каждая решается бракетированным защищённым Ньютоном по невязке
# осциллятора, интегрируемой RK4.  Замороженная реализация принадлежит
# numerics.jl и включается отсюда (её вызов main() на верхнем уровне
# пропускается защитой BENCH_INCLUDE); стридный ensemble(p) порождает ровно
# P задач, пишущих в массив с фиксированными индексами, поэтому он
# корректен для произвольных P (например, 12, 20, 24 на 24-ядерной машине).
# Результаты собираются в порядке индексов и суммируются; контрольная
# сумма
#     S = sum_i root_i
# должна воспроизводиться КАЖДЫМ таймированным повторением ТОЧНО (значение
# книги примерно -6.29771872826; побитовое совпадение между языками не
# предполагается).
#
# Протокол (замороженный, как в numerics.main): один последовательный
# референсный ансамбль служит источником контрольной суммы и JIT-прогревом;
# затем для каждого P один нетаймированный разогревочный проход и
# 3 таймированных прохода ансамбля; медиана = средний из 3 замеров.  Числа
# воркеров задаются в командной строке (любые положительные целые,
# несколько можно перебрать за один запуск):
# Запуск:  julia -t <T> bench_parallel.jl <воркеры> [<воркеры> ...]   (T >= максимуму)
# Строка каждого числа воркеров в ../results/speedup_24_julia_h2.csv
# создаётся/обновляется (заголовок пишется при первом создании); столбец
# speedup пересчитывается относительно сохранённой медианы workers = 1,
# поэтому сначала запустите workers = 1.

BENCH_INCLUDE = true
include(joinpath(@__DIR__, "numerics.jl"))   # замороженная эталонная реализация (main защищён)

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
    checksum = ensemble(1)
    println("референсная контрольная сумма sum_roots=", @sprintf("%.15g", checksum))

    for w in ps
        ensemble(w)                              # разогрев (без таймирования)
        times = Float64[]
        for _ in 1:3
            local s
            t0 = time_ns()
            s = ensemble(w)
            push!(times, (time_ns() - t0) / 1e9)
            @assert s == checksum "контрольная сумма не побитово идентична по P / повторениям"
        end
        @printf("workers=%d контрольная сумма=%.15g секунды=%s\n", w, checksum,
                join([@sprintf("%.6f", t) for t in sort(times)], " "))
        sort!(times)
        write_speedup_row(joinpath(outdir, "speedup_24_julia_h2.csv") ,
                          w, times[2], times[1], times[2], times[3])
    end
    println("записан speedup_24_julia_h2.csv")
end

main()
