# Измеренные дважды буферизованные беллмановские прогоны на периодических декартовых сетках (порт scaling.py на Julia).
#
# Копия для host-2 (Intel Core Ultra 9 275HX, 8 P-ядер + 16 E-ядер = 24 логических ядра; сетка воркеров 1..24).
# Протокол в остальном идентичен бенчмарку host-1.
#
# Запуск: `julia -t W scaling_h2.jl`: один запуск измеряет ОДНО число воркеров (W = Threads.nthreads(),
# драйвер перебирает W из 1, 2, 4, 8, 12, 16, 20, 24) и дописывает три строки (размерность 2, 3, 4) в
# ../results/scaling_julia_h2.csv рядом с этой папкой. Перед новым прогоном удалите CSV.
# Равенство массивов между разными числами воркеров проверяет драйвер по столбцу контрольной суммы:
# последовательная сумма — детерминированная функция бит-в-бит совпадающего итогового массива.
#
# Бит-в-бит точность относительно портов на Python/C#: начальное значение i/n — IEEE-деление точных
# целых; в каждом узле best = old[i] + 0.01, затем минимум с соседями (shifted-1) и (shifted+1) + 0.01;
# циклический сдвиг delta*(1-grid), умноженный на stride. Контрольная сумма в CSV — последовательная
# сумма слева направо, поэтому её младшие биты могут отличаться от столбца Python (попарное
# суммирование); сами итоговые массивы здесь проверяются на бит-в-бит совпадение между повторениями.
#
# Для хронометража используется time_ns(), потому что time() имеет шаг ~1 мс в Windows. Как и в
# Python-бенчмарке, измеряемый интервал покрывает весь цикл прогонов. Это не межъязыковой бенчмарк.
const GRID = 24
const ITERATIONS = 20
const REPS = 3
const DIMS = (2, 3, 4)
const WORKER_GRID = (1, 2, 4, 8, 12, 16, 20, 24)
const CSV_NAME = "scaling_julia_h2.csv"

function sweep!(newv, oldv, grid, stride, lo, hi) # lo..hi включительно, 1-базовые
    @inbounds for i0 in (lo - 1):(hi - 1) # 0-базовый линейный индекс, как в ядре NumPy
        coord = (i0 ÷ stride) % grid
        best = oldv[i0 + 1] + 0.01
        down = (coord - 1 < 0) ? (grid - 1) * stride : -stride  # delta=-1 при завороте: delta*(1-grid)
        best = min(best, oldv[i0 + down + 1] + 0.01)
        up = (coord + 1 >= grid) ? (1 - grid) * stride : stride # delta=+1 при завороте: delta*(1-grid)
        best = min(best, oldv[i0 + up + 1] + 0.01)
        newv[i0 + 1] = best
    end
end

function benchmark(dim, grid, workers, iterations)
    n = grid^dim
    oldv = [(i - 1) / n for i in 1:n] # (double)i/n, IEEE-деление точных целых
    newv = Vector{Float64}(undef, n)
    chunks = [(n * i ÷ workers, n * (i + 1) ÷ workers) for i in 0:(workers - 1)]
    start = time_ns()
    for k in 0:(iterations - 1)
        stride = grid^(k % dim)
        Threads.@threads for c in eachindex(chunks)
            a, b = chunks[c]
            sweep!(newv, oldv, grid, stride, a + 1, b)
        end
        oldv, newv = newv, oldv
    end
    elapsed = (time_ns() - start) / 1e9
    return elapsed, oldv
end

function bitsame(a, b)
    length(a) == length(b) || return false
    @inbounds for i in eachindex(a)
        isequal(a[i], b[i]) || return false # бит-в-бит одинаковые double (различает -0.0 и NaN)
    end
    return true
end

function seqsum(v) # последовательная сумма слева направо; sum() применяет попарное суммирование
    s = 0.0
    @inbounds for x in v
        s += x
    end
    return s
end

function main()
    workers = Threads.nthreads()
    workers in WORKER_GRID || error("запускайте с -t W, где W из $WORKER_GRID, получено $workers")
    dest = abspath(joinpath(@__DIR__, "..", "results"))
    mkpath(dest)
    csv = joinpath(dest, CSV_NAME)
    rows = []
    for dim in DIMS
        runs = [benchmark(dim, GRID, workers, ITERATIONS) for _ in 1:REPS]
        elapsed = sort([run[1] for run in runs])[2] # медиана трёх повторений
        baseline = runs[1][2]
        all(run -> bitsame(run[2], baseline), runs) || error("массивы повторений различаются при dim=$dim workers=$workers")
        push!(rows, (dim, GRID, GRID^dim, workers, elapsed, seqsum(baseline), 16 * GRID^dim))
    end
    need_header = !isfile(csv) || filesize(csv) == 0
    open(csv, "a") do io
        need_header && println(io, "dimension,nodes_per_axis,states,workers,median_seconds,checksum,two_array_bytes")
        for row in rows
            println(io, join(row, ","))
        end
    end
    println(csv)
    for row in rows
        println(row)
    end
end

main()
