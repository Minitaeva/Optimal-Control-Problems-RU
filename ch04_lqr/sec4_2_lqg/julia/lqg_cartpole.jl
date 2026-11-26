# LQG-управление маятником на тележке: фильтр Калмана, EKF, стохастический замкнутый контур.
# Единый источник истины: _work/ch04/SPEC.md, разделы 0, 1, 2 (зеркалирует python/lqg_cartpole.py).
#   x = [x, dx, phi, dphi], phi отсчитывается от ВЕРХНЕГО положения равновесия (phi=0);
#   возмущение силы d(t) входит в силу тележки как управление: u_total = u + d, u = -K*xhat;
#   измерения y = [x, phi] + v, реализации шума ЧИТАЮТСЯ из общих CSV-файлов
#   results/noise/run{01..32}_{dist,meas}.csv (однократно сгенерированы python/gen_noise.py,
#   seed 20260704) — случайности во время исполнения ни на одной платформе нет.
# LQR-усиление K: схема проектирования sec4_1 — ZOH-дискретизация Тейлора-2 при Ts = 0.01 с
# (Ad = I + Ts*A + Ts^2/2*A^2, Bd = Ts*B + Ts^2/2*A*B, Qd = Ts*Q + Ts^2/2*(A'Q+QA),
# Rd = Ts*R) + дискретное ДАРЕ итерациями значения из P=0.
# KF  : прогноз xhat- = Ad*xhat + Bd*u_applied; P- = Ad*P*Ad' + Wd,
#       Wd = sig_d^2*Ts*(Gd Gd'), Gd = Ts*G + Ts^2/2*A*G, G = B; стандартная коррекция,
#       C = [[1,0,0,0],[0,0,1,0]], R_kf = diag(sig_x^2, sig_phi^2).
# EKF : прогноз через нелинейную правую часть по RK4 (ZOH-управление, dt = 0.01);
#       якобиан центральными разностями (h = 1e-6) в ПРОГНОЗИРУЕМОМ состоянии;
#       Fd = I + Ts*F + Ts^2/2*F*F; P- = Fd*P*Fd' + Wd; коррекция та же, что у KF.
# Оценителю подаётся ПРИМЕНЁННОЕ (после насыщения) управление; d ему неизвестен.
# Стоимость: САМОСТОЯТЕЛЬНЫЙ ДИСКРЕТНЫЙ критерий J_d = sum_k Ts*(x'Qx + u'Ru) (сумма
# прямоугольников); точная ZOH-дискретизация непрерывного критерия дала бы перекрёстное
# слагаемое x-u, которым при Ts = 0.01 с пренебрегаем.
# Запуск из корня раздела (sec4_2_lqg/), чтобы результаты results/noise были доступны,
# с JULIA_NUM_THREADS=W для параллельного ансамбля (параллельная единица = Монте-Карло из 32 прогонов).
using Printf
using LinearAlgebra
using Base.Threads

const MM = 1.0; const MPOLE = 0.1; const LEL = 0.5; const GRAV = 9.81
const USAT = 10.0
const QM = [1.0 0.0 0.0 0.0; 0.0 0.1 0.0 0.0; 0.0 0.0 10.0 0.0; 0.0 0.0 0.0 0.1]
const RR = 1.0
const TS = 0.01; const T_SIM = 10.0
const NSTEPS = 1000
const MRUNS = 32
const X0_TRUE = [0.0, 0.0, 0.2, 0.0]   # истинное начальное состояние, каждый прогон
const SIGD = 0.5; const SIGX = 0.01; const SIGPHI = 0.01
const NRIC = 20000; const TOLRIC = 1e-12
const KRMSE = 100                       # RMSE оценки при t >= 1 с (k >= 100)
const PSAMPLES = (100, 500, 1000)       # индексы выборки V4 (t = 1, 5, 10 с)
const CC = [1.0 0.0 0.0 0.0; 0.0 0.0 1.0 0.0]
const RKF = [SIGX*SIGX 0.0; 0.0 SIGPHI*SIGPHI]
const I4 = Matrix(1.0I, 4, 4)

function rhs(x, u)
    # Нелинейная правая часть f(x,u), u = ПОЛНАЯ сила на тележке (управление + возмущение).
    s, c = sin(x[3]), cos(x[3])
    den = MM + MPOLE*s*s
    ddx = (u + MPOLE*LEL*x[4]^2*s - MPOLE*GRAV*s*c)/den
    ddphi = (-c*(u + MPOLE*LEL*x[4]^2*s) + (MM + MPOLE)*GRAV*s)/(LEL*den)
    [x[2], ddx, x[4], ddphi]
end

function linear_ab()
    # Аналитическая линеаризация в верхнем положении равновесия (как в sec4_1).
    A = [0.0 1.0 0.0 0.0
         0.0 0.0 -MPOLE*GRAV/MM 0.0
         0.0 0.0 0.0 1.0
         0.0 0.0 (MM + MPOLE)*GRAV/(LEL*MM) 0.0]
    B = [0.0, 1.0/MM, 0.0, -1.0/(LEL*MM)]
    A, B
end

function jac_numeric(x, u, h=1e-6)
    # Якобиан rhs центральными разностями в (x, u); используется EKF (и проверкой V1).
    F = zeros(4, 4)
    for j in 1:4
        e = zeros(4); e[j] = h
        F[:, j] = (rhs(x .+ e, u) .- rhs(x .- e, u)) ./ (2*h)
    end
    F
end

function discretize(A, B)
    # ZOH-дискретизация усечением ряда Тейлора 2-го порядка (фиксированные формулы проектирования).
    Ad = I4 .+ TS .* A .+ 0.5 .* TS^2 .* (A*A)
    Bd = TS .* B .+ 0.5 .* TS^2 .* (A*B)
    Qd = TS .* QM .+ 0.5 .* TS^2 .* (A'QM .+ QM*A)
    Rd = TS * RR
    Ad, Bd, Qd, Rd
end

function dare(Ad, Bd, Qd, Rd)
    # Дискретное ДАРЕ итерациями значения из P=0. Сходится монотонно к стабилизирующему
    # решению при стабилизируемости (Ad,Bd) и детектируемости (Ad, Qd^0.5);
    # вызывающий код проверяет достижение точности (iters < NRIC), невязку ДАРЕ (V2) и
    # rho(Ad - Bd K) (V3).
    P = zeros(4, 4)
    iters = 0
    local K
    for _ in 1:NRIC
        iters += 1
        S = Rd + (Bd' * P * Bd)
        K = (Bd' * P * Ad) ./ S
        Pn = Qd .+ Ad' * P * (Ad .- Bd * K)
        err = norm(Pn - P) / max(norm(P), 1e-300)
        P = Pn
        err < TOLRIC && break
    end
    S = Rd + (Bd' * P * Bd)
    K = (Bd' * P * Ad) ./ S
    P, K, iters
end

function rk4(x, u, dt)
    # Один шаг RK4 с фиксированным шагом и ZOH-управлением (u постоянно на шаге).
    k1 = rhs(x, u)
    k2 = rhs(x .+ 0.5 .* dt .* k1, u)
    k3 = rhs(x .+ 0.5 .* dt .* k2, u)
    k4 = rhs(x .+ dt .* k3, u)
    x .+ dt .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4) ./ 6.0
end

function kf_update(xhatm, Pm, y1, y2)
    # Стандартная коррекция KF/EKF с фиксированными C и R_kf.
    S2 = CC * Pm * CC' .+ RKF
    det = S2[1, 1]*S2[2, 2] - S2[1, 2]*S2[2, 1]
    invS = [S2[2, 2] -S2[1, 2]; -S2[2, 1] S2[1, 1]] ./ det   # аналитическое обращение 2x2
    Kg = Pm * CC' * invS
    innov = [y1 - (CC*xhatm)[1], y2 - (CC*xhatm)[2]]
    xhat = xhatm .+ Kg * innov
    P = (I4 .- Kg * CC) * Pm
    xhat, P, maximum(abs.(P - transpose(P)))
end

function design()
    A, B = linear_ab()
    v1 = maximum(abs.(A - jac_numeric(zeros(4), 0.0)))
    Ad, Bd, Qd, Rd = discretize(A, B)
    P, K, iters = dare(Ad, Bd, Qd, Rd)
    v2 = norm(Qd .+ Ad'P*Ad .- P .- Ad'P*Bd*K)
    v3 = maximum(abs.(eigvals(Ad .- Bd*K)))
    # Матрица входа возмущения G входит так же, как управление (здесь G = B).
    Gd = TS .* B .+ 0.5 .* TS^2 .* (A*B)
    Wd = SIGD^2 * TS * (Gd * Gd')
    A, Ad, Bd, P, K, iters, v1, v2, v3, Wd
end

function simulate_run(dist, xn, phin, Ad, Bd, K, Wd)
    # Один прогон Монте-Карло: истинный объект + контур KF + контур EKF на одном и том же шуме.
    out = Vector{NTuple{6,Float64}}(undef, 2)
    for (i, est) in enumerate((:kf, :ekf))
        x = copy(X0_TRUE)
        xhat = zeros(4)
        P = copy(I4)
        J = 0.0; sx = 0.0; sph = 0.0; nrm = 0
        asym_max = 0.0; mineig_min = Inf; trace_min = Inf
        for k in 1:NSTEPS
            u_raw = -(K * xhat)[1]
            J += TS * ((x' * QM * x) + RR * u_raw^2)
            u = clamp(u_raw, -USAT, USAT)          # применённое управление (после насыщения)
            x = rk4(x, u + dist[k], TS)            # истинный объект с возмущением
            y1 = x[1] + xn[k]; y2 = x[3] + phin[k] # зашумлённое измерение x и phi
            if est == :kf
                xhatm = Ad * xhat .+ Bd .* u
                Pm = Ad * P * Ad' .+ Wd
            else
                xhatm = rk4(xhat, u, TS)           # нелинейный прогноз, ZOH-управление
                F = jac_numeric(xhatm, u)          # якобиан в ПРОГНОЗИРУЕМОМ состоянии
                Fd = I4 .+ TS .* F .+ 0.5 .* TS^2 .* (F*F)
                Pm = Fd * P * Fd' .+ Wd
            end
            xhat, P, asym = kf_update(xhatm, Pm, y1, y2)
            asym_max = max(asym_max, asym)
            if k in PSAMPLES
                mineig_min = min(mineig_min, eigmin(Symmetric(P)))
                trace_min = min(trace_min, tr(P))
            end
            if k >= KRMSE                          # ошибка оценки при t >= 1 с
                ex = x[1] - xhat[1]
                eph = x[3] - xhat[3]
                sx += ex*ex
                sph += eph*eph
                nrm += 1
            end
        end
        out[i] = (sqrt(sx/nrm), sqrt(sph/nrm), J, asym_max, mineig_min, trace_min)
    end
    out[1], out[2]
end

function load_noise(dir)
    # Общие реализации шума из CSV-файлов (однократно сгенерированы gen_noise.py).
    noise = Vector{NTuple{3,Vector{Float64}}}(undef, MRUNS)
    for r in 1:MRUNS
        dlines = readlines(joinpath(dir, @sprintf("run%02d_dist.csv", r)))
        d = [parse(Float64, l) for l in dlines[2:end]]
        mlines = readlines(joinpath(dir, @sprintf("run%02d_meas.csv", r)))
        xn = Float64[]; phin = Float64[]
        for l in mlines[2:end]
            parts = split(l, ',')
            push!(xn, parse(Float64, parts[1]))
            push!(phin, parse(Float64, parts[2]))
        end
        noise[r] = (d, xn, phin)
    end
    noise
end

function run_ensemble(noise, Ad, Bd, K, Wd)
    # Параллельная единица: один полный ансамбль из 32 прогонов (детерминирован
    # при любом числе потоков).
    kf = Vector{NTuple{6,Float64}}(undef, MRUNS)
    ekf = Vector{NTuple{6,Float64}}(undef, MRUNS)
    @threads for r in 1:MRUNS
        d, xn, phin = noise[r]
        a, b = simulate_run(d, xn, phin, Ad, Bd, K, Wd)
        kf[r] = a
        ekf[r] = b
    end
    kf, ekf
end

function agg_est(mets)
    # Контрольные суммы/агрегаты по ансамблю (суммы и средние в порядке прогонов).
    rx = [m[1] for m in mets]
    rp = [m[2] for m in mets]
    Js = [m[3] for m in mets]
    mx = sum(rx)/MRUNS
    mp = sum(rp)/MRUNS
    (rmse_x_sum = sum(rx), rmse_x_mean = mx,
     rmse_x_std = sqrt(sum((rx .- mx) .^ 2)/MRUNS),
     rmse_phi_sum = sum(rp), rmse_phi_mean = mp,
     rmse_phi_std = sqrt(sum((rp .- mp) .^ 2)/MRUNS),
     J_mean = sum(Js)/MRUNS,
     asym_max = maximum(m[4] for m in mets),
     mineig_min = minimum(m[5] for m in mets),
     trace_min = minimum(m[6] for m in mets))
end

function print_checksums(akf, aekf)
    @printf("rmse_x_sum_kf=%.12f\n", akf.rmse_x_sum)
    @printf("rmse_phi_sum_kf=%.12f\n", akf.rmse_phi_sum)
    @printf("J_mean_kf=%.12f\n", akf.J_mean)
    @printf("rmse_x_sum_ekf=%.12f\n", aekf.rmse_x_sum)
    @printf("rmse_phi_sum_ekf=%.12f\n", aekf.rmse_phi_sum)
    @printf("J_mean_ekf=%.12f\n", aekf.J_mean)
    @printf("rmse_x_mean_kf=%.12f\n", akf.rmse_x_mean)
    @printf("rmse_x_std_kf=%.12f\n", akf.rmse_x_std)
    @printf("rmse_phi_mean_kf=%.12f\n", akf.rmse_phi_mean)
    @printf("rmse_phi_std_kf=%.12f\n", akf.rmse_phi_std)
    @printf("rmse_x_mean_ekf=%.12f\n", aekf.rmse_x_mean)
    @printf("rmse_x_std_ekf=%.12f\n", aekf.rmse_x_std)
    @printf("rmse_phi_mean_ekf=%.12f\n", aekf.rmse_phi_mean)
    @printf("rmse_phi_std_ekf=%.12f\n", aekf.rmse_phi_std)
    @printf("asym_max_kf=%.3e\n", akf.asym_max)
    @printf("asym_max_ekf=%.3e\n", aekf.asym_max)
    @printf("mineig_min_kf=%.3e\n", akf.mineig_min)
    @printf("mineig_min_ekf=%.3e\n", aekf.mineig_min)
end

function write_csv(path, kf, ekf)
    open(path, "w") do f
        @printf(f, "run,rmse_x_kf,rmse_phi_kf,J_kf,rmse_x_ekf,rmse_phi_ekf,J_ekf\n")
        for r in 1:MRUNS
            @printf(f, "%d,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e\n",
                    r, kf[r][1], kf[r][2], kf[r][3], ekf[r][1], ekf[r][2], ekf[r][3])
        end
    end
end

function write_summary(path, K, P, iters, v1, v2, v3, akf, aekf, kf, ekf)
    open(path, "w") do f
        @printf(f, "{\n")
        @printf(f, "  \"checks\": {\"V1\": %.6e, \"V2\": %.6e, \"V3\": %.12f, \"riccati_iters\": %d},\n", v1, v2, v3, iters)
        @printf(f, "  \"K_baseline\": [%.15f, %.15f, %.15f, %.15f],\n", K[1], K[2], K[3], K[4])
        @printf(f, "  \"K_sum\": %.12f,\n", sum(K))
        @printf(f, "  \"P_sum\": %.12f,\n", sum(P))
        for (tag, a) in (("kf", akf), ("ekf", aekf))
            @printf(f, "  \"rmse_x_sum_%s\": %.12f,\n", tag, a.rmse_x_sum)
            @printf(f, "  \"rmse_x_mean_%s\": %.12f,\n", tag, a.rmse_x_mean)
            @printf(f, "  \"rmse_x_std_%s\": %.12f,\n", tag, a.rmse_x_std)
            @printf(f, "  \"rmse_phi_sum_%s\": %.12f,\n", tag, a.rmse_phi_sum)
            @printf(f, "  \"rmse_phi_mean_%s\": %.12f,\n", tag, a.rmse_phi_mean)
            @printf(f, "  \"rmse_phi_std_%s\": %.12f,\n", tag, a.rmse_phi_std)
            @printf(f, "  \"J_mean_%s\": %.12f,\n", tag, a.J_mean)
            @printf(f, "  \"asym_max_%s\": %.6e,\n", tag, a.asym_max)
            @printf(f, "  \"mineig_min_%s\": %.6e,\n", tag, a.mineig_min)
            @printf(f, "  \"trace_min_%s\": %.6e,\n", tag, a.trace_min)
        end
        write(f, "  \"per_run\": [\n")
        for r in 1:MRUNS
            @printf(f, "    {\"run\": %d, \"rmse_x_kf\": %.12e, \"rmse_phi_kf\": %.12e, \"J_kf\": %.12e, \"rmse_x_ekf\": %.12e, \"rmse_phi_ekf\": %.12e, \"J_ekf\": %.12e}%s\n",
                    r, kf[r][1], kf[r][2], kf[r][3], ekf[r][1], ekf[r][2], ekf[r][3], r < MRUNS ? "," : "")
        end
        @printf(f, "  ]\n}\n")
    end
end

function run()
    A, Ad, Bd, P, K, iters, v1, v2, v3, Wd = design()
    @printf("V1_linearization_max=%.3e\n", v1)
    @printf("V2_riccati_residual=%.3e\n", v2)
    @printf("V3_spectral_radius=%.12f\n", v3)
    @printf("riccati_iters=%d\n", iters)
    @printf("dare_tol_reached=%s\n", iters < NRIC ? "true" : "false")
    @printf("K_sum=%.12f P_sum=%.12f\n", sum(K), sum(P))
    noise = load_noise("results/noise")
    kf, ekf = run_ensemble(noise, Ad, Bd, K, Wd)
    akf, aekf = agg_est(kf), agg_est(ekf)
    print_checksums(akf, aekf)
    mkpath("results")
    write_csv(joinpath("results", "lqg_julia.csv"), kf, ekf)
    write_summary(joinpath("results", "summary_julia.json"), K, P, iters, v1, v2, v3, akf, aekf, kf, ekf)
    println("results/lqg_julia.csv and results/summary_julia.json written")
end

# Пропустить обычный запуск, когда файл включается из bench_parallel.jl.
if get(ENV, "LQG_BENCH", "") != "1"
    run()
end