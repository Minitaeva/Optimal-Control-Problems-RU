# LQR-управление ориентацией твёрдого тела: перевод «из покоя в покой», замкнутый контур RK4.
# Модель (единый источник истины: _work/ch04/SPEC.md, раздел 3.1):
#   J = diag(200,150,100) кг·м^2, J*w_dot = u - w x (J w), q_dot = 0.5*q (x) [0;w]
#   (скалярная компонента первая, body->inertial); состояние синтеза X = [2*qv; w], где
#   A = [[0,I],[0,0]], B = [[0],[J^-1]], Q = diag(10,10,10,1,1,1), R = I, T_s = 0.01 с
#   (A^2 = 0 ⇒ ZOH Тейлора-2 точна). DARE методом value iteration (N=20000, tol 1e-12 отн.).
# Обратная связь на нелинейной модели: u = -K*[2*sign(q0)*qv; w], ограничение ±2 Н·м.
# Манёвр: поворот на 0.3 рад вокруг (1,1,1)/sqrt(3) к тождественной ориентации, dt = 0.01, T = 40 с.
using Printf
using LinearAlgebra

const JD = (200.0, 150.0, 100.0)
const USAT = 2.0
const QATT = diagm([10.0, 10.0, 10.0, 1.0, 1.0, 1.0])
const RATT = Matrix(1.0I, 3, 3)
const DTRIC, NRIC, TOLRIC = 0.01, 20000, 1e-12
const DTSIM = 0.01
const NSTEPS = Int(round(40.0 / DTSIM))
const THETA0 = 0.3
const AXIS0 = (1.0 / sqrt(3.0), 1.0 / sqrt(3.0), 1.0 / sqrt(3.0))
const THETAS = (0.1, 0.2, 0.3, 0.4)
const AXES = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
              (1.0 / sqrt(3.0), 1.0 / sqrt(3.0), 1.0 / sqrt(3.0)))

function qmul(a, b)
    [a[1]*b[1]-a[2]*b[2]-a[3]*b[3]-a[4]*b[4];
     a[1]*b[2]+a[2]*b[1]+a[3]*b[4]-a[4]*b[3];
     a[1]*b[3]-a[2]*b[4]+a[3]*b[1]+a[4]*b[2];
     a[1]*b[4]+a[2]*b[3]-a[3]*b[2]+a[4]*b[1]]
end

function design_ab()
    A = zeros(6, 6); A[1:3, 4:6] = Matrix(1.0I, 3, 3)
    B = zeros(6, 3); B[4, 1] = 1.0/JD[1]; B[5, 2] = 1.0/JD[2]; B[6, 3] = 1.0/JD[3]
    A, B
end

# ZOH-дискретизация усечением ряда Тейлора 2-го порядка (фиксированные формулы синтеза):
#   Ad = I + ts*A + ts^2/2*A^2, Bd = ts*B + ts^2/2*A*B,
#   Qd = ts*Q + ts^2/2*(A'Q + Q*A), Rd = ts*R.
function discretize(A, B, Q, R, ts)
    A2 = A*A
    Ad = Matrix(1.0I, size(A)...) + ts*A + 0.5*ts*ts*A2
    Bd = ts*B + 0.5*ts*ts*(A*B)
    Qd = ts*Q + 0.5*ts*ts*(A'*Q + Q*A)
    Rd = ts*R
    Ad, Bd, Qd, Rd
end

# Дискретное DARE методом value iteration из P=0; сходится монотонно к стабилизирующему
# решению, если (Ad,Bd) стабилизируема и (Ad, Qd^(1/2)) детектируема; вызывающий код проверяет
# достижение точности, невязку DARE и rho(Ad - Bd K). Дискретный критерий
# J_d = sum T_s*(x'Qx + u'Ru) — самостоятельная формулировка (точная ZOH-дискретизация
# непрерывного критерия добавляет перекрёстный член состояние–управление, которым
# пренебрегаем при T_s = 0.01 с / 1 с соответственно).
function dare(Ad, Bd, Qd, Rd)
    P = zeros(size(Ad)); iters = 0
    for _ in 1:NRIC
        iters += 1
        S = Rd + Bd'*P*Bd
        K = S\(Bd'*P*Ad)
        Pn = Qd + Ad'*P*(Ad - Bd*K)
        err = norm(Pn - P)/max(norm(P), 1e-300)
        P = Pn
        err < TOLRIC && break
    end
    S = Rd + Bd'*P*Bd
    K = S\(Bd'*P*Ad)
    P, K, iters
end

riccati_residual(Ad, Bd, Qd, Rd, P, K) =
    norm(Qd + Ad'*P*Ad - P - Ad'*P*Bd*K)

function rhs_att(q, w, u)
    qd = 0.5*qmul(q, [0.0, w[1], w[2], w[3]])
    jw = (JD[1]*w[1], JD[2]*w[2], JD[3]*w[3])
    wd = [(u[1]-(w[2]*jw[3]-w[3]*jw[2]))/JD[1];
          (u[2]-(w[3]*jw[1]-w[1]*jw[3]))/JD[2];
          (u[3]-(w[1]*jw[2]-w[2]*jw[1]))/JD[3]]
    qd, wd
end

# Один шаг RK4 с ZOH-управлением; кватернион нормируется ПОСЛЕ полного шага
# (фиксированный порядок операций на всех платформах).
function rk4_att(q, w, u, dt)
    q1, w1 = rhs_att(q, w, u)
    q2, w2 = rhs_att(q + 0.5*dt*q1, w + 0.5*dt*w1, u)
    q3, w3 = rhs_att(q + 0.5*dt*q2, w + 0.5*dt*w2, u)
    q4, w4 = rhs_att(q + dt*q3, w + dt*w3, u)
    qn = q + dt*(q1 + 2.0*q2 + 2.0*q3 + q4)/6.0
    wn = w + dt*(w1 + 2.0*w2 + 2.0*w3 + w4)/6.0
    qn = qn / sqrt(qn[1]^2 + qn[2]^2 + qn[3]^2 + qn[4]^2)
    qn, wn
end

# X = [2*sign(q0)*qv; w]: ошибка ориентации в ближайшей полусфере.
design_state(q, w) = [2.0*(q[1] >= 0.0 ? 1.0 : -1.0)*q[2]; 2.0*(q[1] >= 0.0 ? 1.0 : -1.0)*q[3];
                      2.0*(q[1] >= 0.0 ? 1.0 : -1.0)*q[4]; w[1]; w[2]; w[3]]

# Замкнутый переворот; u (до насыщения) сохраняется и входит в стоимость, J — прямоугольная сумма.
function rollout(K, q0, w0)
    qs = Matrix{Float64}(undef, NSTEPS+1, 4)
    ws = Matrix{Float64}(undef, NSTEPS+1, 3)
    us = Matrix{Float64}(undef, NSTEPS+1, 3)
    q = copy(q0); w = copy(w0)
    qs[1, :] = q; ws[1, :] = w
    J = 0.0
    for k in 1:NSTEPS
        X = design_state(q, w)
        u_raw = -(K*X)
        J += DTSIM*((X'*QATT*X) + (u_raw'*RATT*u_raw))
        u = max.(-USAT, min.(USAT, u_raw))
        q, w = rk4_att(q, w, u, DTSIM)
        qs[k+1, :] = q; ws[k+1, :] = w; us[k, :] = u_raw
    end
    us[NSTEPS+1, :] = -(K*design_state(q, w))
    qs, ws, us, J
end

# Проверка V1: максимум по траектории |2*acos(|q0|) - ||2*qv|||.
function v1_quat_angle(qs)
    m = 0.0
    for i in 1:size(qs, 1)
        q = qs[i, :]
        c = min(1.0, abs(q[1]))
        m = max(m, abs(2.0*acos(c) - 2.0*sqrt(q[2]^2 + q[3]^2 + q[4]^2)))
    end
    m
end

function write_traj(path, qs, ws, us)
    open(path, "w") do f
        @printf(f, "time,q0,q1,q2,q3,w1,w2,w3,u1,u2,u3\n")
        for k in 0:NSTEPS
            @printf(f, "%.12e,", k*DTSIM)
            for v in qs[k+1, :]; @printf(f, "%.12e,", v); end
            for v in ws[k+1, :]; @printf(f, "%.12e,", v); end
            for j in 1:2; @printf(f, "%.12e,", us[k+1, j]); end
            @printf(f, "%.12e\n", us[k+1, 3])
        end
    end
end

function run()
    outdir = length(ARGS) >= 1 ? ARGS[1] : "results"
    isdir(outdir) || mkpath(outdir)

    # Синтез: линейная модель, ZOH-дискретизация, дискретное DARE.
    A, B = design_ab()
    Ad, Bd, Qd, Rd = discretize(A, B, QATT, RATT, DTRIC)
    P, K, iters = dare(Ad, Bd, Qd, Rd)
    v2 = riccati_residual(Ad, Bd, Qd, Rd, P, K)
    v3 = maximum(abs.(eigvals(Ad - Bd*K)))
    @assert iters < NRIC "DARE tolerance not reached within N iterations"
    @assert v3 < 1.0 "closed loop unstable: rho(Ad - Bd K) >= 1"
    @printf("dare_tol_reached=%d\n", iters < NRIC ? 1 : 0)
    @printf("V2_riccati_residual=%.3e\n", v2)
    @printf("V3_spectral_radius=%.12f\n", v3)
    @printf("riccati_iters=%d\n", iters)

    # Номинальный переворот: 0.3 рад вокруг (1,1,1)/sqrt(3).
    q0 = [cos(0.5*THETA0); AXIS0[1]*sin(0.5*THETA0);
          AXIS0[2]*sin(0.5*THETA0); AXIS0[3]*sin(0.5*THETA0)]
    qs, ws, us, J = rollout(K, q0, zeros(3))
    v1 = v1_quat_angle(qs)
    @printf("V1_quat_angle_max=%.3e\n", v1)
    @printf("K_sum=%.12f P_sum=%.12f J_cost=%.12f\n", sum(K), sum(P), J)
    @printf("q_final=[%.12f,%.12f,%.12f,%.12f]\n", qs[end, 1], qs[end, 2], qs[end, 3], qs[end, 4])
    @printf("w_final=[%.12f,%.12f,%.12f]\n", ws[end, 1], ws[end, 2], ws[end, 3])
    @printf("u_max_abs=%.12f\n", maximum(abs.(us)))

    write_traj(joinpath(outdir, "traj_attitude_julia.csv"), qs, ws, us)

    # Параллельный артефакт: ансамбль из 16 переворотов (4 угла × 4 оси).
    ens = 0.0
    for th in THETAS, ax in AXES
        q0e = [cos(0.5*th); ax[1]*sin(0.5*th); ax[2]*sin(0.5*th); ax[3]*sin(0.5*th)]
        _, _, _, Je = rollout(K, q0e, zeros(3))
        ens += Je
    end
    @printf("ens_J_sum=%.12f\n", ens)
end
run()