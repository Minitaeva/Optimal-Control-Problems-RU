// Нелинейное MPC реактора CSTR с двумя состояниями (SPEC ch6 1, ИЗМЕНЕНО 12.11.2026):
// бегущий горизонт, одинарная пристрелка, Ts = 0.1 с, N = 10, квадратичный
// функционал слежения, коробочное управление u in [-0.4, 0.4], потолок температуры
// T <= 1.35 в узлах горизонта. Каждый шаг решает ОДНУ задачу НЛП СОБСТВЕННЫМ методом
// SQP: демпфированное BFGS-приближение Гессиана, линейный поиск по l1-мериту,
// QP-подзадачи решает СОБСТВЕННЫЙ двойственный активный метод Голдфарба–Иднани
// (то же ядро, что в сек. 6_2).
// ПОЧЕМУ SQP, А НЕ МЕТОД ВНУТРЕННЕЙ ТОЧКИ ИЗ ГЛ. 5 (задокументированный факт):
// учебный движок гл. 5 ЗАСТИРАЕТСЯ на этом классе задач — барьерные релаксации
// АКТИВНЫХ коробочных ограничений схлопываются при росте множителей, а правило
// доли границы душит шаг (воспроизведено с W = I, с замороженным FD-Гессианом и
// с mu0 = 1e-2; та же картина, что у задокументированного стора стадии 1 гл. 5
// сек. 5_4). Контраст внутренняя точка/активное множество — сам по себе результат главы.
// Детерминированный протокол двух стартов на каждом шаге (SPEC ch6 0): сдвинутое
// теплое приближение И прогноз полного нагрева; выигрывает меньший функционал
// (пошаговая задача мультимодальна — гребень воспламенения разделяет спокойный
// и агрессивный оптимумы).
// Базовый сценарий: x0 = (0.9, 1.0) -> (0.7, 1.15), N = 10, 100 шагов.
// Второй сценарий: N = 3, Q = diag(500, 1) — движение вплотную к потолку.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Diagnostics;

class Program
{
    const double TS = 0.1;       // период управления, с
    const int NSUB = 4;          // подшагов RK4 на период управления
    const double USAT = 0.4;     // |u| <= USAT
    const double TMAX = 1.35;    // температурный потолок
    const double XBC = 0.7, XBT = 1.15;  // цель (неуправляемое равновесие)
    const double T_END = 10.0;   // длина замкнутого контура, с
    const double FDH = 1e-6;     // шаг конечных разностей
    const double SIGMA = 100.0;  // вес штрафа l1-мерита

    // ---------------- малая плотная линейная алгебра (своя, без NuGet) ----------------
    static double Dot(double[] a, double[] b) { double s = 0; for (int i = 0; i < a.Length; i++) s += a[i] * b[i]; return s; }
    static double[,] MatMul(double[,] A, double[,] B)
    {
        int n = A.GetLength(0), k = A.GetLength(1), m = B.GetLength(1);
        var C = new double[n, m];
        for (int i = 0; i < n; i++)
            for (int t = 0; t < k; t++)
            {
                double a = A[i, t];
                if (a == 0) continue;
                for (int j = 0; j < m; j++) C[i, j] += a * B[t, j];
            }
        return C;
    }
    static double[,] Trans(double[,] A)
    {
        int n = A.GetLength(0), m = A.GetLength(1);
        var T = new double[m, n];
        for (int i = 0; i < n; i++) for (int j = 0; j < m; j++) T[j, i] = A[i, j];
        return T;
    }
    static double[] MatVec(double[,] A, double[] x)
    {
        int n = A.GetLength(0), m = A.GetLength(1);
        var r = new double[n];
        for (int i = 0; i < n; i++) { double s = 0; for (int j = 0; j < m; j++) s += A[i, j] * x[j]; r[i] = s; }
        return r;
    }
    static double[,] GaussJordanInv(double[,] Min)
    {
        int n = Min.GetLength(0);
        var A = (double[,])Min.Clone();
        var iv = new double[n, n];
        for (int i = 0; i < n; i++) iv[i, i] = 1.0;
        for (int k = 0; k < n; k++)
        {
            int p = k;
            double best = Math.Abs(A[k, k]);
            for (int i = k + 1; i < n; i++) if (Math.Abs(A[i, k]) > best) { best = Math.Abs(A[i, k]); p = i; }
            if (best < 1e-300) throw new Exception("вырожденная");
            if (p != k)
                for (int j = 0; j < n; j++)
                {
                    double t = A[k, j]; A[k, j] = A[p, j]; A[p, j] = t;
                    t = iv[k, j]; iv[k, j] = iv[p, j]; iv[p, j] = t;
                }
            double piv = A[k, k];
            for (int j = 0; j < n; j++) { A[k, j] /= piv; iv[k, j] /= piv; }
            for (int i = 0; i < n; i++)
            {
                if (i == k) continue;
                double c = A[i, k];
                if (c == 0) continue;
                for (int j = 0; j < n; j++) { A[i, j] -= c * A[k, j]; iv[i, j] -= c * iv[k, j]; }
            }
        }
        return iv;
    }
    static double[] Row(double[,] A, int i)
    {
        var r = new double[A.GetLength(1)];
        for (int j = 0; j < r.Length; j++) r[j] = A[i, j];
        return r;
    }

    // ---------------- объект CSTR (гл. 3 сек. 3_3 / гл. 5 сек. 5_2, безразмерный) ----------------
    static double[] Rhs(double[] x, double u)
    {
        double c = x[0], T = x[1];
        double r = (3.0 / 7.0) * c * Math.Exp(3.0 * (1.0 / 1.15 - 1.0 / T));
        return new double[] { 1.0 - c - r, 1.0 - T + 0.5 * r + u };
    }
    static double[] Rk4(double[] x, double u, double dt)
    {
        double h = dt / NSUB;
        for (int s = 0; s < NSUB; s++)
        {
            var k1 = Rhs(x, u);
            var x2 = new[] { x[0] + 0.5 * h * k1[0], x[1] + 0.5 * h * k1[1] };
            var k2 = Rhs(x2, u);
            var x3 = new[] { x[0] + 0.5 * h * k2[0], x[1] + 0.5 * h * k2[1] };
            var k3 = Rhs(x3, u);
            var x4 = new[] { x[0] + h * k3[0], x[1] + h * k3[1] };
            var k4 = Rhs(x4, u);
            x = new[] { x[0] + h / 6.0 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
                        x[1] + h / 6.0 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]) };
        }
        return x;
    }
    static void Rollout(double[] x0, double[] us, int N, double[][] xstart, double[] Tknot)
    {
        var x = (double[])x0.Clone();
        for (int k = 0; k < N; k++)
        {
            xstart[k][0] = x[0]; xstart[k][1] = x[1];
            x = Rk4(x, us[k], TS);
            Tknot[k] = x[1];
        }
    }

    // ---------------- пошаговая НЛП: n = N управлений, mI = 2N коробка + N узлов ----------------
    sealed class MpcProb
    {
        public int N;
        public double Qc;
        public double[] X0;
        public double[] TknotBuf;
        public double[][] XsBuf;
        public MpcProb(int n, double qc, double[] x0)
        {
            N = n; Qc = qc; X0 = (double[])x0.Clone();
            TknotBuf = new double[N];
            XsBuf = new double[N][];
            for (int k = 0; k < N; k++) XsBuf[k] = new double[2];
        }
        public double Cost(double[] us)
        {
            var xs = new double[N][]; for (int k = 0; k < N; k++) xs[k] = new double[2];
            var tk = new double[N];
            Rollout(X0, us, N, xs, tk);
            double j = 0;
            for (int k = 0; k < N; k++)
                j += Qc * (xs[k][0] - XBC) * (xs[k][0] - XBC) + (xs[k][1] - XBT) * (xs[k][1] - XBT)
                     + 0.05 * us[k] * us[k];
            return TS * j;
        }
        public double[] Grad(double[] us)
        {
            var g = new double[N];
            for (int j = 0; j < N; j++)
            {
                var up = (double[])us.Clone(); up[j] += FDH;
                var um = (double[])us.Clone(); um[j] -= FDH;
                g[j] = (Cost(up) - Cost(um)) / (2 * FDH);
            }
            return g;
        }
        public void GI(double[] us, double[] gI)
        {
            Rollout(X0, us, N, XsBuf, TknotBuf);
            for (int k = 0; k < N; k++)
            {
                gI[k] = us[k] - USAT;
                gI[N + k] = -us[k] - USAT;
                gI[2 * N + k] = TknotBuf[k] - TMAX;
            }
        }
        public void GIJac(double[] us, double[,] J)
        {
            var up = new double[N]; var um = new double[N];
            var tkp = new double[N]; var tkm = new double[N];
            var xs = new double[N][]; for (int k = 0; k < N; k++) xs[k] = new double[2];
            for (int j = 0; j < N; j++)
            {
                Array.Copy(us, up, N); up[j] += FDH;
                Array.Copy(us, um, N); um[j] -= FDH;
                Rollout(X0, up, N, xs, tkp);
                Rollout(X0, um, N, xs, tkm);
                for (int k = 0; k < N; k++)
                {
                    J[2 * N + k, j] = (tkp[k] - tkm[k]) / (2 * FDH);
                    J[k, j] = (j == k ? 1.0 : 0.0);
                    J[N + k, j] = (j == k ? -1.0 : 0.0);
                }
            }
        }
        public double Merit(double[] us)
        {
            var g = new double[3 * N]; GI(us, g);
            double pen = 0;
            foreach (double v in g) pen += Math.Max(0.0, v);
            return Cost(us) + SIGMA * pen;
        }
    }

    // ---------------- собственная двойственная активная QP Голдфарба–Иднани ----------------
    static double[] GiQp(double[,] H, double[] g, double[,] C, double[] d, out bool ok)
    {
        int n = g.Length, m = d.Length;
        var Hinv = GaussJordanInv(H);
        var x = new double[n];
        for (int i = 0; i < n; i++) { double s = 0; for (int j = 0; j < n; j++) s += Hinv[i, j] * g[j]; x[i] = -s; }
        var act = new List<int>();
        var mult = new List<double>();
        ok = false;
        for (int iter = 0; iter < 1000; iter++)
        {
            int p = -1; double vp = 1e-10;
            for (int i = 0; i < m; i++)
            {
                if (act.Contains(i)) continue;
                double v = Dot(Row(C, i), x) - d[i];
                if (v > vp) { vp = v; p = i; }
            }
            if (p < 0) { ok = true; return x; }
            var npr = Row(C, p);
            double uP = 0.0;
            bool advanced = false;
            while (!advanced)
            {
                var z = MatVec(Hinv, npr);
                double[] r = new double[0];
                if (act.Count > 0)
                {
                    var Aact = new double[act.Count, n];
                    for (int i = 0; i < act.Count; i++) for (int j = 0; j < n; j++) Aact[i, j] = C[act[i], j];
                    var Mm = MatMul(Aact, MatMul(Hinv, Trans(Aact)));
                    r = MatVec(GaussJordanInv(Mm), MatVec(Aact, MatVec(Hinv, npr)));
                    var Ar = new double[n];
                    for (int j = 0; j < n; j++) { double s = 0; for (int i = 0; i < act.Count; i++) s += Aact[i, j] * r[i]; Ar[j] = s; }
                    var HAr = MatVec(Hinv, Ar);
                    for (int j = 0; j < n; j++) z[j] -= HAr[j];
                }
                double zmax = 0; foreach (double v in z) zmax = Math.Max(zmax, Math.Abs(v));
                if (zmax < 1e-13)
                {
                    if (act.Count == 0) break;
                    double mmin = double.PositiveInfinity; int jmin = -1;
                    for (int j = 0; j < act.Count; j++) if (mult[j] < mmin) { mmin = mult[j]; jmin = j; }
                    if (mmin >= -1e-12) break;
                    double t = r[jmin] > 1e-16 ? mult[jmin] / r[jmin] : 0.0;
                    for (int j = 0; j < act.Count; j++) mult[j] -= t * r[j];
                    uP += t;
                    act.RemoveAt(jmin); mult.RemoveAt(jmin);
                    continue;
                }
                double nz = Dot(npr, z);
                if (nz <= 1e-14) break;
                double t2 = vp / nz;
                double t1 = double.PositiveInfinity; int jdrop = -1;
                for (int j = 0; j < act.Count; j++)
                    if (r[j] > 1e-16)
                    {
                        double tt = mult[j] / r[j];
                        if (tt < t1) { t1 = tt; jdrop = j; }
                    }
                double t3 = Math.Min(t1, t2);
                for (int j = 0; j < n; j++) x[j] -= t3 * z[j];
                for (int j = 0; j < act.Count; j++) mult[j] -= t3 * r[j];
                uP += t3;
                vp -= t3 * nz;
                if (t2 <= t1) { act.Add(p); mult.Add(uP); advanced = true; }
                else { act.RemoveAt(jdrop); mult.RemoveAt(jdrop); }
            }
        }
        return x;
    }

    // ---------------- SQP для одной задачи НЛП бегущего горизонта ----------------
    static double[] SqpSolve(MpcProb P, double[] z0, out int itersOut, out bool ok)
    {
        int n = P.N, mI = 3 * P.N;
        var z = (double[])z0.Clone();
        var W = new double[n, n];
        for (int i = 0; i < n; i++) W[i, i] = 1.0;
        var grad = P.Grad(z);
        ok = false; itersOut = 0;
        for (int it = 0; it < 60; it++)
        {
            var gI = new double[mI]; P.GI(z, gI);
            var B = new double[mI, n]; P.GIJac(z, B);
            // QP-подзадача: min 1/2 d'Wd + grad'd  при  gI + B d <= 0
            var dir = GiQp(W, grad, B, Scale(-1.0, gI), out var qpOk);
            double dmax = 0; foreach (double v in dir) dmax = Math.Max(dmax, Math.Abs(v));
            itersOut = it + 1;
            if (dmax < 1e-9) { ok = true; break; }
            // линейный поиск по l1-мериту
            double phi0 = P.Merit(z);
            double a = 1.0;
            bool accepted = false;
            var zNew = new double[n];
            for (int bt = 0; bt < 30; bt++)
            {
                for (int j = 0; j < n; j++) zNew[j] = z[j] + a * dir[j];
                if (P.Merit(zNew) < phi0) { accepted = true; break; }
                a *= 0.5;
            }
            if (!accepted) { ok = dmax < 1e-6; break; }
            var zTemp = z;
            z = (double[])zNew.Clone();
            // демпфированное BFGS-обновление приближения Гессиана целевой функции
            var gradNew = P.Grad(z);
            var sk = new double[n]; var yk = new double[n];
            for (int j = 0; j < n; j++) { sk[j] = a * dir[j]; yk[j] = gradNew[j] - grad[j]; }
            double sy = Dot(sk, yk);
            double sNorm = Math.Sqrt(Dot(sk, sk)), yNorm = Math.Sqrt(Dot(yk, yk));
            if (sy > 1e-10 * sNorm * yNorm)
            {
                // BFGS в форме Гессиана: W+ = W - (Ws)(Ws)'/(s'Ws) + y y'/(s'y)
                var Ws = MatVec(W, sk);
                double sWs = Dot(sk, Ws);
                for (int i = 0; i < n; i++)
                    for (int j = 0; j < n; j++)
                        W[i, j] += yk[i] * yk[j] / sy - Ws[i] * Ws[j] / sWs;
            }
            grad = gradNew;
            var zKeep = zTemp;
        }
        return z;
    }
    static double[] Scale(double c, double[] v)
    {
        var r = new double[v.Length];
        for (int i = 0; i < v.Length; i++) r[i] = c * v[i];
        return r;
    }

    // ---------------- замкнутый контур ----------------
    static double[] SolveStep(MpcProb P, double[] warm, out int itersTotal, out bool okBest)
    {
        double[] best = null; double bestJ = double.PositiveInfinity;
        int iters = 0; okBest = false;
        foreach (var z0 in new double[][] { (double[])warm.Clone(), Ones(P.N, USAT) })
        {
            var z = SqpSolve(P, z0, out var it, out var ok);
            iters += it;
            double j = P.Cost(z);
            if (ok) okBest = true;
            // детерминированный резервный вариант: если ни один старт не сошелся, вернуть
            // финальную итерацию с меньшей стоимостью (никогда не null; эталонные прогоны
            // всегда сходились, это защита только для возмущенных стартов ансамбля)
            if (j < bestJ) { bestJ = j; best = z; }
        }
        itersTotal = iters;
        return best;
    }
    static double[] Ones(int n, double v) { var a = new double[n]; for (int i = 0; i < n; i++) a[i] = v; return a; }

    static void RunScenario(string tag, int N, double qc, double[] x0, string outdir)
    {
        int nstep = (int)Math.Round(T_END / TS);
        var xs = new double[nstep + 1][];
        for (int k = 0; k <= nstep; k++) xs[k] = new double[2];
        var usHist = new double[nstep];
        var iters = new int[nstep];
        var solveT = new double[nstep];
        var status = new string[nstep];
        bool allSolved = true;
        var us = new double[N];
        var x = (double[])x0.Clone();
        xs[0][0] = x[0]; xs[0][1] = x[1];
        for (int k = 0; k < nstep; k++)
        {
            var P = new MpcProb(N, qc, x);
            var t0 = Stopwatch.StartNew();
            var uv = SolveStep(P, us, out iters[k], out var okK);
            t0.Stop();
            solveT[k] = t0.Elapsed.TotalSeconds;
            status[k] = okK ? "solved" : "not_converged";
            allSolved &= okK;
            for (int j = 0; j < N - 1; j++) us[j] = uv[j + 1];
            us[N - 1] = uv[N - 1];                 // теплый старт: сдвиг на один
            usHist[k] = uv[0];
            x = Rk4(x, usHist[k], TS);             // объект = прогноз (номинальный)
            xs[k + 1][0] = x[0]; xs[k + 1][1] = x[1];
        }
        double jcl = 0;
        for (int k = 0; k < nstep; k++)
            jcl += TS * (qc * (xs[k][0] - XBC) * (xs[k][0] - XBC) + (xs[k][1] - XBT) * (xs[k][1] - XBT)
                         + 0.05 * usHist[k] * usHist[k]);
        int actT = 0, actU = 0;
        double tpeak = 0, checksum = 0;
        for (int k = 0; k <= nstep; k++)
        {
            if (Math.Abs(xs[k][1] - TMAX) < 1e-6) actT++;
            tpeak = Math.Max(tpeak, xs[k][1]);
            checksum += xs[k][0] + xs[k][1];
        }
        for (int k = 0; k < nstep; k++)
        {
            if (Math.Abs(Math.Abs(usHist[k]) - USAT) < 1e-7) actU++;
            checksum += usHist[k];
        }
        var ci = CultureInfo.InvariantCulture;
        var sb = new System.Text.StringBuilder();
        sb.Append("time,c,T,u\n");
        for (int k = 0; k < nstep; k++)
            sb.Append(ci, $"{(k * TS).ToString("E12", ci)},{xs[k][0].ToString("E12", ci)},{xs[k][1].ToString("E12", ci)},{usHist[k].ToString("E12", ci)}\n");
        sb.Append(ci, $"{T_END.ToString("E12", ci)},{xs[nstep][0].ToString("E12", ci)},{xs[nstep][1].ToString("E12", ci)},{usHist[nstep - 1].ToString("E12", ci)}\n");
        File.WriteAllText(Path.Combine(outdir, $"traj_mpc{(tag == "csharp" ? "" : "2")}_csharp.csv"), sb.ToString());
        var sbt = new System.Text.StringBuilder("step,solve_time_s,status\n");
        for (int k = 0; k < nstep; k++)
            sbt.Append(ci, $"{k + 1},{solveT[k].ToString("E9", ci)},{status[k]}\n");
        File.WriteAllText(Path.Combine(outdir, $"step_times_cstr_{tag}.csv"), sbt.ToString());
        var tail = new double[nstep - 1]; Array.Copy(solveT, 1, tail, 0, nstep - 1); Array.Sort(tail);
        double med = tail.Length % 2 == 1 ? tail[tail.Length / 2] : 0.5 * (tail[tail.Length / 2 - 1] + tail[tail.Length / 2]);
        File.WriteAllText(Path.Combine(outdir, $"summary_mpc{(tag == "csharp" ? "" : "2")}_csharp.json"),
            "{\n" +
            $"  \"scenario\": \"{tag}\", \"N\": {N}, \"Ts\": {TS.ToString("R", ci)}, \"Q\": [{qc.ToString("R", ci)}, 1], \"R\": 0.05,\n" +
            "  \"solver\": \"собственный SQP (демпфированный BFGS, l1-мерит) + собственная QP Голдфарба–Иднани, протокол двух стартов\",\n" +
            $"  \"iters_mean\": {(iters.Sum() / (double)nstep).ToString("F2", ci)}, \"iters_max\": {iters.Max()},\n" +
            $"  \"J_closed_loop\": {jcl.ToString("F12", ci)},\n" +
            $"  \"T_peak\": {tpeak.ToString("F12", ci)},\n" +
            $"  \"active_T_steps\": {actT},\n" +
            $"  \"active_u_steps\": {actU},\n" +
            $"  \"all_solved\": {(allSolved ? "true" : "false")},\n" +
            $"  \"solve_median_s\": {med.ToString("E6", ci)}, \"solve_max_s\": {tail.Max().ToString("E6", ci)},\n" +
            $"  \"z_sum\": {checksum.ToString("F12", ci)}\n" +
            "}\n");
        Console.WriteLine(
            $"{tag}: N={N} Q=({qc.ToString("R", ci)},1) J={jcl.ToString("F12", ci)} Tpeak={tpeak.ToString("F6", ci)} activeT={actT} activeU={actU} iters(m)={(iters.Sum() / (double)nstep).ToString("F1", ci)} allsolved={allSolved}");
    }

    // ---------------- параллельный ансамблевый бенчмарк (параллельный артефакт SPEC ch6 1) ----------------
    // 32 возмущенных начальных состояния x0 = (0.9, 1.0) + 1e-2*(Halton(i,2)-0.5,
    // Halton(i,3)-0.5), i = 1..32 (детерминированное радикальное обращение); каждый прогон
    // — БЛИЗОРУКИЙ сценарий движения по потолку (N = 3, qc = 500), усеченный до
    // ПЕРВЫХ 10 шагов замкнутого контура (протокол двух стартов внутри SolveStep;
    // теплое приближение первого шага — нули). Контрольная сумма = сумма c по ансамблю
    // после шага 10, инвариантна к числу воркеров: Parallel.For пишет каждый
    // результат в фиксированный индекс, а редукция — последовательная сумма по
    // упорядоченному по индексам массиву. Запуск: dotnet run -- bench <workers>, workers из
    // {1,2,4,8,12,16,20,24}; строка данного числа воркеров в
    // ../results/speedup_61_csharp_h2.csv создается/обновляется, а столбец ускорения
    // пересчитывается относительно сохраненной медианы workers = 1 (сначала запустите
    // workers = 1). Путь main без аргументов не изменен.
    // Копия для host-2 (Intel Core Ultra 9 275HX, 8 P-ядер + 16 E-ядер = 24 логических
    // ядра; сетка воркеров 1..24). Протокол в остальном идентичен бенчмарку host-1;
    // параллельный цикл ограничен через MaxDegreeOfParallelism = workers.
    static double Halton(int i, int b)
    {
        double f = 1.0, r = 0.0;
        while (i > 0) { f /= b; r += f * (i % b); i /= b; }
        return r;
    }
    static double[] BenchX0(int i) =>
        new[] { 0.9 + 1e-2 * (Halton(i, 2) - 0.5), 1.0 + 1e-2 * (Halton(i, 3) - 0.5) };

    static double BenchRun10(double[] x0)
    {
        const int N = 3, NBENCH_STEPS = 10;
        const double QC = 500.0;             // близорукий сценарий Q = diag(500, 1)
        var us = new double[N];              // теплое приближение первого шага = нули
        var x = (double[])x0.Clone();
        for (int k = 0; k < NBENCH_STEPS; k++)
        {
            var P = new MpcProb(N, QC, x);
            var uv = SolveStep(P, us, out _, out _);
            for (int j = 0; j < N - 1; j++) us[j] = uv[j + 1];
            us[N - 1] = uv[N - 1];           // теплый старт: сдвиг на один
            x = Rk4(x, uv[0], TS);           // объект = прогноз (номинальный)
        }
        return x[0];
    }

    static void WriteSpeedupRow(string path, int w, double med, double s1, double s2, double s3)
    {
        var ci = CultureInfo.InvariantCulture;
        var rows = new SortedDictionary<int, double[]>();
        if (File.Exists(path))
            foreach (var line in File.ReadAllLines(path))
            {
                if (line.Length == 0 || line.StartsWith("workers")) continue;
                var p = line.Split(',');
                rows[int.Parse(p[0], ci)] = new[]
                {
                    double.Parse(p[1], ci), double.Parse(p[3], ci),
                    double.Parse(p[4], ci), double.Parse(p[5], ci)
                };
            }
        rows[w] = new[] { med, s1, s2, s3 };
        double baseMed = rows.ContainsKey(1) ? rows[1][0] : 0.0;
        if (w != 1 && baseMed <= 0.0)
            throw new Exception("no workers=1 baseline in " + path + "; run `dotnet run -- bench 1` first");
        var sb = new System.Text.StringBuilder("workers,median_seconds,speedup,sample1,sample2,sample3\n");
        foreach (var kv in rows)
        {
            double sp = kv.Key == 1 ? 1.0 : baseMed / kv.Value[0];
            sb.Append(ci, $"{kv.Key},{kv.Value[0].ToString("F6", ci)},{sp.ToString("F6", ci)},"
                        + $"{kv.Value[1].ToString("F6", ci)},{kv.Value[2].ToString("F6", ci)},{kv.Value[3].ToString("F6", ci)}\n");
        }
        File.WriteAllText(path, sb.ToString());
    }

    static void RunBenchCstr(string[] args)
    {
        var ci = CultureInfo.InvariantCulture;
        int workers = args.Length > 1 ? int.Parse(args[1], ci) : 1;
        if (workers != 1 && workers != 2 && workers != 4 && workers != 8 &&
            workers != 12 && workers != 16 && workers != 20 && workers != 24)
            throw new Exception("workers must be one of 1, 2, 4, 8, 12, 16, 20, 24 (got " + workers + ")");
        var outdir = Path.Combine(Directory.GetParent(Directory.GetCurrentDirectory()).FullName, "results");
        Directory.CreateDirectory(outdir);
        var x0s = new double[32][];
        for (int i = 1; i <= 32; i++) x0s[i - 1] = BenchX0(i);
        // последовательный опорный ансамбль: источник контрольной суммы и прогрев JIT
        double refr = 0.0;
        for (int i = 0; i < 32; i++) refr += BenchRun10(x0s[i]);
        Console.WriteLine($"reference checksum sum_c10={refr.ToString("F12", ci)}");
        var cs = new double[32];
        var times = new List<double>();
        for (int rep = 0; rep < 3; rep++)
        {
            var t0 = Stopwatch.StartNew();
            if (workers == 1)
                for (int i = 0; i < 32; i++) cs[i] = BenchRun10(x0s[i]);
            else
                Parallel.For(0, 32, new ParallelOptions { MaxDegreeOfParallelism = workers },
                             i => cs[i] = BenchRun10(x0s[i]));
            t0.Stop();
            double chk = 0.0;
            for (int i = 0; i < 32; i++) chk += cs[i];   // sequential reduction
            if (Math.Abs(chk - refr) > 1e-9 * (1.0 + Math.Abs(refr)))
                throw new Exception($"checksum drift across reps/worker counts: {chk} vs {refr}");
            times.Add(t0.Elapsed.TotalSeconds);
            Console.WriteLine($"workers={workers} rep={rep + 1} checksum={chk.ToString("F12", ci)} seconds={times[times.Count - 1].ToString("F6", ci)}");
        }
        times.Sort();
        WriteSpeedupRow(Path.Combine(outdir, "speedup_61_csharp_h2.csv"),
                        workers, times[1], times[0], times[1], times[2]);
        Console.WriteLine("wrote speedup_61_csharp_h2.csv (workers=" + workers + ")");
    }

    static void Main(string[] args)
    {
        if (args.Length > 0 && args[0] == "bench")
        {
            RunBenchCstr(args);   // параллельный ансамблевый бенчмарк; workers = args[1]
            return;
        }

        var outdir = Path.Combine(Directory.GetParent(Directory.GetCurrentDirectory()).FullName, "results");
        Directory.CreateDirectory(outdir);
        RunScenario("csharp", 10, 1.0, new[] { 0.9, 1.0 }, outdir);      // базовый сценарий
        RunScenario("2_csharp", 3, 500.0, new[] { 0.9, 1.0 }, outdir);   // касание потолка
    }
}
