// Портфельная задача Мертона и оптимальный рост Рамсея (гл. 7 сек. 7.3) — порт на C#
// питоновских эталонов python/merton.py (слои A-B) и python/ramsey.py (слой C).
// Только собственный код (без пакетов NuGet); повсюду детерминированные потоки CRN:
// нормали получаются из собственной радикально-обратной последовательности Halton через Бокс-Мюллера,
// поэтому каждый ансамбль путей бит-в-бит идентичен между платформами и числами воркеров.
//
// Мертон (логарифмическая полезность, CRRA gamma = 1):
//   слой A — постоянная sigma = 0.25, политика в замкнутой форме alpha* = (mu-r)/sigma^2,
//             проверяется МК Эйлера-Маруямы на детерминированных потоках CRN;
//   слой B — (i) g(sigma) сведение V = ln(w)/rho + g(sigma) дисконтированными
//             итерациями по значению на сетке sigma (квадратура Гаусса-Эрмита OU-перехода),
//             проверяется против МК Фейнмана-Каца той же рекурсии;
//             (ii) политика с параметризацией Чебышева, оптимизируемая СОБСТВЕННЫМ учебным
//             Нелдером-Мидом по функционалу CRN (переоткрывает аналитическое правило).
// Рамсей: магистральная аналитика; седловая обратная связь СТРЕЛЬБОЙ (пристрелкой) по канонической
//   системе Понтрягина (своя вилка бисекции до xtol 1e-12, невязка = k(60) - k*,
//   адаптивный solve_ivp питона заменен RK4 с фиксированным шагом dt = 0.001 —
//   точность пристрелки тогда ограничена шагом dt, глубоко внутри шага кандидата VI
//   0.0168, который и так является допуском сравнения); сеточные итерации по значению на k
//   (порог бедности ниже KMIN); замкнутые контуры из k0 под обеими обратными связями.
//
// Режимы (argv[0]):
//   merton (по умолчанию) -> ../results/g_sigma_csharp.csv, policies_csharp.csv,
//                       nm_progress_csharp.csv, wealth_dist_csharp.csv,
//                       theta_star_csharp.csv, summary_merton_csharp.json
//   ramsey           -> ../results/saddle_csharp.csv, vi_policy_csharp.csv,
//                       traj_ramsey_csharp.csv, summary_ramsey_csharp.json
//   bench            -> ../results/speedup_73_csharp.csv (32 блока путей, воркеры
//                       1/2/4/8, медиана из 3 повторов, инвариантность контрольной суммы)
//   bench-ramsey     -> ../results/speedup_73b_csharp.csv (32 пристрелок + прямых
//                       интегрирований как параллельная единица)
// Все артефакты C# несут суффикс _csharp (многоплатформенная конвенция гл. 6), чтобы
// эталоны Python, живущие в той же папке results/, никогда не перезаписывались.
// Копия для Host-2 (Intel Core Ultra 9 275HX, 8 P-ядер + 16 E-ядер = 24 логических; сетка воркеров 1..24). Протокол в остальном идентичен бенчмарку host-1.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

class Program
{
    static readonly CultureInfo CI = CultureInfo.InvariantCulture;

    // ---------------- константы Мертона (точные значения python/merton.py) ----------------
    const double R = 0.02, MU = 0.08, RHO = 0.05;
    const double SIG0 = 0.25, SBAR = 0.25, THETA = 2.0, XI = 0.05;
    const double AMAX = 3.0;
    const int NS = 201;
    static readonly double[] SGRID = Linspace(0.05, 0.80, NS);
    const double DT = 0.01;
    // узлы/веса Гаусса-Эрмита из 5 точек (округленные константы питоновского файла)
    static readonly double[] XG = { -2.8569700342, -1.3556262383, 0.0, 1.3556262383, 2.8569700342 };
    static readonly double[] WG = { 0.0112574113, 0.2220759220, 0.5333333333, 0.2220759220, 0.0112574113 };
    const double NMCT = 20.0;          // горизонт МК (годы)
    const int NPMT = 4096;             // размер блока путей для финальных оценок
    const double DTMC = 0.005;         // шаг по времени МК

    // ---------------- константы Рамсея (точные значения python/ramsey.py) ----------------
    const double A_R = 0.5, AK = 0.3, DELTA = 0.05, RHO_R = 0.03;
    const double K0_R = 1.0, TEND_R = 40.0;
    const int NK_R = 400, NC_R = 60;
    static readonly double KSTAR = Math.Pow(A_R * AK / (RHO_R + DELTA), 1.0 / (1.0 - AK));
    static readonly double CSTAR = A_R * Math.Pow(KSTAR, AK) - DELTA * KSTAR;

    static string ResDir() => Path.Combine(Directory.GetParent(Directory.GetCurrentDirectory()).FullName, "results");

    // ---------------- форматирование чисел (Python %.12e / %.10f / %.12f / repr) ----------------
    static string E12(double v) => v.ToString("0.000000000000e+00", CI);
    static string F10(double v) => v.ToString("F10", CI);
    static string F12(double v) => v.ToString("F12", CI);
    static string Rfmt(double v) => v.ToString("R", CI);

    static double[] Linspace(double start, double stop, int num)
    {
        var y = new double[num];
        double step = (stop - start) / (num - 1);
        for (int i = 0; i < num; i++) y[i] = i * step + start;
        y[num - 1] = stop;
        return y;
    }

    static double[] Filled(double v, int n) { var a = new double[n]; for (int i = 0; i < n; i++) a[i] = v; return a; }
    static double Mean(double[] v) { double s = 0; for (int i = 0; i < v.Length; i++) s += v[i]; return s / v.Length; }

    // зажатая линейная интерполяция (семантика np.interp)
    static double Interp(double[] xs, double[] ys, double x)
    {
        int n = xs.Length;
        if (x <= xs[0]) return ys[0];
        if (x >= xs[n - 1]) return ys[n - 1];
        int lo = 0, hi = n - 1;
        while (hi - lo > 1) { int m = (lo + hi) / 2; if (xs[m] < x) lo = m; else hi = m; }
        double t = (x - xs[lo]) / (xs[hi] - xs[lo]);
        return ys[lo] + t * (ys[hi] - ys[lo]);
    }

    // ---------------- радикально-обратная последовательность Halton (своя детерминированная, 1-базный индекс) --------
    static double Halton1(long i1, int b)
    {
        double f = 1.0, r = 0.0;
        long k = i1;
        while (k > 0) { f /= b; r += f * (k % b); k /= b; }
        return r;
    }

    // ---------------- функции слоев Мертона ----------------
    static double InvestFoc(double sig)
    {
        double a = (MU - R) / (sig * sig);
        return Math.Min(Math.Max(a, 0.0), AMAX);
    }
    static double DriftTerm(double sig)
    {
        double a = InvestFoc(sig);
        return R + a * (MU - R) - a * a * (sig * sig) / 2.0;
    }

    // дисконтированные итерации по значению для g(sigma); HJB сводится к линейной рекурсии
    // g = src*DT + disc * M g с квадратурой OU-перехода в M (60000 проходов)
    static void ValueIterationG(out double[] g, out double[] src)
    {
        src = new double[NS];
        for (int i = 0; i < NS; i++) src[i] = Math.Log(RHO) + (DriftTerm(SGRID[i]) - RHO) / RHO;
        var M = new double[NS, NS];
        var idx = new int[NS, 5];
        var frac = new double[NS, 5];
        double step = SGRID[1] - SGRID[0];
        double sq = Math.Sqrt(DT);
        for (int i = 0; i < NS; i++)
            for (int j = 0; j < 5; j++)
            {
                double sp = SGRID[i] + THETA * (SBAR - SGRID[i]) * DT + XI * sq * XG[j];
                sp = Math.Min(Math.Max(sp, SGRID[0]), SGRID[NS - 1]);
                int ix = (int)((sp - SGRID[0]) / step);
                ix = Math.Min(Math.Max(ix, 0), NS - 2);
                idx[i, j] = ix;
                frac[i, j] = (sp - SGRID[ix]) / step;
            }
        for (int i = 0; i < NS; i++)                       // np.add.at(M, (rows, idx), WG*frac)
            for (int j = 0; j < 5; j++)
                M[i, idx[i, j]] += WG[j] * frac[i, j];
        for (int i = 0; i < NS; i++)                       // np.add.at(M, (rows, idx+1), WG*(1-frac))
            for (int j = 0; j < 5; j++)
                M[i, idx[i, j] + 1] += WG[j] * (1.0 - frac[i, j]);
        double disc = Math.Exp(-RHO * DT);
        g = new double[NS];
        var gn = new double[NS];
        for (int it = 0; it < 60000; it++)
        {
            for (int i = 0; i < NS; i++)
            {
                double s = 0.0;
                for (int j = 0; j < NS; j++) s += M[i, j] * g[j];
                gn[i] = src[i] * DT + disc * s;
            }
            var tmp = g; g = gn; gn = tmp;
        }
    }

    // МК Фейнмана-Каца той же рекурсии (20000 путей, T = 60 лет, dt = 0.005, добавлен хвост)
    static void FeynmanKacMc(double[] g, double[] src, out double mean, out double ci)
    {
        int npt = 20000;
        double tmc = 60.0, dtmc = 0.005;
        int steps = (int)(tmc / dtmc);
        var acc = new double[npt];
        var S = new double[npt];
        for (int i = 0; i < npt; i++) S[i] = SBAR;
        double sq = Math.Sqrt(dtmc);
        var n2 = new double[npt];
        for (int k = 0; k < steps; k++)
        {
            double disc = Math.Exp(-RHO * k * dtmc);
            for (int i = 0; i < npt; i++)
            {
                long hidx = 7919L * ((long)i * steps + k + 1);   // простое смещение (устраняет корреляцию шагов/путей)
                double u1 = Halton1(hidx, 2);
                double u3 = Halton1(hidx, 3);
                double u1c = Math.Min(Math.Max(u1, 1e-300), 1.0);
                double r = Math.Sqrt(-2.0 * Math.Log(u1c));
                n2[i] = r * Math.Sin(2.0 * Math.PI * u3);
                acc[i] += disc * Interp(SGRID, src, S[i]) * dtmc;
                S[i] = S[i] + THETA * (SBAR - S[i]) * dtmc + XI * sq * n2[i];
                S[i] = Math.Min(Math.Max(S[i], 0.02), 1.5);
            }
        }
        double tail = Math.Exp(-RHO * tmc);
        double sum = 0.0;
        for (int i = 0; i < npt; i++) { acc[i] += tail * Interp(SGRID, g, S[i]); sum += acc[i]; }
        mean = sum / npt;
        double vsum = 0.0;
        for (int i = 0; i < npt; i++) { double dv = acc[i] - mean; vsum += dv * dv; }
        double std = Math.Sqrt(vsum / npt);
        ci = 1.96 * std / Math.Sqrt(npt);
    }

    // Траектории Эйлера-Маруямы под политикой на ДЕТЕРМИНИРОВАННЫХ потоках CRN; сид
    // выбирает смещение индексов Halton (сид блока * шагов), поэтому разные блоки
    // независимы, но идентичны между платформами. Блоки Halton генерируются
    // по шагам (потоково) вместо материализации; формула индекса и арифметика
    // в точности питоновские.
    // один раунд SplitMix64: точная uint64-арифметика, идентичные биты на всех платформах
    static ulong SplitMix(ulong st)
    {
        st += 0x9E3779B97F4A7C15UL;
        ulong z = st;
        z ^= z >> 30;
        z *= 0xBF58476D1CE4E5B9UL;
        z ^= z >> 27;
        z *= 0x94D049BB133111EBUL;
        z ^= z >> 31;
        return z;
    }

    static void McPaths(Func<double[], double[]> alphaOf, Func<double[], double[]> cwOf,
        int seed, int npath, bool sigStoch, out double[] U, out double[] W)
    {
        // нормали из потоков SplitMix64 на каждый путь (состояние переносится между шагами);
        // квазислучайные последовательности сбалансируют свои частичные суммы и убивают диффузию,
        // поэтому для СИМУЛЯЦИИ путей нужен настоящий ПСЧ-генератор (задокументировано в главе)
        int steps = (int)(NMCT / DTMC);
        var states = new ulong[npath];
        for (int i = 0; i < npath; i++)
            states[i] = (ulong)seed * (1UL << 32) + (ulong)(2 * i + 1);
        U = new double[npath];
        W = new double[npath];
        for (int i = 0; i < npath; i++) W[i] = 1.0;
        var S = new double[npath];
        for (int i = 0; i < npath; i++) S[i] = SIG0;
        double sq = Math.Sqrt(DTMC);
        var n1 = new double[npath];
        var n2 = new double[npath];
        for (int k = 0; k < steps; k++)
        {
            for (int i = 0; i < npath; i++)
            {
                states[i] = SplitMix(states[i]);
                ulong z1 = states[i];
                states[i] = SplitMix(states[i]);
                ulong z2 = states[i];
                double u1 = (z1 >> 11) * (1.0 / 9007199254740992.0);
                double u3 = (z2 >> 11) * (1.0 / 9007199254740992.0);
                double u2c = Math.Min(Math.Max(u1, 1e-300), 1.0 - 1e-16);
                double r = Math.Sqrt(-2.0 * Math.Log(u2c));
                n1[i] = r * Math.Cos(2.0 * Math.PI * u3);
                n2[i] = r * Math.Sin(2.0 * Math.PI * u3);
            }
            var a = alphaOf(S);
            var cw = cwOf(S);
            double disc = Math.Exp(-RHO * k * DTMC);
            for (int i = 0; i < npath; i++)
            {
                double c = cw[i] * W[i];
                U[i] += disc * Math.Log(Math.Max(c, 1e-300)) * DTMC;
                W[i] += ((R + a[i] * (MU - R)) * W[i] - c) * DTMC + ((a[i] * S[i]) * W[i]) * sq * n1[i];
            }
            if (sigStoch)
                for (int i = 0; i < npath; i++)
                {
                    S[i] += THETA * (SBAR - S[i]) * DTMC + XI * sq * n2[i];
                    S[i] = Math.Min(Math.Max(S[i], 0.02), 1.5);
                }
        }
        double tail = Math.Exp(-RHO * NMCT);
        for (int i = 0; i < npath; i++) U[i] += tail * Math.Log(Math.Max(W[i], 1e-300));
    }

    // вычисление полинома Чебышева на [SGRID[0], SGRID[-1]]
    static double ChebEval(double[] theta, int deg, double s)
    {
        double z = 2.0 * (s - SGRID[0]) / (SGRID[NS - 1] - SGRID[0]) - 1.0;
        var T = new double[deg + 1];
        T[0] = 1.0;
        if (deg >= 1) T[1] = z;
        for (int i = 2; i <= deg; i++) T[i] = 2.0 * z * T[i - 1] - T[i - 2];
        double val = 0.0;
        for (int i = 0; i <= deg; i++) val += T[i] * theta[i];
        return val;
    }

    // alpha(sigma) = clip(cheb(theta_a), 0, AMAX); c/w = exp(clip(cheb(theta_c), -7, 1))
    static void BuildPolicy(double[] theta, int deg,
        out Func<double[], double[]> alphaOf, out Func<double[], double[]> cwOf)
    {
        int na = deg + 1;
        var thetaA = new double[na];
        var thetaC = new double[na];
        for (int i = 0; i < na; i++) { thetaA[i] = theta[i]; thetaC[i] = theta[na + i]; }
        alphaOf = s =>
        {
            var r = new double[s.Length];
            for (int i = 0; i < s.Length; i++)
                r[i] = Math.Min(Math.Max(ChebEval(thetaA, deg, s[i]), 0.0), AMAX);
            return r;
        };
        cwOf = s =>
        {
            var r = new double[s.Length];
            for (int i = 0; i < s.Length; i++)
                r[i] = Math.Exp(Math.Min(Math.Max(ChebEval(thetaC, deg, s[i]), -7.0), 1.0));
            return r;
        };
    }

    // ожидаемая дисконтированная полезность на ансамбле CRN (со знаком минус для минимизации)
    static double CrnObjective(double[] theta, int deg, int npath)
    {
        BuildPolicy(theta, deg, out var alphaOf, out var cwOf);
        McPaths(alphaOf, cwOf, 7, npath, true, out var U, out _);
        return -Mean(U);
    }

    // детерминированный учебный Нелдер-Мид (идентичная реализация на всех платформах):
    // сортировка по значению, центроид, отражение / расширение (2.0) / сжатие (0.5), сжатие симплекса (0.5)
    static void OwnNelderMead(Func<double[], double> f, double[] x0, double step, double tol, int maxIter,
        out double[] xBest, out double vBest, out int it)
    {
        int n = x0.Length;
        var xs = new List<double[]> { (double[])x0.Clone() };
        for (int i = 0; i < n; i++)
        {
            var p = (double[])x0.Clone();
            p[i] += step;
            xs.Add(p);
        }
        var vals = new List<double>();
        foreach (var x in xs) vals.Add(f(x));
        for (it = 0; it < maxIter; it++)
        {
            var order = Enumerable.Range(0, n + 1).OrderBy(i => vals[i]).ToArray();   // устойчивая, как sorted()
            xs = order.Select(i => xs[i]).ToList();
            vals = order.Select(i => vals[i]).ToList();
            if (Math.Abs(vals[n] - vals[0]) < tol) break;
            var centroid = new double[n];
            for (int j = 0; j < n; j++)
            {
                double s = 0.0;
                for (int i = 0; i < n; i++) s += xs[i][j];
                centroid[j] = s / n;
            }
            var xr = new double[n];
            for (int j = 0; j < n; j++) xr[j] = centroid[j] + (centroid[j] - xs[n][j]);
            double fr = f(xr);
            if (fr < vals[0])
            {
                var xe = new double[n];
                for (int j = 0; j < n; j++) xe[j] = centroid[j] + 2.0 * (centroid[j] - xs[n][j]);
                double fe = f(xe);
                if (fe < fr) { xs[n] = xe; vals[n] = fe; }
                else { xs[n] = xr; vals[n] = fr; }
            }
            else if (fr < vals[n - 1])
            {
                xs[n] = xr; vals[n] = fr;
            }
            else
            {
                var xc = new double[n];
                for (int j = 0; j < n; j++) xc[j] = centroid[j] + 0.5 * (xs[n][j] - centroid[j]);
                double fc = f(xc);
                if (fc < vals[n])
                {
                    xs[n] = xc; vals[n] = fc;
                }
                else
                {
                    for (int i = 1; i <= n; i++)
                    {
                        var nx = new double[n];
                        for (int j = 0; j < n; j++) nx[j] = xs[0][j] + 0.5 * (xs[i][j] - xs[0][j]);
                        xs[i] = nx;
                        vals[i] = f(nx);
                    }
                }
            }
        }
        if (it == maxIter) it = maxIter - 1;   // переменная цикла Python после исчерпания
        var order2 = Enumerable.Range(0, n + 1).OrderBy(i => vals[i]).ToArray();
        xBest = xs[order2[0]];
        vBest = vals[order2[0]];
    }

    static double Percentile(double[] sorted, double q)
    {
        int n = sorted.Length;
        double virt = q / 100.0 * (n - 1);
        int i = (int)Math.Floor(virt);
        double g = virt - i;
        return i + 1 < n ? sorted[i] + (sorted[i + 1] - sorted[i]) * g : sorted[i];
    }
    static double[] Percentiles(double[] data, double[] qs)
    {
        var a = (double[])data.Clone();
        Array.Sort(a);
        var res = new double[qs.Length];
        for (int q = 0; q < qs.Length; q++) res[q] = Percentile(a, qs[q]);
        return res;
    }
    static double Median(double[] data)
    {
        var a = (double[])data.Clone();
        Array.Sort(a);
        int n = a.Length;
        return n % 2 == 1 ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
    }

    // МК-оценка одной политики на одном блоке путей (параллельная единица бенчмарка)
    static (double MeanU, double SumLogW, double W0) OneBlock(double[] theta, int deg, int seed, int npath)
    {
        BuildPolicy(theta, deg, out var alphaOf, out var cwOf);
        McPaths(alphaOf, cwOf, seed, npath, true, out var U, out var W);
        double sl = 0.0;
        for (int i = 0; i < npath; i++) sl += Math.Log(Math.Max(W[i], 1e-300));
        return (Mean(U), sl, W[0]);
    }

    // ---------------- параллельный ансамблевый бенчмарк (конвенция главы) ----------------
    static void BenchEnsemble<TResult>(int nTasks, Func<int, TResult> taskFn, Func<TResult, double> chkValue,
        string csvPath)
    {
        var rows = new List<string> { "workers,median_s,checksum" };
        string refr = null;
        foreach (int workers in new[] { 1, 2, 4, 8, 12, 16, 20, 24 })
        {
            var times = new List<double>();
            string chk = null;
            for (int rep = 0; rep < 3; rep++)
            {
                var outputs = new TResult[nTasks];
                var t0 = System.Diagnostics.Stopwatch.StartNew();
                if (workers == 1)
                {
                    for (int i = 0; i < nTasks; i++) outputs[i] = taskFn(i);
                }
                else
                {
                    int chunk = (nTasks + workers - 1) / workers;
                    var ts = new List<Task>();
                    for (int w = 0; w < workers; w++)
                    {
                        int lo = w * chunk, hi = Math.Min(nTasks, lo + chunk);
                        ts.Add(Task.Run(() => { for (int i = lo; i < hi; i++) outputs[i] = taskFn(i); }));
                    }
                    Task.WaitAll(ts.ToArray());
                }
                t0.Stop();
                times.Add(t0.Elapsed.TotalSeconds);
                double sum = 0.0;
                for (int i = 0; i < nTasks; i++) sum += chkValue(outputs[i]);
                chk = F10(sum);
            }
            if (refr == null) refr = chk;
            if (chk != refr) throw new Exception("checksum changed with worker count");
            times.Sort();
            double med = times[1];
            rows.Add($"{workers},{med.ToString("F3", CI)},{chk}");
            Console.WriteLine($"  workers={workers}: median {med.ToString("F2", CI)} s checksum {chk}");
        }
        File.WriteAllText(csvPath, string.Join("\n", rows) + "\n");
    }

    static double[] ReadThetaStar(string path)
    {
        var lines = File.ReadAllLines(path);
        var theta = lines.Where(l => l.Length > 0).Select(l => double.Parse(l, CI)).ToArray();
        if (theta.Length % 2 != 0) throw new Exception("файл theta должен содержать 2*(deg+1) значений: " + path);
        return theta;
    }

    static void MertonBench()
    {
        string res = ResDir();
        Directory.CreateDirectory(res);
        var thetaStar = ReadThetaStar(Path.Combine(res, "theta_star_csharp.csv"));
        int degB = thetaStar.Length / 2 - 1;   // степень политики выводится из файла
        BenchEnsemble(32, i => OneBlock(thetaStar, degB, 9000 + i, NPMT / 32), b => b.SumLogW,
            Path.Combine(res, "speedup_73_csharp_h2.csv"));
    }

    static void MertonMain()
    {
        string res = ResDir();
        Directory.CreateDirectory(res);
        var sw = System.Diagnostics.Stopwatch.StartNew();

        // ---------------- слой A: постоянная sigma ----------------
        double aStar = (MU - R) / (SIG0 * SIG0);
        Console.WriteLine($"слой A: alpha* = {aStar.ToString("F6", CI)} (аналитически), c/w = rho = {Rfmt(RHO)}");
        // МК-проверка аналитической политики (постоянная sigma)
        McPaths(s => Filled(aStar, s.Length), s => Filled(RHO, s.Length), 20260704, 4096, false,
            out var U, out var W);
        double mcMeanU = Mean(U);
        double mcWMedian = Median(W);
        double g0 = (Math.Log(RHO) + (R + aStar * (MU - R) - aStar * aStar * (SIG0 * SIG0) / 2.0 - RHO) / RHO) / RHO;
        Console.WriteLine($"слой A: V(1) аналитически = {g0.ToString("F4", CI)}, МК на конечном горизонте U = {mcMeanU.ToString("F4", CI)}");

        // ---------------- слой B i: сеточные итерации по значению для g(sigma) + МК Фейнмана-Каца ----------------
        ValueIterationG(out var g, out var src);
        FeynmanKacMc(g, src, out var fkMean, out var fkCi);
        var sbg = new StringBuilder("sigma,g\n");
        for (int i = 0; i < NS; i++) sbg.Append(E12(SGRID[i])).Append(',').Append(E12(g[i])).Append('\n');
        File.WriteAllText(Path.Combine(res, "g_sigma_csharp_h2.csv"), sbg.ToString());
        double gAtSbar = Interp(SGRID, g, SBAR);
        var frozen = new double[NS];
        for (int i = 0; i < NS; i++) frozen[i] = (Math.Log(RHO) + (DriftTerm(SGRID[i]) - RHO) / RHO) / RHO;
        double gFrozen = Interp(SGRID, frozen, SBAR);
        Console.WriteLine($"слой B: g(sbar) = {gAtSbar.ToString("F4", CI)}, " +
            $"МК Фейнмана-Каца = {fkMean.ToString("F4", CI)} +- {fkCi.ToString("F4", CI)}");

        // ---------------- слой B ii: параметризация политики + собственный Нелдер-Мид ----------------
        int deg = 1;   // класс политик, линейных по z (deg 3 переобучается на квазислучайной выборке CRN)
        var theta0 = new double[2 * (deg + 1)];
        theta0[0] = (MU - R) / (SBAR * SBAR);       // теплый старт: доля FOC при sbar
        theta0[deg + 1] = Math.Log(RHO);            // теплый старт: c/w = rho
        var progress = new List<double>();
        double ObjRec(double[] th)
        {
            double v = CrnObjective(th, deg, 512);
            progress.Add(v);
            return v;
        }
        OwnNelderMead(ObjRec, theta0, 0.02, 1e-10, 250, out var thetaStar, out var valStar, out int nit);
        var sbt = new StringBuilder();
        for (int i = 0; i < thetaStar.Length; i++) sbt.Append(E12(thetaStar[i])).Append('\n');
        File.WriteAllText(Path.Combine(res, "theta_star_csharp_h2.csv"), sbt.ToString());
        var sbp = new StringBuilder("iter,objective\n");
        for (int i = 0; i < progress.Count; i++)
            sbp.Append(CI, $"{i},{progress[i].ToString("F10", CI)}\n");
        File.WriteAllText(Path.Combine(res, "nm_progress_csharp_h2.csv"), sbp.ToString());
        BuildPolicy(thetaStar, deg, out var alphaOf, out var cwOf);
        Console.WriteLine($"слой B: Нелдер-Мид {nit} итераций, функционал CRN {(-valStar).ToString("F4", CI)}");
        int[] sels = { 0, 50, 100, 150, 200 };
        var polSigma = new double[sels.Length];
        var polFoc = new double[sels.Length];
        var polAlpha = new double[sels.Length];
        var polCw = new double[sels.Length];
        for (int i = 0; i < sels.Length; i++)
        {
            polSigma[i] = SGRID[sels[i]];
            polFoc[i] = InvestFoc(SGRID[sels[i]]);
            polAlpha[i] = alphaOf(new[] { SGRID[sels[i]] })[0];
            polCw[i] = cwOf(new[] { SGRID[sels[i]] })[0];
        }
        var sbq = new StringBuilder("sigma,alpha_foc,alpha_poly,cw_foc,cw_poly\n");
        for (int i = 0; i < sels.Length; i++)
            sbq.Append(CI, $"{E12(polSigma[i])},{E12(polFoc[i])},{E12(polAlpha[i])},{E12(RHO)},{E12(polCw[i])}\n");
        File.WriteAllText(Path.Combine(res, "policies_csharp_h2.csv"), sbq.ToString());
        double errAlpha = 0.0, errCw = 0.0;
        for (int i = 0; i < sels.Length; i++)
        {
            errAlpha = Math.Max(errAlpha, Math.Abs(polFoc[i] - polAlpha[i]));
            errCw = Math.Max(errCw, Math.Abs(RHO - polCw[i]));
        }
        Console.WriteLine($"слой B: согласие политик alpha {errAlpha.ToString("F4", CI)}, c/w {errCw.ToString("F4", CI)}");

        // распределения богатства при трех политиках (аналитическая / параметризованная / все в облигации)
        var distNames = new[] { "analytic", "parameterized", "allbond" };
        var distQs = new double[3][];
        for (int p = 0; p < 3; p++)
        {
            string name = distNames[p];
            Func<double[], double[]> pa, pc;
            if (p == 0) { pa = s => s.Select(InvestFoc).ToArray(); pc = s => Filled(RHO, s.Length); }
            else if (p == 1) { pa = alphaOf; pc = cwOf; }
            else { pa = s => Filled(0.0, s.Length); pc = s => Filled(RHO, s.Length); }
            var allW = new List<double>();
            for (int sd = 11; sd <= 14; sd++)
            {
                McPaths(pa, pc, sd, NPMT / 4, true, out _, out var Wb);
                allW.AddRange(Wb);
            }
            var qs = Percentiles(allW.ToArray(), new[] { 5.0, 25.0, 50.0, 75.0, 95.0 });
            distQs[p] = qs;
            Console.WriteLine($"богатство[{name}]: q5={qs[0].ToString("F3", CI)} q50={qs[2].ToString("F3", CI)} q95={qs[4].ToString("F3", CI)}");
        }
        var sbw = new StringBuilder("analytic,parameterized,allbond\n");
        for (int p = 0; p < 3; p++)   // одна СТРОКА на политику, столбцы = 5 перцентилей
            sbw.Append(CI, $"{E12(distQs[p][0])},{E12(distQs[p][1])},{E12(distQs[p][2])},{E12(distQs[p][3])},{E12(distQs[p][4])}\n");
        File.WriteAllText(Path.Combine(res, "wealth_dist_csharp_h2.csv"), sbw.ToString());

        double zSum = 0.0;
        for (int i = 0; i < NS; i++) zSum += SGRID[i] * g[i];
        var sb = new StringBuilder();
        sb.Append("{\n");
        sb.Append(" \"section\": \"sec7_3_merton_ramsey (Мертон)\",\n");
        sb.Append(" \"platform\": \"csharp\",\n");
        sb.Append(" \"params\": {\n");
        sb.Append(CI, $"  \"r\": {Rfmt(R)},\n  \"mu\": {Rfmt(MU)},\n  \"sigma0\": {Rfmt(SIG0)},\n  \"rho\": {Rfmt(RHO)},\n");
        sb.Append(CI, $"  \"sbar\": {Rfmt(SBAR)},\n  \"theta\": {Rfmt(THETA)},\n  \"xi\": {Rfmt(XI)},\n  \"amax\": {Rfmt(AMAX)}\n");
        sb.Append(" },\n");
        sb.Append(" \"layerA\": {\n");
        sb.Append(CI, $"  \"alpha_star\": {Rfmt(aStar)},\n  \"c_over_w\": {Rfmt(RHO)},\n");
        sb.Append(CI, $"  \"mc_mean_U\": {Rfmt(mcMeanU)},\n  \"mc_w_median\": {Rfmt(mcWMedian)},\n");
        sb.Append(CI, $"  \"V_analytic_w1\": {Rfmt(g0)}\n");
        sb.Append(" },\n");
        sb.Append(" \"layerB_vi\": {\n");
        sb.Append(CI, $"  \"g_at_sbar\": {Rfmt(gAtSbar)},\n  \"g_frozen\": {Rfmt(gFrozen)},\n");
        sb.Append(CI, $"  \"feynman_kac\": {Rfmt(fkMean)},\n  \"feynman_kac_ci\": {Rfmt(fkCi)},\n");
        sb.Append(CI, $"  \"vi_iters\": 60000, \"dt\": {Rfmt(DT)}, \"n_grid\": {NS}\n");
        sb.Append(" },\n");
        sb.Append(" \"layerB_nm\": {\n");
        sb.Append(CI, $"  \"deg\": {deg},\n  \"iters\": {nit},\n  \"objective\": {Rfmt(-valStar)},\n");
        sb.Append(CI, $"  \"alpha_max_err\": {Rfmt(errAlpha)},\n  \"cw_max_err\": {Rfmt(errCw)},\n");
        sb.Append("  \"theta\": [\n");
        var thetaLines = thetaStar.Select(v => "   " + Rfmt(v)).ToList();
        sb.Append(string.Join(",\n", thetaLines));
        sb.Append("\n  ]\n },\n");
        sb.Append(" \"theta_file\": \"theta_star_csharp.csv\",\n");
        sb.Append(" \"wealth_percentiles\": {\n");
        for (int p = 0; p < 3; p++)
        {
            sb.Append(CI, $"  \"{distNames[p]}\": [\n");
            var ql = distQs[p].Select(v => "   " + Rfmt(v)).ToList();
            sb.Append(string.Join(",\n", ql));
            sb.Append("\n  ]" + (p < 2 ? "," : "") + "\n");
        }
        sb.Append(" },\n");
        sb.Append(CI, $" \"z_sum\": \"{F12(zSum)}\",\n");
        sb.Append(CI, $" \"wall_s\": {Rfmt(sw.Elapsed.TotalSeconds)}\n");
        sb.Append("}\n");
        File.WriteAllText(Path.Combine(res, "summary_merton_csharp_h2.json"), sb.ToString());
        Console.WriteLine("z_sum=" + F12(zSum) + " готово за " + sw.Elapsed.TotalSeconds.ToString("F1", CI) + " с");
    }

    // ---------------- Рамсей (порт python/ramsey.py) ----------------
    static void CanonRhs(double k, double c, out double dk, out double dc)
    {
        if (k < KFLOOR) k = KFLOOR;   // k^0.3 не определено при k <= 0 (NaN и в питоне)
        dk = A_R * Math.Pow(k, AK) - c - DELTA * k;
        dc = c * (A_R * AK * Math.Pow(k, AK - 1.0) - RHO_R - DELTA);
    }
    const double KFLOOR = 0.01;   // порог бедности вилки пристрелки (см. CanonRk4)

    static void CanonRk4(ref double k, ref double c, double h)
    {
        CanonRhs(k, c, out double k1k, out double k1c);
        CanonRhs(k + 0.5 * h * k1k, c + 0.5 * h * k1c, out double k2k, out double k2c);
        CanonRhs(k + 0.5 * h * k2k, c + 0.5 * h * k2c, out double k3k, out double k3c);
        CanonRhs(k + h * k3k, c + h * k3c, out double k4k, out double k4c);
        k += h / 6.0 * (k1k + 2.0 * k2k + 2.0 * k3k + k4k);
        c += h / 6.0 * (k1c + 2.0 * k2c + 2.0 * k3c + k4c);
        if (k < KFLOOR) k = KFLOOR;
        // Схлопывающаяся траектория (c0 выше седлового значения) гонит k через ноль,
        // где k^0.3 не определено: адаптивный интегратор питона выдает там NaN
        // и scipy brentq терпит NaN-конец. Пол — явная защита C#:
        // схлопнувшаяся ветвь паркуется на полу (с растущим, но ограниченным c),
        // невязка = пол - k* < 0, поэтому вилка бисекции имеет правильные знаки;
        // траектория истинного корня остается O(1) и полом не затрагивается.
    }
    // k(60) под каноническим потоком RK4 (фиксированный шаг dt = 0.001; питоновский эталон
    // использует адаптивный solve_ivp при rtol 1e-11 — корень пристрелки тогда ограничен шагом dt)
    static double CanonFinalK(double k0, double c0, double years, double dt)
    {
        int n = (int)Math.Round(years / dt);
        double k = k0, c = c0;
        for (int i = 0; i < n; i++) CanonRk4(ref k, ref c, dt);
        return k;
    }
    static double Bisect(Func<double, double> f, double a, double b, double xtol)
    {
        double fa = f(a), fb = f(b);
        if ((fa < 0.0) == (fb < 0.0)) throw new Exception("вилка бисекции не проходит: f(a), f(b) одного знака");
        while (b - a > xtol)
        {
            double m = 0.5 * (a + b);
            double fm = f(m);
            if (fm == 0.0) return m;
            if ((fm < 0.0) == (fa < 0.0)) { a = m; fa = fm; }
            else b = m;
        }
        return 0.5 * (a + b);
    }
    // седловая обратная связь c(k0): одна вилка бисекции на точку (эквивалент brentq, xtol 1e-12)
    static double ShootC0(double kStart)
        => Bisect(c0 => CanonFinalK(kStart, c0, 60.0, 0.001) - KSTAR, 0.05 * CSTAR, 2.0 * CSTAR, 1e-12);
    static double[] ShootingFeedback(double[] ks)
    {
        var outv = new double[ks.Length];
        for (int i = 0; i < ks.Length; i++) outv[i] = ShootC0(ks[i]);
        return outv;
    }

    static int SearchSortedLeft(double[] a, double v)
    {
        int lo = 0, hi = a.Length;
        while (lo < hi) { int m = (lo + hi) / 2; if (a[m] < v) lo = m + 1; else hi = m; }
        return lo;
    }

    // сеточные итерации по значению на k (слепая численность; порог бедности ниже KMIN)
    static void ValueIterationRamsey(double[] kg, out double[] cpol, out int iters)
    {
        double KMIN = kg[0], KMAX = kg[NK_R - 1];
        double vfloor = Math.Log(A_R * Math.Pow(KMIN, AK) - DELTA * KMIN + 1e-12) / RHO_R;
        double disc = Math.Exp(-RHO_R * 0.01);
        double[] CS = Linspace(0.05 * CSTAR, 2.0 * CSTAR, NC_R);
        double csm = 0.0;
        foreach (var v in CS) csm += v;
        csm /= CS.Length;
        var V = Filled(Math.Log(Math.Max(csm, 1e-9)) / RHO_R, NK_R);
        var Vn = new double[NK_R];
        double hstep = kg[1] - kg[0];
        var baseQ = new double[NK_R, NC_R];
        var kpIdx = new int[NK_R, NC_R];
        var kpT = new double[NK_R, NC_R];
        var belowT = new bool[NK_R, NC_R];
        for (int i = 0; i < NK_R; i++)
            for (int j = 0; j < NC_R; j++)
            {
                double kp = kg[i] + (A_R * Math.Pow(kg[i], AK) - CS[j] - DELTA * kg[i]) * 0.01;
                belowT[i, j] = kp < kg[0];
                double kpc = Math.Min(Math.Max(kp, kg[0]), kg[NK_R - 1]);
                int ix = (int)((kpc - kg[0]) / hstep);
                ix = Math.Min(Math.Max(ix, 0), NK_R - 2);
                kpIdx[i, j] = ix;
                kpT[i, j] = (kpc - kg[ix]) / hstep;
                baseQ[i, j] = Math.Log(CS[j]) * 0.01;
            }
        for (iters = 0; iters < 60000; iters++)
        {
            double maxd = 0.0;
            for (int i = 0; i < NK_R; i++)
            {
                double best = double.NegativeInfinity;
                for (int j = 0; j < NC_R; j++)
                {
                    double cont = belowT[i, j] ? vfloor
                        : V[kpIdx[i, j]] * (1.0 - kpT[i, j]) + V[kpIdx[i, j] + 1] * kpT[i, j];
                    double q = baseQ[i, j] + disc * cont;
                    if (q > best) best = q;
                }
                Vn[i] = best;
            }
            for (int i = 0; i < NK_R; i++)
            {
                double d2 = Math.Abs(Vn[i] - V[i]);
                if (d2 > maxd) maxd = d2;
            }
            var tmp = V; V = Vn; Vn = tmp;
            if (maxd < 1e-10) break;
        }
        if (iters == 60000) iters = 59999;   // переменная цикла Python после исчерпания
        // финальная жадная политика по сошедшемуся V
        cpol = new double[NK_R];
        for (int i = 0; i < NK_R; i++)
        {
            double best = double.NegativeInfinity;
            int bj = 0;
            for (int j = 0; j < NC_R; j++)
            {
                double cont = belowT[i, j] ? vfloor
                    : V[kpIdx[i, j]] * (1.0 - kpT[i, j]) + V[kpIdx[i, j] + 1] * kpT[i, j];
                double q = baseQ[i, j] + disc * cont;
                if (q > best) { best = q; bj = j; }
            }
            cpol[i] = CS[bj];
        }
    }

    static void ClosedLoop(Func<double, double> cOfK, out double[] ks, out double[] cs)
    {
        double h = 0.01;
        int n = (int)Math.Round(TEND_R / h);
        ks = new double[n + 1];
        cs = new double[n + 1];
        double k = K0_R;
        ks[0] = k;
        cs[0] = cOfK(k);
        for (int i = 0; i < n; i++)
        {
            k = k + (A_R * Math.Pow(k, AK) - cs[i] - DELTA * k) * h;
            ks[i + 1] = k;
            cs[i + 1] = cOfK(k);
        }
    }

    // параллельная единица бенчмарка: пристрелка из K0 + прямое каноническое интегрирование,
    // выборка в 401 точках каждые 0.1 года (эквивалент dense_output на фиксированной сетке)
    static double BenchTrajSum(int _)
    {
        double c0 = ShootC0(K0_R);
        double k = K0_R, c = c0;
        double h = 0.001;
        double sum = k + c;                 // выборка t = 0
        int n = (int)Math.Round(TEND_R / h);
        for (int i = 1; i <= n; i++)
        {
            CanonRk4(ref k, ref c, h);
            if (i % 100 == 0) sum += k + c;
        }
        return sum;
    }

    static void RamseyBench()
    {
        string res = ResDir();
        Directory.CreateDirectory(res);
        BenchEnsemble(32, i => BenchTrajSum(i), v => v,
            Path.Combine(res, "speedup_73b_csharp_h2.csv"));
    }

    static void RamseyMain()
    {
        string res = ResDir();
        Directory.CreateDirectory(res);
        var sw = System.Diagnostics.Stopwatch.StartNew();
        Console.WriteLine($"магистраль: k* = {KSTAR.ToString("F6", CI)}  c* = {CSTAR.ToString("F6", CI)}");

        // седловая обратная связь пристрелкой в точках сравнения + по полной сетке
        var kg = Linspace(0.02 * KSTAR, 3.0 * KSTAR, NK_R);
        var cmpKs = new[] { 0.5 * KSTAR, KSTAR, 2.0 * KSTAR };
        var saddle = ShootingFeedback(cmpKs);
        Console.WriteLine("обратная связь пристрелкой: " +
            $"c(0.5k*)={saddle[0].ToString("F6", CI)} c(k*)={saddle[1].ToString("F6", CI)} c(2k*)={saddle[2].ToString("F6", CI)}");
        var fullKs = kg.Where(v => v > 0.15 * KSTAR).Where((_, idx) => idx % 10 == 0).ToArray();
        var saddleGrid = ShootingFeedback(fullKs);   // вычисляется один раз (Python пересчитывает для файла)
        var sbs = new StringBuilder("k,c_saddle\n");
        for (int i = 0; i < fullKs.Length; i++)
            sbs.Append(E12(fullKs[i])).Append(',').Append(E12(saddleGrid[i])).Append('\n');
        File.WriteAllText(Path.Combine(res, "saddle_csharp_h2.csv"), sbs.ToString());

        // сеточная политика VI + сравнение
        ValueIterationRamsey(kg, out var cpol, out int iters);
        var sbv = new StringBuilder("k,c_vi\n");
        for (int i = 0; i < NK_R; i++)
            sbv.Append(E12(kg[i])).Append(',').Append(E12(cpol[i])).Append('\n');
        File.WriteAllText(Path.Combine(res, "vi_policy_csharp_h2.csv"), sbv.ToString());
        var diffs = new double[3];
        for (int i = 0; i < 3; i++)
            diffs[i] = cpol[SearchSortedLeft(kg, cmpKs[i])] - saddle[i];
        string diffStr = "[" + string.Join(", ", diffs.Select(d => d.ToString("+0.0000;-0.0000", CI))) + "]";
        double viStep = CSTAR * 2.0 * 0.95 / NC_R;
        Console.WriteLine("VI — пристрелка, разности: " + diffStr + " (шаг кандидата " + viStep.ToString("F4", CI) + ")");

        // замкнутые контуры под обеими обратными связями из K0 (обратная связь пристрелки считывается
        // обратно из записанного файла седла, в точности как питоновский эталон)
        var slines = File.ReadAllLines(Path.Combine(res, "saddle_csharp.csv"));
        var sk = new List<double>(); var sc = new List<double>();
        for (int i = 1; i < slines.Length; i++)
        {
            if (slines[i].Length == 0) continue;
            var pp = slines[i].Split(',');
            sk.Add(double.Parse(pp[0], CI));
            sc.Add(double.Parse(pp[1], CI));
        }
        ClosedLoop(k => Interp(sk.ToArray(), sc.ToArray(), k), out var ksS, out var csS);
        ClosedLoop(k => Interp(kg, cpol, k), out var ksV, out var csV);
        var sbt = new StringBuilder("time,k_shoot,c_shoot,k_vi,c_vi\n");
        for (int i = 0; i < ksS.Length; i += 100)
            sbt.Append(CI, $"{E12(i * 0.01)},{E12(ksS[i])},{E12(csS[i])},{E12(ksV[i])},{E12(csV[i])}\n");
        File.WriteAllText(Path.Combine(res, "traj_ramsey_csharp_h2.csv"), sbt.ToString());
        double hStep = kg[1] - kg[0];
        Console.WriteLine($"замкнутые контуры из k0={K0_R.ToString("R", CI)}: " +
            $"k(40) пристрелка={ksS[ksS.Length - 1].ToString("F6", CI)}, " +
            $"VI={ksV[ksV.Length - 1].ToString("F6", CI)} " +
            $"(k* = {KSTAR.ToString("F6", CI)}, полшага сетки = {(0.5 * hStep).ToString("F4", CI)})");

        double zSum = 0.0;
        foreach (var v in cpol) zSum += v;
        var sb = new StringBuilder();
        sb.Append("{\n");
        sb.Append(" \"section\": \"sec7_3_merton_ramsey (Рамсей)\",\n");
        sb.Append(" \"platform\": \"csharp\",\n");
        sb.Append(" \"params\": {\n");
        sb.Append(CI, $"  \"A\": {Rfmt(A_R)},\n  \"a\": {Rfmt(AK)},\n  \"delta\": {Rfmt(DELTA)},\n  \"rho\": {Rfmt(RHO_R)},\n  \"k0\": {Rfmt(K0_R)}\n");
        sb.Append(" },\n");
        sb.Append(" \"turnpike\": {\n");
        sb.Append(CI, $"  \"k_star\": {Rfmt(KSTAR)},\n  \"c_star\": {Rfmt(CSTAR)}\n");
        sb.Append(" },\n");
        sb.Append(" \"shooting_feedback\": [\n");
        sb.Append(string.Join(",\n", saddle.Select(v => "  " + Rfmt(v))));
        sb.Append("\n ],\n");
        sb.Append(" \"vi_vs_shooting\": [\n");
        sb.Append(string.Join(",\n", diffs.Select(v => "  " + Rfmt(v))));
        sb.Append("\n ],\n");
        sb.Append(CI, $" \"vi_iters\": {iters},\n");
        sb.Append(CI, $" \"vi_candidate_step\": {Rfmt(viStep)},\n");
        sb.Append(CI, $" \"k_end_shooting\": {Rfmt(ksS[ksS.Length - 1])},\n");
        sb.Append(CI, $" \"k_end_vi\": {Rfmt(ksV[ksV.Length - 1])},\n");
        sb.Append(CI, $" \"h_step\": {Rfmt(hStep)},\n");
        sb.Append(CI, $" \"z_sum\": \"{F12(zSum)}\",\n");
        sb.Append(CI, $" \"wall_s\": {Rfmt(sw.Elapsed.TotalSeconds)}\n");
        sb.Append("}\n");
        File.WriteAllText(Path.Combine(res, "summary_ramsey_csharp_h2.json"), sb.ToString());
        Console.WriteLine("z_sum=" + F12(zSum) + " готово за " + sw.Elapsed.TotalSeconds.ToString("F1", CI) + " с");
    }

    static void Main(string[] args)
    {
        string mode = args.Length > 0 ? args[0] : "merton";
        switch (mode)
        {
            case "ramsey": RamseyMain(); break;
            case "bench": MertonBench(); break;
            case "bench-ramsey": RamseyBench(); break;
            case "shoottest":
            {
                foreach (double k0 in new[] { 0.5 * KSTAR, KSTAR, 2.0 * KSTAR })
                {
                    double fa = CanonFinalK(k0, 0.05 * CSTAR, 60.0, 0.001) - KSTAR;
                    double fb = CanonFinalK(k0, 2.0 * CSTAR, 60.0, 0.001) - KSTAR;
                    Console.WriteLine($"k0={k0.ToString("G17", CI)}: miss(0.05c*)={fa.ToString("G17", CI)} miss(2c*)={fb.ToString("G17", CI)}");
                }
                break;
            }
            default: MertonMain(); break;
        }
    }
}
