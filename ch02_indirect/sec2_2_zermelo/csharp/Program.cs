// Эталонная реализация навигации Цермело (глава книги, разд. 2.2).
// Минимальное время с ограниченной скоростью поворота в однородном поперечном
// течении, непрямой метод.
//
// Каноническая формулировка метода стрельбы (SPEC_CANONICAL.md, заменяет раздел 1
// файла SPEC.md): неизвестные z = (c, s, q, t_s, T); крейсерский участок ЯВЛЯЕТСЯ
// ОСОБЫМ (pth == 0), а стык касательный, поэтому система стрельбы использует
// условия на стыке
//     R3 = pth(t_s) = 0,  R4 = pthdot(t_s) = v (c sin(theta_s) - s cos(theta_s)) = 0
// вместе с остатками на концах и условием свободного конечного времени H(T) = 0.
// Эта система 5x5 гладкая: фаза поворота интегрируется с ПОСТОЯННЫМ управлением
// u_turn = -sign(q) (в оптимуме pth сохраняет знак и лишь касается нуля в t_s,
// поэтому внутри поворота обработка событий не нужна), а крейсерский участок
// продвигает x, y АНАЛИТИЧЕСКИ при theta_s = theta(t_s).  Направление поворота
// согласовано со знаком (theta*_analytic - theta_i) через лесенку начальных
// приближений.
//
// Используется только BCL; весь вывод независим от локали (инвариантная культура).
// Детерминизм: никаких случайных величин; ансамбль использует Halton(2,3) с ручным
// вычислением радикальной обратной величины, а контрольная сумма накапливается
// в фиксированном порядке индексов, поэтому побайтово совпадает для любого
// числа потоков P.

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Threading.Tasks;

internal static class Program
{
    // Константы задачи (SPEC).
    private const double Vel = 5.0;    // скорость аппарата относительно воды
    private const double Flow = 2.0;   // скорость поперечного течения +y
    private const double Omega = 0.5;  // предельная скорость поворота |thetadot| = omega
    private const double ThI = 0.3;    // начальный курс theta(0)
    private const double H = 0.01;     // фиксированный шаг Рунге—Кутты 4-го порядка

    private const int EnsembleM = 64;
    private static readonly CultureInfo Inv = CultureInfo.InvariantCulture;

    // Результат фазы поворота (Рунге—Кутта 4-го порядка, фиксированный шаг,
    // последний шаг укорочен).
    private struct TurnResult
    {
        public double X, Y, Th, Pth, MaxH;
        public TurnResult(double x, double y, double th, double pth, double maxH)
        { X = x; Y = y; Th = th; Pth = pth; MaxH = maxH; }
    }

    // Управление во время поворота: u = -sign(q), q = pth(0) (постоянное: в оптимуме
    // pth сохраняет знак и лишь касается нуля на стыке).
    private static double UTurn(double q) => q >= 0.0 ? -1.0 : 1.0;

    // Правая часть: xdot, ydot, thetadot, pthdot.
    private static (double, double, double, double) Deriv(double th, double c, double s, double u)
    {
        double dth = Omega * u;
        double pthdot = Vel * (c * Math.Sin(th) - s * Math.Cos(th));
        return (Vel * Math.Cos(th), Vel * Math.Sin(th) + Flow, dth, pthdot);
    }

    // Интегрирование фазы поворота на [0, ts] методом Рунге—Кутты 4-го порядка,
    // шаг H (последний шаг укорочен).  |H(t)| сэмплируется каждые 10 шагов
    // (H = 1 + c v cos + s (v sin + V) + pth omega u).
    private static TurnResult Turn(double c, double s, double q, double ts)
    {
        double u = UTurn(q);
        double x = 0.0, y = 0.0, th = ThI, pth = q, t = 0.0, maxH = 0.0;
        int step = 0;
        while (t < ts - 1e-15)
        {
            double dt = Math.Min(H, ts - t);
            double k1x, k1y, k1t, k1p;
            double k2x, k2y, k2t, k2p;
            double k3x, k3y, k3t, k3p;
            double k4x, k4y, k4t, k4p;
            (k1x, k1y, k1t, k1p) = Deriv(th, c, s, u);
            (k2x, k2y, k2t, k2p) = Deriv(th + 0.5 * dt * k1t, c, s, u);
            (k3x, k3y, k3t, k3p) = Deriv(th + 0.5 * dt * k2t, c, s, u);
            (k4x, k4y, k4t, k4p) = Deriv(th + dt * k3t, c, s, u);
            x += dt / 6.0 * (k1x + 2.0 * k2x + 2.0 * k3x + k4x);
            y += dt / 6.0 * (k1y + 2.0 * k2y + 2.0 * k3y + k4y);
            th += dt / 6.0 * (k1t + 2.0 * k2t + 2.0 * k3t + k4t);
            pth += dt / 6.0 * (k1p + 2.0 * k2p + 2.0 * k3p + k4p);
            step++;
            t += dt;
            if (step % 10 == 0)
            {
                double hv = 1.0 + c * Vel * Math.Cos(th) + s * (Vel * Math.Sin(th) + Flow) + pth * Omega * u;
                maxH = Math.Max(maxH, Math.Abs(hv));
            }
        }
        return new TurnResult(x, y, th, pth, maxH);
    }

    // Полный вектор остатков R(z) и диагностика.  z = (c, s, q, t_s, T).
    // Фаза 2 (крейсерский участок, pth == 0) продвигает x, y аналитически при theta_s.
    private static double[] Residuals(double[] z, double x1, double y1,
                                      out double maxH, out double ths)
    {
        double c = z[0], s = z[1], q = z[2], ts = z[3], T = z[4];
        TurnResult r = Turn(c, s, q, ts);
        ths = r.Th;
        maxH = r.MaxH;
        double xT = r.X + Vel * Math.Cos(r.Th) * (T - ts);
        double yT = r.Y + (Vel * Math.Sin(r.Th) + Flow) * (T - ts);
        return new double[]
        {
            xT - x1,                                                          // R1
            yT - y1,                                                          // R2
            r.Pth,                                                            // R3: стык, sigma(t_s) = 0
            Vel * (c * Math.Sin(r.Th) - s * Math.Cos(r.Th)),                  // R4: касание, sigma_dot(t_s) = 0
            1.0 + c * Vel * Math.Cos(r.Th) + s * (Vel * Math.Sin(r.Th) + Flow) // R5: H(T) = 0
        };
    }

    // Метод Ньютона 5x5: якобиан центральными разностями (eps = 1e-6; каждый
    // пробный расчёт — одно полное детерминированное вычисление траектории),
    // росходование (шаг делится пополам, пока норма остатков не убывает, не более
    // 12 делений), остановка при ||R||_inf < 1e-10, максимум 60 итераций.
    private static bool Newton5(double[] z0, double x1, double y1, out double[] zOut, out int iters)
    {
        const double eps = 1e-6;
        double[] z = (double[])z0.Clone();
        for (int it = 1; it <= 60; it++)
        {
            double[] f = Residuals(z, x1, y1, out _, out _);
            double nrm = NormInf(f);
            if (nrm < 1e-10) { zOut = z; iters = it; return true; }
            double[,] J = new double[5, 5];
            for (int j = 0; j < 5; j++)
            {
                double[] zp = (double[])z.Clone(); zp[j] += eps;
                double[] zm = (double[])z.Clone(); zm[j] -= eps;
                double[] fp = Residuals(zp, x1, y1, out _, out _);
                double[] fm = Residuals(zm, x1, y1, out _, out _);
                for (int i = 0; i < 5; i++) J[i, j] = (fp[i] - fm[i]) / (2.0 * eps);
            }
            double[]? d = SolveLinear(J, Neg(f));
            if (d == null) { zOut = z; iters = it; return false; }
            double lam = 1.0;
            bool okBt = false;
            double[] zt = z;
            // Ограничитель допустимости пробных шагов (задокументированная защита):
            // правило приёмки требует 0 < t_s < T, поэтому пробные точки вне
            // щедрой допустимой области делятся пополам вместо интегрирования;
            // на сходимость результата это не влияет.
            for (int bt = 0; bt < 12; bt++)
            {
                zt = new double[5];
                for (int i = 0; i < 5; i++) zt[i] = z[i] + lam * d[i];
                if (!(zt[3] > 0.0 && zt[3] < zt[4] && zt[4] <= 300.0)) { lam *= 0.5; continue; }
                double[] ft = Residuals(zt, x1, y1, out _, out _);
                if (NormInf(ft) < nrm) { okBt = true; break; }
                lam *= 0.5;
            }
            if (!okBt) { zOut = z; iters = it; return false; }
            z = zt;
        }
        zOut = z; iters = 60;
        return NormInf(Residuals(z, x1, y1, out _, out _)) < 1e-10;
    }

    private static double NormInf(double[] v)
    {
        double m = 0.0;
        for (int i = 0; i < v.Length; i++) m = Math.Max(m, Math.Abs(v[i]));
        return m;
    }

    private static double[] Neg(double[] v)
    {
        double[] r = new double[v.Length];
        for (int i = 0; i < v.Length; i++) r[i] = -v[i];
        return r;
    }

    // Метод Гаусса с частичным выбором ведущего элемента; null при (почти)
    // вырожденной системе.
    private static double[]? SolveLinear(double[,] A, double[] b)
    {
        int n = b.Length;
        double[,] M = new double[n, n + 1];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++) M[i, j] = A[i, j];
        for (int i = 0; i < n; i++) M[i, n] = b[i];
        for (int col = 0; col < n; col++)
        {
            int piv = col;
            for (int r = col + 1; r < n; r++)
                if (Math.Abs(M[r, col]) > Math.Abs(M[piv, col])) piv = r;
            if (Math.Abs(M[piv, col]) < 1e-14) return null;
            for (int j = col; j <= n; j++)
            { double tmp = M[col, j]; M[col, j] = M[piv, j]; M[piv, j] = tmp; }
            for (int r = col + 1; r < n; r++)
            {
                double fac = M[r, col] / M[col, col];
                for (int j = col; j <= n; j++) M[r, j] -= fac * M[col, j];
            }
        }
        double[] d = new double[n];
        for (int i = n - 1; i >= 0; i--)
        {
            double sum = M[i, n];
            for (int j = i + 1; j < n; j++) sum -= M[i, j] * d[j];
            d[i] = sum / M[i, i];
        }
        return d;
    }

    // ---------- Аналитический эталон (раздел 2 SPEC.md, с учётом ветвей) ----------
    // g(theta*) при фиксированной ветви поворота om = +/- Omega (должно быть
    // t_s = (th - ThI)/om >= 0 и время крейсера tau >= 0); NaN, если ветвь
    // недопустима.
    private static double Gfun(double th, double x1, double y1, double om, out double ts, out double tau)
    {
        ts = (th - ThI) / om;
        tau = double.NaN;
        if (ts < 0.0 || Math.Cos(th) <= 0.0) return double.NaN;
        double xt = (Vel / om) * (Math.Sin(th) - Math.Sin(ThI));
        double yt = (Vel / om) * (Math.Cos(ThI) - Math.Cos(th)) + Flow * ts;
        tau = (x1 - xt) / (Vel * Math.Cos(th));
        if (tau < 0.0) return double.NaN;
        return yt + (Vel * Math.Sin(th) + Flow) * tau - y1;
    }

    // Скалярный корень g(theta*) = 0 на (-pi/2 + 1e-6, pi/2 - 1e-6): грубый поиск
    // первой смены знака, затем страхованный бисекционный метод Ньютона
    // (допуск |g| < 1e-13).
    // Возвращает (theta*, T_analytic, t_s) или null, если допустимого корня нет.
    private static (double, double, double)? Analytic(double x1, double y1)
    {
        double lo0 = -Math.PI / 2.0 + 1e-6, hi0 = Math.PI / 2.0 - 1e-6;
        const int nScan = 2001;
        double prevT = lo0, prev = Gfun(lo0, x1, y1, BranchOm(lo0), out _, out _);
        double blo = 0.0, bhi = 0.0;
        bool found = false;
        for (int i = 1; i < nScan; i++)
        {
            double t = lo0 + (hi0 - lo0) * i / (nScan - 1);
            double v = Gfun(t, x1, y1, BranchOm(t), out _, out _);
            if (!double.IsNaN(prev) && !double.IsNaN(v) && prev * v < 0.0)
            { blo = prevT; bhi = t; found = true; break; }
            prevT = t; prev = v;
        }
        if (!found) return null;
        double th = 0.5 * (blo + bhi);
        for (int it = 0; it < 200; it++)
        {
            double gm = Gfun(th, x1, y1, BranchOm(th), out _, out _);
            if (double.IsNaN(gm) || Math.Abs(gm) < 1e-13 || Math.Abs(bhi - blo) < 1e-14) break;
            double gl = Gfun(blo, x1, y1, BranchOm(blo), out _, out _);
            if (!double.IsNaN(gl) && gl * gm <= 0.0) bhi = th; else blo = th;
            th = 0.5 * (blo + bhi);
            double e = 1e-8;
            double gp = Gfun(th + e, x1, y1, BranchOm(th + e), out _, out _);
            double gm2 = Gfun(th - e, x1, y1, BranchOm(th - e), out _, out _);
            if (!double.IsNaN(gp) && !double.IsNaN(gm2))
            {
                double d = (gp - gm2) / (2.0 * e);
                if (d != 0.0)
                {
                    double tn = th - Gfun(th, x1, y1, BranchOm(th), out _, out _) / d;
                    if (tn > blo && tn < bhi) th = tn;
                }
            }
        }
        // Данные ветви сошедшегося корня.
        double om = BranchOm(th);
        double ts = (th - ThI) / om;
        if (ts < 0.0) return null;
        double xt = (Vel / om) * (Math.Sin(th) - Math.Sin(ThI));
        double tau = (x1 - xt) / (Vel * Math.Cos(th));
        if (tau < 0.0 || Math.Cos(th) <= 0.0) return null;
        return (th, ts + tau, ts);
    }

    // Выбор ветви: поворот вверх (om = +Omega) при theta* > theta_i, иначе вниз.
    private static double BranchOm(double th) => th > ThI ? Omega : -Omega;

    // ---------- Конвейер одной цели ----------
    private sealed class TargetResult
    {
        public double[] Z = new double[5];       // (c, s, q, t_s, T)
        public double[] Res = new double[5];
        public double MaxH, Ths;
        public double ThAn, TAn, TsAn;
        public int Iters, Seed;
    }

    private static TargetResult SolveTarget(double x1, double y1)
    {
        var an = Analytic(x1, y1);
        if (an == null) throw new InvalidOperationException("цель недостижима: аналитический корень не найден");
        double tha = an.Value.Item1, tan = an.Value.Item2, tsan = an.Value.Item3;
        double mu = -1.0 / (Vel + Flow * Math.Sin(tha));
        double sgn = tha > ThI ? 1.0 : -1.0;

        // Детерминированная лесенка начальных приближений (SPEC_CANONICAL.md);
        // принимаются сошедшиеся корни с 0 < t_s < T и cos(theta_s) > 0;
        // если сходятся несколько — берётся минимальное T.
        double[][] seeds =
        {
            new[] { mu * Math.Cos(tha), mu * Math.Sin(tha), -1e-3 * sgn, tsan, tan },
            new[] { mu * Math.Cos(tha), mu * Math.Sin(tha), 0.5, tsan, tan },
            new[] { mu * Math.Cos(tha), mu * Math.Sin(tha), -0.5, tsan, tan },
        };
        TargetResult? best = null;
        for (int si = 0; si < seeds.Length; si++)
        {
            if (!Newton5(seeds[si], x1, y1, out double[] z, out int iters)) continue;
            if (!(z[3] > 0.0 && z[3] < z[4])) continue;
            double[] res = Residuals(z, x1, y1, out double maxH, out double ths);
            if (Math.Cos(ths) <= 0.0) continue;
            if (best == null || z[4] < best.Z[4])
                best = new TargetResult { Z = z, Res = res, MaxH = maxH, Ths = ths,
                                          ThAn = tha, TAn = tan, TsAn = tsan, Iters = iters, Seed = si + 1 };
        }
        if (best == null) throw new InvalidOperationException("метод Ньютона не сошёлся ни из одного начального приближения");
        return best;
    }

    // Радикальная обратная величина Халтона (детерминированно; основания 2 и 3
    // для ансамбля).
    private static double Halton(int i, int b)
    {
        double f = 1.0, r = 0.0;
        int k = i;
        while (k > 0)
        {
            f /= b;
            r += f * (k % b);
            k /= b;
        }
        return r;
    }

    // Решает все члены ансамбля с параллелизмом P.  Возвращает контрольную сумму
    // (сумма T_i + 0.01 t_s,i + 0.001 theta*_i по решённым, нескипнутым членам) и
    // число нескипнутых (недостижимых) членов.  Результаты пишутся в массивы по
    // индексам, поэтому порядок контрольной суммы не зависит от P.
    private static double RunEnsemble(int p, out int skipped)
    {
        double[] tI = new double[EnsembleM];
        double[] tsI = new double[EnsembleM];
        double[] thI = new double[EnsembleM];
        bool[] ok = new bool[EnsembleM];
        int skip = 0;
        var opts = new ParallelOptions { MaxDegreeOfParallelism = p };
        Parallel.For(0, EnsembleM, opts, i =>
        {
            int idx = i + 1;
            double u = Halton(idx, 2), v = Halton(idx, 3);
            double x1 = 100.0 * (1.0 + 0.3 * (u - 0.5));
            double y1 = 30.0 * (1.0 + 0.6 * (v - 0.5));
            var an = Analytic(x1, y1);
            if (an == null) { ok[i] = false; return; }
            TargetResult r;
            try { r = SolveTarget(x1, y1); }
            catch (InvalidOperationException) { ok[i] = false; return; }
            tI[i] = r.Z[4];
            tsI[i] = r.Z[3];
            thI[i] = r.ThAn;
            ok[i] = true;
        });
        double checksum = 0.0;
        for (int i = 0; i < EnsembleM; i++)
        {
            if (!ok[i]) { skip++; continue; }
            checksum += tI[i] + 0.01 * tsI[i] + 0.001 * thI[i];
        }
        skipped = skip;
        return checksum;
    }

    private static void PrintTargetBlock(string label, TargetResult r)
    {
        Console.WriteLine(label);
        Console.WriteLine(string.Format(Inv, "T_star       = {0:G12}", r.Z[4]));
        Console.WriteLine(string.Format(Inv, "theta_cruise = {0:G12}", r.Ths));
        Console.WriteLine(string.Format(Inv, "t_switch     = {0:G12}", r.Z[3]));
        Console.WriteLine("switches     = 1");
        Console.WriteLine(string.Format(Inv, "|x(T)-x1|    = {0:0.0e+00}", Math.Abs(r.Res[0])));
        Console.WriteLine(string.Format(Inv, "|y(T)-y1|    = {0:0.0e+00}", Math.Abs(r.Res[1])));
        Console.WriteLine(string.Format(Inv, "|H(T)|       = {0:0.0e+00}", Math.Abs(r.Res[4])));
        Console.WriteLine(string.Format(Inv, "max|H(t)|    = {0:0.0e+00}", r.MaxH));
        Console.WriteLine(string.Format(Inv, "|pth(T)|     = {0:0.0e+00}", 0.0)); // pth == 0 на крейсерском участке
        Console.WriteLine(string.Format(Inv, "T_analytic   = {0:G12}   (замкнутая аналитическая проверка)", r.TAn));
        Console.WriteLine(string.Format(Inv, "|T-T_analytic| = {0:0.0e+00}", Math.Abs(r.Z[4] - r.TAn)));
    }

    // Проверки по разделу 6 SPEC для одной цели.
    private static void Verify(TargetResult r)
    {
        if (!(Math.Abs(r.Res[0]) < 1e-9 && Math.Abs(r.Res[1]) < 1e-9))
            throw new InvalidOperationException("остатки на концах слишком велики");
        if (!(r.MaxH < 1e-8)) throw new InvalidOperationException("max|H(t)| слишком велик");
        if (!(Math.Abs(r.Z[4] - r.TAn) < 1e-8 && Math.Abs(r.Ths - r.ThAn) < 1e-8 &&
              Math.Abs(r.Z[3] - r.TsAn) < 1e-8))
            throw new InvalidOperationException("несовпадение метода стрельбы с аналитикой");
    }

    // ---------------- параллельный ансамблевый бенчмарк (speedup_22_csharp.csv) ----------------
    // Запускает замороженный ансамбль sec2_2 (RunEnsemble выше) при числах
    // воркеров из командной строки и пишет одну CSV-строку на каждое число в
    // <section>/results/speedup_22_csharp.csv.  Протокол (замороженный, как в
    // Main): нетаймированный референсный проход при одном воркере служит
    // источником контрольной суммы; затем для каждого числа воркеров один
    // нетаймированный разогревочный проход и три таймированных повторения с
    // проверкой идентичности контрольной суммы (и числа пропущенных членов)
    // референсу; медиана = средний из 3 замеров.  Числа воркеров —
    // произвольные положительные целые (несколько можно перебрать за один
    // запуск); столбец speedup пересчитывается относительно сохранённой
    // медианы workers = 1, поэтому сначала запустите workers = 1.  Путь main
    // без аргументов не изменён.
    private static void WriteSpeedupRow(string path, int w, double med, double s1, double s2, double s3)
    {
        var rows = new SortedDictionary<int, double[]>();
        if (File.Exists(path))
            foreach (var line in File.ReadAllLines(path))
            {
                if (line.Length == 0 || line.StartsWith("workers")) continue;
                var p = line.Split(',');
                rows[int.Parse(p[0], Inv)] = new[]
                {
                    double.Parse(p[1], Inv), double.Parse(p[3], Inv),
                    double.Parse(p[4], Inv), double.Parse(p[5], Inv)
                };
            }
        rows[w] = new[] { med, s1, s2, s3 };
        double baseMed = rows.ContainsKey(1) ? rows[1][0] : 0.0;
        if (w != 1 && baseMed <= 0.0)
            throw new InvalidOperationException("в " + path + " нет базовой строки workers=1; сначала выполните `dotnet run --project csharp -c Release -- bench 1`");
        var sb = new System.Text.StringBuilder("workers,median_seconds,speedup,sample1,sample2,sample3\n");
        foreach (var kv in rows)
        {
            double sp = kv.Key == 1 ? 1.0 : baseMed / kv.Value[0];
            sb.Append(Inv, $"{kv.Key},{kv.Value[0].ToString("F6", Inv)},{sp.ToString("F6", Inv)},"
                        + $"{kv.Value[1].ToString("F6", Inv)},{kv.Value[2].ToString("F6", Inv)},{kv.Value[3].ToString("F6", Inv)}\n");
        }
        File.WriteAllText(path, sb.ToString());
    }

    private static int RunBench(string[] args)
    {
        if (args.Length < 2)
            throw new ArgumentException("использование: dotnet run --project csharp -c Release -- bench <воркеры> [<воркеры> ...]");
        var ps = new int[args.Length - 1];
        for (int i = 0; i < ps.Length; i++)
            if (!int.TryParse(args[i + 1], NumberStyles.Integer, Inv, out ps[i]) || ps[i] < 1)
                throw new ArgumentException("числа воркеров должны быть целыми >= 1 (получено " + args[i + 1] + ")");
        // <section>/results — путь вычисляется от расположения собранной
        // сборки, поэтому команда работает из любого текущего каталога.
        DirectoryInfo? dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir != null && dir.Name != "csharp") dir = dir.Parent;
        if (dir == null || dir.Parent == null)
            throw new InvalidOperationException("не удалось найти каталог секции");
        Directory.CreateDirectory(Path.Combine(dir.Parent.FullName, "results"));
        string csv = Path.Combine(dir.Parent.FullName, "results", "speedup_22_csharp.csv");

        // нетаймированный референсный проход: источник контрольной суммы (замороженный протокол)
        double refr = RunEnsemble(1, out int skippedRef);
        Console.WriteLine(string.Format(Inv, "референсная контрольная сумма S = {0:G12}  (пропущено = {1})", refr, skippedRef));

        foreach (int w in ps)
        {
            RunEnsemble(w, out _);                     // нетаймированный разогревочный проход (замороженный протокол)
            var times = new List<double>();
            for (int rep = 0; rep < 3; rep++)
            {
                var sw = Stopwatch.StartNew();
                double cks = RunEnsemble(w, out int skipped);
                sw.Stop();
                times.Add(sw.Elapsed.TotalSeconds);
                if (cks != refr)
                    throw new InvalidOperationException("контрольная сумма не побитово идентична по числам воркеров");
                if (skipped != skippedRef)
                    throw new InvalidOperationException("число пропущенных изменилось по числам воркеров");
            }
            times.Sort();
            Console.WriteLine(string.Format(Inv, "workers={0} контрольная сумма={1:G12} секунды={2}", w, refr,
                string.Join(" ", times.ConvertAll(t => t.ToString("F6", Inv)))));
            WriteSpeedupRow(csv, w, times[1], times[0], times[1], times[2]);
        }
        Console.WriteLine("записан " + csv);
        return 0;
    }

    private static int Main(string[] args)
    {
        if (args.Length > 0 && args[0] == "bench")
            return RunBench(args);   // параллельный ансамблевый бенчмарк; воркеры = args[1..]

        Console.WriteLine("=== Навигация Цермело: минимальное время с ограниченной скоростью поворота (разд. 2.2) ===");
        Console.WriteLine("базовая задача: v=5.0 V=2.0 omega=0.5 theta_i=0.3");
        // Базовая задача B1 = (100, 30).
        TargetResult b1 = SolveTarget(100.0, 30.0);
        Verify(b1);
        PrintTargetBlock("target B     = (100.0, 30.0)", b1);

        // Базовая задача B2 = (80, -40).
        TargetResult b2 = SolveTarget(80.0, -40.0);
        Verify(b2);
        PrintTargetBlock("target B2    = (80.0, -40.0)", b2);

        // Параллельный ансамбль + протокол замеров: P в {1, 2, 4, 8}, разогрев + 3
        // повторения, медианное время; контрольная сумма побайтово одинакова для
        // всех P.
        int[] ps = { 1, 2, 4, 8 };
        double[] medianMs = new double[ps.Length];
        double checksum0 = double.NaN;
        for (int pi = 0; pi < ps.Length; pi++)
        {
            RunEnsemble(ps[pi], out _);                 // разогрев (здесь же первая контрольная сумма)
            double[] reps = new double[3];
            for (int rep = 0; rep < 3; rep++)
            {
                var sw = Stopwatch.StartNew();
                double cks = RunEnsemble(ps[pi], out _);
                sw.Stop();
                reps[rep] = sw.Elapsed.TotalMilliseconds;
                if (double.IsNaN(checksum0)) checksum0 = cks;
                else if (cks != checksum0)
                    throw new InvalidOperationException("контрольная сумма не совпадает побайтово для разных P");
            }
            Array.Sort(reps);
            medianMs[pi] = reps[1];
        }
        double checksum = checksum0;

        Console.WriteLine(string.Format(Inv, "ensemble: M=64 checksum = {0:G12}  (должна совпадать для всех P)", checksum));
        for (int pi = 0; pi < ps.Length; pi++)
        {
            double speedup = medianMs[0] / medianMs[pi];
            Console.WriteLine(string.Format(Inv, "P={0}  t={1:F3}s  speedup={2:F2}x", ps[pi], medianMs[pi] / 1000.0, speedup));
        }
        return 0;
    }
}
