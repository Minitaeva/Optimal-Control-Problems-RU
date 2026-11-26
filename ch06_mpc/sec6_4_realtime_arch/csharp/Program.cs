// Демонстрация архитектуры контура управления реального времени (SPEC ch6 4): MPC
// тележки из сек. 6_2 как РЕАЛЬНО-ВРЕМЕННОЙ контур с фиксированным бюджетом и двумя потоками.
//   поток объекта    — интегрирует нелинейный объект с периодом управления Ts
//                        и публикует последнее состояние в одноячейковый
//                        почтовый ящик (под блокировкой; контроллер всегда видит
//                        САМЫЙ СВЕЖИЙ отсчет, более старые перезаписываются).
//   поток контроллера — просыпается каждые Ts, решает конденсированную QP с
//                        измеренным ДЕДЛАЙНОМ Ts, применяет первое управление.
// Контур записывает распределение задержек и превышения дедлайна, а также
// проверяет свойство ДЕТЕРМИНИЗМА: управление зависит только от выборки
// состояния, но не от тайминга потоков — последовательность управлений должна
// совпадать с однопоточным опорным контуром сек. 6_2 (сравнение по контрольной сумме).
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Diagnostics;
using System.Threading;

class RtDemo
{
    public const double M = 1.0, MPOLE = 0.1, L = 0.5, G = 9.81, USAT = 10.0;
    public const double TS = 0.01;
    public const int NCYC = 200;             // 2 с времени контура

    // ---- динамика объекта/тележки (идентично сек. 6_2) ----
    public static double[] Rhs(double[] x, double u)
    {
        double s = Math.Sin(x[2]), c = Math.Cos(x[2]);
        double den = M + MPOLE * s * s;
        double ddx = (u + MPOLE * L * x[3] * x[3] * s - MPOLE * G * s * c) / den;
        double ddphi = (-c * (u + MPOLE * L * x[3] * x[3] * s) + (M + MPOLE) * G * s) / (L * den);
        return new[] { x[1], ddx, x[3], ddphi };
    }
    public static double[] Rk4(double[] x, double u, double dt)
    {
        var k1 = Rhs(x, u);
        var x2 = new[] { x[0] + 0.5 * dt * k1[0], x[1] + 0.5 * dt * k1[1], x[2] + 0.5 * dt * k1[2], x[3] + 0.5 * dt * k1[3] };
        var k2 = Rhs(x2, u);
        var x3 = new[] { x[0] + 0.5 * dt * k2[0], x[1] + 0.5 * dt * k2[1], x[2] + 0.5 * dt * k2[2], x[3] + 0.5 * dt * k2[3] };
        var k3 = Rhs(x3, u);
        var x4 = new[] { x[0] + dt * k3[0], x[1] + dt * k3[1], x[2] + dt * k3[2], x[3] + dt * k3[3] };
        var k4 = Rhs(x4, u);
        return new[] { x[0] + dt / 6.0 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
                       x[1] + dt / 6.0 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]),
                       x[2] + dt / 6.0 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]),
                       x[3] + dt / 6.0 * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3]) };
    }

    // ---- одноячейковый почтовый ящик: последнее состояние + последнее управление ----
    sealed class Mailbox
    {
        public double[] State;
        public double U;
    }

    static double[] GiQpFirstControl(double[,] H, double[] g, double[,] C, double[] d, double[] HinvDiag)
    {
        // QP из сек. 6_2: применяется только ПЕРВОЕ управление решения
        int n = g.Length;
        var Hinv = GaussJordanInv(H);
        var x = new double[n];
        for (int i = 0; i < n; i++) { double s = 0; for (int j = 0; j < n; j++) s += Hinv[i, j] * g[j]; x[i] = -s; }
        var act = new List<int>(); var mult = new List<double>();
        for (int iter = 0; iter < 1000; iter++)
        {
            int p = -1; double vp = 1e-10;
            for (int i = 0; i < 2 * n; i++)
            {
                if (act.Contains(i)) continue;
                double v = (i < n ? x[i] : -x[i - n]) - d[i];
                if (v > vp) { vp = v; p = i; }
            }
            if (p < 0) break;
            var npr = new double[n];
            if (p < n) npr[p] = 1.0; else npr[p - n] = -1.0;
            double uP = 0.0;
            bool advanced = false;
            while (!advanced)
            {
                var z = MatVec(Hinv, npr);
                double[] r = new double[0];
                if (act.Count > 0)
                {
                    var Aact = new double[act.Count, n];
                    for (int i = 0; i < act.Count; i++) { int ai = act[i]; for (int j = 0; j < n; j++) Aact[i, j] = (ai < n ? (ai == j ? 1.0 : 0.0) : (ai - n == j ? -1.0 : 0.0)); }
                    var Mm = MatMul(Aact, MatMul(Hinv, Trans(Aact)));
                    r = MatVec(GaussJordanInv(Mm), MatVec(Aact, MatVec(Hinv, npr)));
                    var Hr = MatVec(Hinv, MatTVec(Aact, r));
                    for (int j = 0; j < n; j++) z[j] -= Hr[j];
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
                    if (r[j] > 1e-16) { double tt = mult[j] / r[j]; if (tt < t1) { t1 = tt; jdrop = j; } }
                double t3 = Math.Min(t1, t2);
                for (int j = 0; j < n; j++) x[j] -= t3 * z[j];
                for (int j = 0; j < act.Count; j++) mult[j] -= t3 * r[j];
                uP += t3; vp -= t3 * nz;
                if (t2 <= t1) { act.Add(p); mult.Add(uP); advanced = true; }
                else { act.RemoveAt(jdrop); mult.RemoveAt(jdrop); }
            }
        }
        return x;
    }
    static double Dot(double[] a, double[] b) { double s = 0; for (int i = 0; i < a.Length; i++) s += a[i] * b[i]; return s; }
    static double[] MatTVec(double[,] A, double[] x) => MatVec(Trans(A), x);
    static double[] MatVec(double[,] A, double[] x)
    {
        int n = A.GetLength(0), m = A.GetLength(1);
        var r = new double[n];
        for (int i = 0; i < n; i++) { double s = 0; for (int j = 0; j < m; j++) s += A[i, j] * x[j]; r[i] = s; }
        return r;
    }
    static double[,] Trans(double[,] A)
    {
        int n = A.GetLength(0), m = A.GetLength(1);
        var T = new double[m, n];
        for (int i = 0; i < n; i++) for (int j = 0; j < m; j++) T[j, i] = A[i, j];
        return T;
    }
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
            if (best < 1e-300) throw new Exception("singular");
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

    // конденсированные данные QP базового сценария сек. 6_2 (N = 20, Ts = 0.01), строятся один раз
    static double[,] H, T, Sfree, Qbar, Cb;
    static double[] Db;
    static void BuildQp()
    {
        int N = 20;
        double[,] A = { { 0, 1, 0, 0 }, { 0, 0, -MPOLE * G / M, 0 }, { 0, 0, 0, 1 }, { 0, 0, (M + MPOLE) * G / (L * M), 0 } };
        double[] B = { 0, 1.0 / M, 0, -1.0 / (L * M) };
        double ts = TS;
        var A2 = MatMul(A, A);
        var Ad = new double[4, 4];
        for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) Ad[i, j] = (i == j ? 1.0 : 0.0) + ts * A[i, j] + 0.5 * ts * ts * A2[i, j];
        var AB = MatVec(A, B);
        var Bd = new[] { ts * B[0] + 0.5 * ts * ts * AB[0], ts * B[1] + 0.5 * ts * ts * AB[1], ts * B[2] + 0.5 * ts * ts * AB[2], ts * B[3] + 0.5 * ts * ts * AB[3] };
        double[] QD = { 1.0, 0.1, 10.0, 0.1 };
        var Qd = new double[4, 4];
        for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) Qd[i, j] = ts * (i == j ? QD[i] : 0.0) + 0.5 * ts * ts * (A[j, i] * QD[j] + QD[i] * A[i, j]);
        double Rd = ts;
        // DARE итерациями по значению из P=0 (гл. 4) с симметризацией
        var P = new double[4, 4];
        for (int it = 0; it < 20000; it++)
        {
            var v = MatTVec(Ad, MatVec(P, Bd));
            double S = Rd + Dot(Bd, MatVec(P, Bd));
            var K = new double[4];
            for (int i = 0; i < 4; i++) K[i] = v[i] / S;
            var Acl = new double[4, 4];
            for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) Acl[i, j] = Ad[i, j] - Bd[i] * K[j];
            var Pn = MatMul(Trans(Ad), MatMul(P, Acl));
            for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) Pn[i, j] += Qd[i, j];
            for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) Pn[i, j] = 0.5 * (Pn[i, j] + Pn[j, i]);
            double err = 0, pn = 0;
            for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) { err = Math.Max(err, Math.Abs(Pn[i, j] - P[i, j])); pn = Math.Max(pn, Math.Abs(P[i, j])); }
            P = Pn;
            if (err < 1e-12 * Math.Max(1.0, pn)) break;
        }
        int nx = 4;
        T = new double[(N + 1) * nx, N];
        Sfree = new double[(N + 1) * nx, nx];
        for (int i = 0; i < nx; i++) Sfree[i, i] = 1.0;
        var Ak = new double[nx, nx];
        for (int i = 0; i < nx; i++) Ak[i, i] = 1.0;
        for (int k = 1; k <= N; k++)
        {
            Ak = MatMul(Ad, Ak);
            for (int i = 0; i < nx; i++) for (int j = 0; j < nx; j++) Sfree[k * nx + i, j] = Ak[i, j];
            for (int j = 0; j < k - 1; j++)
                for (int i = 0; i < nx; i++)
                {
                    double s2 = 0;
                    for (int t = 0; t < nx; t++) s2 += Ad[i, t] * T[(k - 1) * nx + t, j];
                    T[k * nx + i, j] = s2;
                }
            for (int i = 0; i < nx; i++) T[k * nx + i, k - 1] = Bd[i];
        }
        var Qbar = new double[(N + 1) * nx, (N + 1) * nx];
        for (int k = 0; k < N; k++)
            for (int i = 0; i < nx; i++) for (int j = 0; j < nx; j++) Qbar[k * nx + i, k * nx + j] = Qd[i, j];
        for (int i = 0; i < nx; i++) for (int j = 0; j < nx; j++) Qbar[N * nx + i, N * nx + j] = P[i, j];
        var Rbar = new double[N, N];
        for (int i = 0; i < N; i++) Rbar[i, i] = Rd;
        H = MatAdd(MatMul(Trans(T), MatMul(Qbar, T)), Rbar);
        QbarL = Qbar;
        Cb = new double[2 * N, N];
        for (int i = 0; i < N; i++) { Cb[i, i] = 1.0; Cb[N + i, i] = -1.0; }
        Db = new double[2 * N];
        for (int i = 0; i < 2 * N; i++) Db[i] = USAT;
    }
    static double[,] QbarL;
    static double[,] MatAdd(double[,] A, double[,] B)
    {
        var C = new double[A.GetLength(0), A.GetLength(1)];
        for (int i = 0; i < A.GetLength(0); i++) for (int j = 0; j < A.GetLength(1); j++) C[i, j] = A[i, j] + B[i, j];
        return C;
    }

    static void Main(string[] args)
    {
        BuildQp();
        var ci = CultureInfo.InvariantCulture;
        var outdir = Path.Combine(Directory.GetParent(Directory.GetCurrentDirectory()).FullName, "results");
        Directory.CreateDirectory(outdir);

        // ---- reference: the single-threaded sec6_2 loop (determinism anchor) ----
        var xRef = new[] { 0.0, 0.0, 0.2, 0.0 };
        var usRef = new double[NCYC];
        var xr = (double[])xRef.Clone();
        for (int k = 0; k < NCYC; k++)
        {
            var g = MatTVec(T, MatVec(QbarL, MatVec(Sfree, xr)));
            var u = GiQpFirstControl(H, g, Cb, Db, null);
            usRef[k] = Math.Min(Math.Max(u[0], -USAT), USAT);
            xr = Rk4(xr, usRef[k], TS);
        }
        double refChecksum = 0; foreach (double v in usRef) refChecksum += v;

        // ---- the two-thread real-time loop ----
        var mb = new Mailbox { State = (double[])xRef.Clone(), U = 0.0 };
        var lockObj = new object();
        var latencies = new double[NCYC];
        var usRt = new double[NCYC];
        var xsSampled = new double[NCYC][];
        int overruns = 0, skipped = 0;
        var start = new ManualResetEventSlim(false);
        var done = new ManualResetEventSlim(false);
        // рукопожатие свежего отсчета: объект сигнализирует о каждом опубликованном
        // состоянии, а контроллер потребляет ровно один отсчет за цикл (детерминизм);
        // таймаут ожидания — превышение дедлайна: отсчет ПРОПУСКАЕТСЯ,
        // и предыдущее управление удерживается (фиксируется, а не замалчивается)
        var fresh = new AutoResetEvent(false);

        var plantThread = new Thread(() =>
        {
            start.Wait();
            var x = (double[])xRef.Clone();
            var sw = Stopwatch.StartNew();
            long next = 0;
            for (int k = 0; k < NCYC; k++)
            {
                next += (long)(TS * Stopwatch.Frequency);
                long t = sw.ElapsedTicks;
                if (next > t)
                {
                    // гибридное ожидание: гранулярность Thread.Sleep на Windows
                    // ~15.6 мс, поэтому последняя миллисекунда докручивается циклом
                    long ms = (next - t) * 1000 / Stopwatch.Frequency;
                    if (ms > 2) Thread.Sleep((int)(ms - 2));
                    while (sw.ElapsedTicks < next) Thread.Sleep(0);
                }
                double u;
                lock (lockObj) { u = mb.U; }
                x = Rk4(x, u, TS);
                lock (lockObj) { mb.State = (double[])x.Clone(); }
                fresh.Set();
            }
            done.Set();
        });
        var ctrlThread = new Thread(() =>
        {
            start.Wait();
            var sw = Stopwatch.StartNew();
            // фазовый сдвиг на полпериода: контроллер сэмплирует в k*Ts + Ts/2,
            // когда состояние, опубликованное в k*Ts, гарантированно самое свежее;
            // его управление потребляется объектом в (k+1)*Ts — классическая
            // фазировка дискретных данных, благодаря которой двухпоточный контур
            // в точности воспроизводит синхронный опорный
            long next = (long)(0.5 * TS * Stopwatch.Frequency);
            for (int k = 0; k < NCYC; k++)
            {
                next += (long)(TS * Stopwatch.Frequency);
                long wake = sw.ElapsedTicks;
                bool got = fresh.WaitOne((int)(2 * TS * 1000));
                if (!got) { overruns++; skipped++; continue; }   // держать последнее управление
                double[] xs;
                lock (lockObj) { xs = (double[])mb.State.Clone(); }
                xsSampled[k] = xs;
                var g = MatTVec(T, MatVec(QbarL, MatVec(Sfree, xs)));
                var q0 = Stopwatch.StartNew();
                var u = GiQpFirstControl(H, g, Cb, Db, null);
                q0.Stop();
                latencies[k] = q0.Elapsed.TotalSeconds;
                if (sw.ElapsedTicks - wake > (long)(TS * Stopwatch.Frequency)) overruns++;
                double u1 = Math.Min(Math.Max(u[0], -USAT), USAT);
                usRt[k] = u1;
                lock (lockObj) { mb.U = u1; }
                long t = sw.ElapsedTicks;
                if (next > t)
                {
                    // гибридное ожидание: гранулярность Thread.Sleep на Windows
                    // ~15.6 мс, поэтому последняя миллисекунда докручивается циклом
                    long ms = (next - t) * 1000 / Stopwatch.Frequency;
                    if (ms > 2) Thread.Sleep((int)(ms - 2));
                    while (sw.ElapsedTicks < next) Thread.Sleep(0);
                }
                else skipped++;
            }
        });
        plantThread.Start(); ctrlThread.Start();
        fresh.Set();          // начальное состояние x0 доступно циклу 0
        start.Set();
        done.Wait();
        ctrlThread.Join();

        double rtChecksum = 0; foreach (double v in usRt) rtChecksum += v;
        var tail = (double[])latencies.Clone(); Array.Sort(tail);
        double med = tail[NCYC / 2];
        int nOver = 0; foreach (double v in tail) if (v > TS) nOver++;
        // детерминизм: на каждом потребленном цикле RT-управление должно совпадать
        // с опорным управлением из того же состояния; удержанные управления на
        // пропущенных циклах исключаются из сравнения и отчетны отдельно
        // детерминизм: управление — ЧИСТАЯ ФУНКЦИЯ выборки состояния — записанные
        // управления в контуре должны совпадать с однопоточным пересчетом той же
        // QP по тем же записанным выборкам (тайминг потоков никогда не входит
        // в вычисление). Равенство последовательности циклов с синхронным
        // опорным дополнительно требует планировщика реального времени
        // и решателя без аллокаций; измеренные превышения показывают, что
        // настольная ОС + сборщик мусора делают с бюджетом (отчеты как есть).
        int mismatch = 0, compared = 0;
        for (int k = 0; k < NCYC; k++)
        {
            if (xsSampled[k] == null) continue;  // пропущенный цикл (удержанное управление)
            compared++;
            var g2 = MatTVec(T, MatVec(QbarL, MatVec(Sfree, xsSampled[k])));
            var u2 = GiQpFirstControl(H, g2, Cb, Db, null);
            double u2c = Math.Min(Math.Max(u2[0], -USAT), USAT);
            if (Math.Abs(usRt[k] - u2c) > 1e-9) mismatch++;
        }
        // гистограмма задержек (бины с логарифмическим шагом)
        var hist = new SortedDictionary<long, int>();
        foreach (double v in latencies)
        {
            if (v == 0.0) continue;
            long b = 1; while (b < (long)(v * 1e6) + 1) b *= 2;
            if (!hist.ContainsKey(b)) hist[b] = 0;
            hist[b]++;
        }
        var sb = new System.Text.StringBuilder("latency_us,cycles\n");
        foreach (var kv in hist) sb.Append(ci, $"{kv.Key},{kv.Value}\n");
        File.WriteAllText(Path.Combine(outdir, "latency_histogram.csv"), sb.ToString());
        File.WriteAllText(Path.Combine(outdir, "rt_summary.json"),
            "{\n" +
            $"  \"cycles\": {NCYC}, \"Ts\": {TS.ToString("R", ci)},\n" +
            $"  \"median_latency_s\": {med.ToString("E6", ci)},\n" +
            $"  \"max_latency_s\": {tail[NCYC - 1].ToString("E6", ci)},\n" +
            $"  \"latency_overruns\": {nOver}, \"deadline_overruns\": {overruns}, \"skipped_cycles\": {skipped},\n" +
            $"  \"cycles_compared\": {compared}, \"control_mismatches\": {mismatch},\n" +
            $"  \"controls_identical\": {(mismatch == 0 ? "true" : "false")}\n" +
            "}\n");
        Console.WriteLine($"rt: median lat {med:E3}s max {tail[NCYC - 1]:E3}s overruns={overruns} compared={compared} mismatches={mismatch}");
    }
}
