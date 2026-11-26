// Эталонная реализация задачи о брахистохроне (глава книги, разд. 2.1).
// Непрямой метод: пристрелка циклоиды с защищённым методом Ньютона,
// независимая проверка квадратурой Симпсона, аналитический ориентир для
// прямой хорды, минимизация однопараметрического пробного семейства методом
// золотого сечения и детерминированный параллельный ансамбль Халтона(2,3)
// (M = 256) с протоколом замера времени и ускорения.
// Используется только BCL; весь вывод не зависит от локали (инвариантная культура).
// Детерминированность: никаких случайных чисел; ансамбль использует
// последовательности Халтона с ручным радикальным обращением, а контрольная
// сумма накапливается в фиксированном порядке индексов, поэтому она
// побитово идентична для любого числа потоков P.

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Threading.Tasks;

internal static class Program
{
    // Константы задачи (SPEC).
    private const double X1 = 1.0;   // горизонтальное расстояние  [м]
    private const double Y1 = 0.5;   // вертикальное падение       [м] (вниз положительно)
    private const double G = 9.81;   // ускорение свободного падения [м/с^2]

    private const int EnsembleM = 256;
    private static readonly CultureInfo Inv = CultureInfo.InvariantCulture;

    // Приведённая краевая задача: F(tau) = (tau - sin tau) - r (1 - cos tau).
    private static double F(double tau, double r)
        => (tau - Math.Sin(tau)) - r * (1.0 - Math.Cos(tau));

    // dF/dtau = (1 - cos tau) - r sin tau.
    private static double Fprime(double tau, double r)
        => (1.0 - Math.Cos(tau)) - r * Math.Sin(tau);

    // Результат полного решения одного элемента (базовая задача или элемент ансамбля).
    private readonly struct SolveResult
    {
        public readonly double Tau, A, TStar, Alpha, TAlpha;
        public readonly int NewtonIters;
        public SolveResult(double tau, double a, double tStar, double alpha, double tAlpha, int iters)
        { Tau = tau; A = a; TStar = tStar; Alpha = alpha; TAlpha = tAlpha; NewtonIters = iters; }
    }

    // Защищённый метод Ньютона для tau_f на отрезке [pi, 2*pi - 0.1]:
    // шаг Ньютона, при уходе за пределы отрезка — шаг бисекции.
    // Остановка при |F| < 1e-13 или |dtau| < 1e-14 (максимум 100 итераций).
    private static SolveResult SolveMember(double x1, double y1, bool recordHistory, double[]? tauHist, double[]? fHist)
    {
        double r = x1 / y1;
        double lo = Math.PI;
        double hi = 2.0 * Math.PI - 0.1;

        // Проверка отрезка (SPEC требует F(lo) < 0, F(hi) > 0).
        double flo = F(lo, r);
        double fhi = F(hi, r);
        if (!(flo < 0.0)) throw new InvalidOperationException("проверка отрезка не пройдена: F(lo) >= 0");
        if (!(fhi > 0.0)) throw new InvalidOperationException("проверка отрезка не пройдена: F(hi) <= 0");

        double tau = lo;            // начальное приближение tau0 = pi
        double blo = lo, bhi = hi;  // поддерживаемый отрезок с переменой знака
        int k = 0;
        int iters = 0;
        if (recordHistory && tauHist != null && fHist != null)
        {
            tauHist[k] = tau; fHist[k] = flo; k++;
        }

        for (iters = 1; iters <= 100; iters++)
        {
            double ft = F(tau, r);
            double dt = ft / Fprime(tau, r);
            double tNew = tau - dt;
            // Защита: при выходе за пределы отрезка — шаг бисекции
            // (также защищает от не-конечного шага Ньютона).
            if (double.IsNaN(tNew) || tNew <= blo || tNew >= bhi)
                tNew = 0.5 * (blo + bhi);

            double fNew = F(tNew, r);
            // Поддержание отрезка (F строго возрастает на [pi, 2*pi)).
            if (fNew < 0.0) blo = tNew; else bhi = tNew;

            if (recordHistory && tauHist != null && fHist != null && k < tauHist.Length)
            {
                tauHist[k] = tNew; fHist[k] = fNew; k++;
            }

            bool done = Math.Abs(fNew) < 1e-13 || Math.Abs(tNew - tau) < 1e-14;
            tau = tNew;
            if (done) break;
        }

        double a = y1 / (1.0 - Math.Cos(tau));
        double tStar = tau * Math.Sqrt(a / G);

        // Минимизация времени пробного семейства методом золотого сечения по alpha на [0.3, 3.0].
        double alpha = GoldenSection(x1, y1, out double tAlpha);

        return new SolveResult(tau, a, tStar, alpha, tAlpha, iters);
    }

    // Время пробной кривой y = y1 (x/x1)^alpha квадратурой Симпсона
    // по phi в [0, pi/2] с подстановкой x = x1 sin^2(phi) и
    // dx = 2 x1 sin(phi) cos(phi) dphi (SPEC), 400 панелей.
    //
    // Учебный момент о граничной точке (с поправкой на неверное утверждение SPEC):
    // преобразованный подынтегральный выражение НЕ ограничено при phi = 0, кроме
    // случая alpha = 1. Обозначив B = (alpha*y1/x1)^2 и s = sin(phi), оно равно
    //   f(phi) = 2 x1 cos(phi)/sqrt(2 g y1) * s^(1-alpha) * sqrt(1 + B s^(4 alpha-4))
    // так что f ~ C phi^(alpha-1) с C = 2 alpha y1/sqrt(2 g y1) при alpha < 1 и
    // f ~ D phi^(1-alpha) с D = 2 x1/sqrt(2 g y1) при 1 < alpha < 2.
    // Особенность интегрируема, поэтому первая панель [0, 2h] интегрируется
    // аналитически по главному члену, а Симпсон работает на [2h, pi/2].
    // При alpha = 1 подынтегральное выражение гладкое, и его значение при
    // phi = 0 равно точному пределу. При alpha >= 2 время расходится
    // (логарифмически при alpha = 2); сырое значение квадратуры сохраняется
    // как большое конечное значение только для сетки на рисунке.
    private static double TrialCurveTime(double alpha, double x1, double y1)
    {
        const int panels = 400;          // 400 панелей, 401 точка (SPEC)
        double h = (Math.PI / 2.0) / panels;
        double correction = 0.0;
        double f0 = 0.0;
        int start;
        if (alpha < 1.0)
        {
            double c = 2.0 * alpha * y1 / Math.Sqrt(2.0 * G * y1);
            correction = c * Math.Pow(2.0 * h, alpha) / alpha; // интеграл C phi^(alpha-1) по [0, 2h]
            start = 2;
        }
        else if (alpha > 1.0 && alpha < 2.0)
        {
            double d = 2.0 * x1 / Math.Sqrt(2.0 * G * y1);
            correction = d * Math.Pow(2.0 * h, 2.0 - alpha) / (2.0 - alpha); // интеграл D phi^(1-alpha) по [0, 2h]
            start = 2;
        }
        else if (Math.Abs(alpha - 1.0) < 1e-12)
        {
            // Точное значение в граничной точке: f(0) = 2 x1 sqrt((1 + k^2)/(2 g y1)), k = y1/x1.
            double k = y1 / x1;
            f0 = 2.0 * x1 * Math.Sqrt((1.0 + k * k) / (2.0 * G * y1));
            start = 0;
        }
        else // alpha >= 2: ветвь с расходящимся временем (только для рисунка/сетки)
        {
            start = 0;
        }

        double sum = 0.0;
        for (int i = start; i <= panels; i++)
        {
            double phi = i * h;
            double f;
            if (i == 0)
            {
                f = f0;
            }
            else
            {
                double s = Math.Sin(phi);
                double c = Math.Cos(phi);
                double x = x1 * s * s;
                double y = y1 * Math.Pow(x / x1, alpha);
                double yp = alpha * y / x;   // dy/dx для степенного семейства
                f = Math.Sqrt((1.0 + yp * yp) / (2.0 * G * y)) * 2.0 * x1 * s * c;
            }
            sum += (i == start || i == panels) ? f : ((i & 1) == 1 ? 4.0 * f : 2.0 * f);
        }
        return correction + sum * h / 3.0;
    }

    // Поиск золотого сечения для min T(alpha) на [0.3, 3.0], точность 1e-10 по
    // ширине интервала, максимум 200 итераций. Детерминировано: фиксированная схема итераций.
    private static double GoldenSection(double x1, double y1, out double tMin)
    {
        double a = 0.3, b = 3.0;
        double gr = (Math.Sqrt(5.0) - 1.0) / 2.0; // 1/phi
        double c = b - gr * (b - a);
        double d = a + gr * (b - a);
        double fc = TrialCurveTime(c, x1, y1);
        double fd = TrialCurveTime(d, x1, y1);
        int it = 0;
        while ((b - a) > 1e-10 && it < 200)
        {
            it++;
            if (fc < fd)
            {
                b = d; d = c; fd = fc;
                c = b - gr * (b - a);
                fc = TrialCurveTime(c, x1, y1);
            }
            else
            {
                a = c; c = d; fc = fd;
                d = a + gr * (b - a);
                fd = TrialCurveTime(d, x1, y1);
            }
        }
        double alpha = 0.5 * (a + b);
        tMin = TrialCurveTime(alpha, x1, y1);
        return alpha;
    }

    // Радикальное обращение (Халтон) в основании b, реализовано вручную согласно SPEC.
    private static double RadicalInverse(int i, int b)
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

    // Хранилище ансамбля: результаты по элементам пишутся в фиксированные ячейки,
    // поэтому накопление контрольной суммы не зависит от порядка, заданного числом потоков.
    private static readonly double[] EnsT = new double[EnsembleM];
    private static readonly double[] EnsAlpha = new double[EnsembleM];

    private static void RunEnsemble(int p)
    {
        Parallel.For(0, EnsembleM, new ParallelOptions { MaxDegreeOfParallelism = p }, i =>
        {
            double u = RadicalInverse(i + 1, 2);
            double v = RadicalInverse(i + 1, 3);
            double x1i = X1 * (1.0 + 0.1 * (u - 0.2));
            double y1i = Y1 * (1.0 + 0.1 * (v - 0.2));
            SolveResult res = SolveMember(x1i, y1i, false, null, null);
            EnsT[i] = res.TStar;
            EnsAlpha[i] = res.Alpha;
        });
    }

    // Накопление в фиксированном порядке -> побитово идентичная контрольная сумма для всех P.
    private static double Checksum()
    {
        double cs = 0.0;
        for (int i = 0; i < EnsembleM; i++)
            cs += EnsT[i] + 0.01 * EnsAlpha[i];
        return cs;
    }

    // Независимая проверка Симпсоном T*: интегрирование ds/v вдоль
    // восстановленной циклоиды по tau в [0, tau_f] с N = 401 точкой.
    // Учебный момент: y(0) = 0 делает сырую дробь sqrt(x'^2+y'^2)/sqrt(2gy)
    // вида 0/0 при tau = 0; особенность устранимая (аналитически ds/v =
    // sqrt(a/g) d tau, подынтегральное выражение постоянно), поэтому в левой
    // граничной точке вычисляется аналитический предел sqrt(a/g), а в остальных
    // точках — сырая дробь.
    private static double QuadTime(double a, double tauF)
    {
        const int panels = 400; // 401 точка
        double h = tauF / panels;
        double sum = 0.0;
        for (int i = 0; i <= panels; i++)
        {
            double f;
            if (i == 0)
            {
                f = Math.Sqrt(a / G); // аналитический предел в устранимой особенной точке
            }
            else
            {
                double tau = i * h;
                double xp = a * (1.0 - Math.Cos(tau));
                double yp = a * Math.Sin(tau);
                double y = a * (1.0 - Math.Cos(tau));
                f = Math.Sqrt(xp * xp + yp * yp) / Math.Sqrt(2.0 * G * y);
            }
            sum += (i == 0 || i == panels) ? f : ((i & 1) == 1 ? 4.0 * f : 2.0 * f);
        }
        return sum * h / 3.0;
    }

    // ---------------- параллельный ансамблевый бенчмарк (speedup_21_csharp.csv) ----------------
    // Запускает замороженный ансамбль sec2_1 (RunEnsemble/Checksum выше) при
    // числах воркеров из командной строки и пишет одну CSV-строку на каждое
    // число в <section>/results/speedup_21_csharp.csv.  Протокол (замороженный,
    // как в Main): один нетаймированный разогревочный проход RunEnsemble(1)
    // служит источником контрольной суммы; затем для каждого числа воркеров
    // три таймированных повторения с проверкой побитовой идентичности
    // контрольной суммы (накопление в фиксированном порядке) референсу;
    // медиана = средний из 3 замеров.  Числа воркеров — произвольные
    // положительные целые (несколько можно перебрать за один запуск); столбец
    // speedup пересчитывается относительно сохранённой медианы workers = 1,
    // поэтому сначала запустите workers = 1.  Путь main без аргументов не
    // изменён.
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
        string csv = Path.Combine(dir.Parent.FullName, "results", "speedup_21_csharp.csv");

        // нетаймированный разогревочный проход: источник контрольной суммы (замороженный протокол)
        RunEnsemble(1);
        double refr = Checksum();
        Console.WriteLine(string.Format(Inv, "референсная контрольная сумма S = {0:G12}", refr));

        foreach (int w in ps)
        {
            var times = new List<double>();
            for (int rep = 0; rep < 3; rep++)
            {
                var watch = Stopwatch.StartNew();
                RunEnsemble(w);
                watch.Stop();
                times.Add(watch.Elapsed.TotalSeconds);
                if (Checksum() != refr)
                    throw new InvalidOperationException("контрольная сумма не побитово идентична по числам воркеров");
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

        // ---------- Раздел 1: базовая задача, пристрелка циклоиды ----------
        const int histCap = 110;
        double[] tauHist = new double[histCap];
        double[] fHist = new double[histCap];
        SolveResult baseRes = SolveMember(X1, Y1, true, tauHist, fHist);

        double tauF = baseRes.Tau;
        double aCyc = baseRes.A;
        double tStar = baseRes.TStar;

        // Невязки краевой задачи.
        double resF = F(tauF, X1 / Y1);
        double resX = aCyc * (tauF - Math.Sin(tauF)) - X1;
        double resY = aCyc * (1.0 - Math.Cos(tauF)) - Y1;

        // Сохранение истории итераций Ньютона для графика сходимости.
        using (var sw = new StreamWriter("newton_history.csv"))
        {
            sw.WriteLine("k,tau,F");
            for (int i = 0; i < histCap && (i == 0 || tauHist[i] != 0.0); i++)
                sw.WriteLine(string.Format(Inv, "{0},{1:G17},{2:G17}", i, tauHist[i], fHist[i]));
        }

        // Независимая проверка квадратурой (раздел 1б).
        double tQuad = QuadTime(aCyc, tauF);

        // ---------- Раздел 2: ориентиры для сравнения ----------
        // Прямая хорда: аналитическое время.
        double k = Y1 / X1;
        double tLine = Math.Sqrt(2.0 * X1 * (1.0 + k * k) / (G * k));

        // Пробное семейство на сетке -> trial_family.csv (данные для рисунка).
        using (var sw = new StreamWriter("trial_family.csv"))
        {
            sw.WriteLine("alpha,T");
            for (int i = 0; i <= 16; i++)
            {
                double alpha = 0.4 + 0.1 * i; // {0.4, ..., 2.0}, 17 значений
                sw.WriteLine(string.Format(Inv, "{0:G12},{1:G12}", alpha, TrialCurveTime(alpha, X1, Y1)));
            }
        }

        // ---------- Раздел 3: параллельный ансамбль + замер времени ----------
        RunEnsemble(1); // сначала один небольшой разогревающий прогон (не замеряется)
        int[] ps = { 1, 2, 4, 8 };
        double[] medianMs = new double[ps.Length];
        double[] checksumPerP = new double[ps.Length];
        for (int pi = 0; pi < ps.Length; pi++)
        {
            double[] times = new double[3];
            for (int rep = 0; rep < 3; rep++)
            {
                var watch = Stopwatch.StartNew();
                RunEnsemble(ps[pi]);
                watch.Stop();
                times[rep] = watch.Elapsed.TotalMilliseconds;
            }
            Array.Sort(times);
            medianMs[pi] = times[1];             // медианное стенное время
            checksumPerP[pi] = Checksum();       // проверка детерминированности по P
        }
        for (int pi = 1; pi < ps.Length; pi++)
            if (checksumPerP[pi] != checksumPerP[0])
                throw new InvalidOperationException("контрольная сумма не совпадает побитово для разных чисел потоков");
        double checksum = checksumPerP[0];

        // ---------- Раздел 4: маркированный вывод ----------
        Console.WriteLine("=== Задача о брахистохроне: непрямой метод / пристрелка циклоиды (разд. 2.1) ===");
        Console.WriteLine("исходная задача: x1=1.0 y1=0.5 g=9.81");
        Console.WriteLine(string.Format(Inv, "tau_f        = {0:G12}", tauF));
        Console.WriteLine(string.Format(Inv, "a            = {0:G12}", aCyc));
        Console.WriteLine(string.Format(Inv, "T_star       = {0:G12}", tStar));
        Console.WriteLine(string.Format(Inv, "|F(tau_f)|   = {0:0.0e+00}", Math.Abs(resF)));
        Console.WriteLine(string.Format(Inv, "x(tf)-x1     = {0:0.0e+00}", resX));
        Console.WriteLine(string.Format(Inv, "y(tf)-y1     = {0:0.0e+00}", resY));
        Console.WriteLine(string.Format(Inv, "T_quad       = {0:G12}   (независимая проверка Симпсоном)", tQuad));
        Console.WriteLine(string.Format(Inv, "T_line       = {0:G12}", tLine));
        Console.WriteLine(string.Format(Inv, "T_line/T_star= {0:G12}", tLine / tStar));
        Console.WriteLine(string.Format(Inv, "alpha*       = {0:G12}  T(alpha*) = {1:G12}  (выше T_star)", baseRes.Alpha, baseRes.TAlpha));
        Console.WriteLine(string.Format(Inv, "newton_iters = {0}", baseRes.NewtonIters));
        Console.WriteLine(string.Format(Inv, "ансамбль: M=256 контрольная сумма = {0:G12}  (должна совпадать для всех P)", checksum));
        for (int pi = 0; pi < ps.Length; pi++)
        {
            double speedup = medianMs[0] / medianMs[pi];
            Console.WriteLine(string.Format(Inv, "P={0}  t={1:F3}s  speedup={2:F2}x", ps[pi], medianMs[pi] / 1000.0, speedup));
        }

        // Сводка проверки в консоль: сообщается согласие значений.
        Console.WriteLine(string.Format(Inv, "|T_quad - T_star| = {0:0.0e+00}", Math.Abs(tQuad - tStar)));
        return 0;
    }
}
