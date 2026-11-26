// Р Р°Р·РґРµР» 2.4: РґРµС‚РµСЂРјРёРЅРёСЂРѕРІР°РЅРЅРѕРµ РёРЅС‚РµРіСЂРёСЂРѕРІР°РЅРёРµ Рё Р·Р°С‰РёС‰С‘РЅРЅС‹Р№ РјРµС‚РѕРґ СЃС‚СЂРµР»СЊР±С‹.
using System.Diagnostics;
using System.Globalization;
using System.Text.Json;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
var oscillator = (Rhs)((t, y) => new[] { y[1], -y[0] });
if (args.Length > 0 && args[0] == "bench") { return RunBench24(args); }   // РїРѕРґРєРѕРјР°РЅРґР° Р±РµРЅС‡РјР°СЂРєР° (RunBench24 РЅРёР¶Рµ); СЌРєСЃРїРµСЂРёРјРµРЅС‚ Р±РµР· Р°СЂРіСѓРјРµРЅС‚РѕРІ РЅРµ РІС‹РїРѕР»РЅСЏРµС‚СЃСЏ

var goddard = (Rhs)((t, y) => {
    double drag = 310 * y[1] * y[1] * Math.Exp(-500 * (y[0] - 1));
    return new[] { y[1], (3.5 - drag) / y[2] - 1 / (y[0] * y[0]), -7.0 };
});
double OscError(double[] y) => Math.Max(Math.Abs(y[0] - Math.Cos(10)), Math.Abs(y[1] + Math.Sin(10)));
var fixedResults = new List<object>();
foreach (double h in new[] { 0.2, 0.1, 0.05, 0.025 }) {
    var r = Integrators.Rk4(oscillator, 0, 10, new[] { 1.0, 0.0 }, h);
    fixedResults.Add(new { h, error = OscError(r.Y), r.Evaluations, r.Accepted });
}
var adaptiveResults = new List<object>();
foreach (double tol in new[] { 1e-4, 1e-6, 1e-8, 1e-10 }) {
    var r = Integrators.Rk45(oscillator, 0, 10, new[] { 1.0, 0.0 }, tol, tol, 0.5);
    adaptiveResults.Add(new { tol, error = OscError(r.Y), r.Evaluations, r.Accepted, r.Rejected, minStep = r.Steps.Min(), maxStep = r.Steps.Max() });
}
var adaptiveTrace = Integrators.Rk45(oscillator, 0, 10, new[] { 1.0, 0.0 }, 1e-8, 1e-8, 0.5);
using (var csv = new StreamWriter("rk45_steps_h2.csv")) {
    csv.WriteLine("t_end,step"); double time = 0;
    foreach (double step in adaptiveTrace.Steps) { time += step; csv.WriteLine($"{time:R},{step:R}"); }
}
if (OscError(Integrators.Rk4(oscillator, 0, 10, new[] { 1.0, 0.0 }, 0.1).Y) /
    OscError(Integrators.Rk4(oscillator, 0, 10, new[] { 1.0, 0.0 }, 0.05).Y) < 14)
    throw new Exception("РџСЂРѕРІРµСЂРєР° СЃС…РѕРґРёРјРѕСЃС‚Рё RK4 РЅРµ РїСЂРѕР№РґРµРЅР°.");
if (OscError(Integrators.Rk45(oscillator, 0, 10, new[] { 1.0, 0.0 }, 1e-8, 1e-8, 0.5).Y) >=
    OscError(Integrators.Rk45(oscillator, 0, 10, new[] { 1.0, 0.0 }, 1e-6, 1e-6, 0.5).Y))
    throw new Exception("РџСЂРѕРІРµСЂРєР° РґРѕРїСѓСЃРєР° RK45 РЅРµ РїСЂРѕР№РґРµРЅР°.");
var reference = Integrators.Rk4(goddard, 0, 0.02, new[] { 1.0, 0.0, 1.0 }, 0.000001);
if (MaxError(reference.Y, Integrators.Rk45(goddard, 0, 0.02, new[] { 1.0, 0.0, 1.0 }, 1e-12, 1e-12, 0.001).Y) > 1e-10)
    throw new Exception("РџСЂРѕРІРµСЂРєР° СЃРѕРіР»Р°СЃРёСЏ РёРЅС‚РµРіСЂР°С‚РѕСЂРѕРІ Р“РѕРґРґР°СЂРґР° РЅРµ РїСЂРѕР№РґРµРЅР°.");
var goddardResults = new List<object>();
foreach (double h in new[] { 0.004, 0.002, 0.001, 0.0005 }) {
    var r = Integrators.Rk4(goddard, 0, 0.02, new[] { 1.0, 0.0, 1.0 }, h);
    goddardResults.Add(new { method = "RK4", parameter = h, error = MaxError(r.Y, reference.Y), r.Evaluations, r.Accepted, r.Rejected });
}
foreach (double tol in new[] { 1e-4, 1e-6, 1e-8, 1e-10 }) {
    var r = Integrators.Rk45(goddard, 0, 0.02, new[] { 1.0, 0.0, 1.0 }, tol, tol, 0.001);
    goddardResults.Add(new { method = "RK45", parameter = tol, error = MaxError(r.Y, reference.Y), r.Evaluations, r.Accepted, r.Rejected });
}
// РЎС‚СЂРµР»СЊР±Р°: y''=-y, y(0)=1, y(1)=0.5; РЅРµРёР·РІРµСЃС‚РЅС‹Р№ РЅР°С‡Р°Р»СЊРЅС‹Р№ РЅР°РєР»РѕРЅ СЂР°РІРµРЅ (0.5-cos(1))/sin(1).
double Residual(double s) => Integrators.Rk4(oscillator, 0, 1, new[] { 1.0, s }, 0.01).Y[0] - 0.5;
var shooting = RootSolver.SafeguardedNewton(Residual, -4, 4, 1e-12, 100);
if (Math.Abs(Residual(shooting.Root)) > 1e-12 || Math.Abs(shooting.Root - (0.5 - Math.Cos(1)) / Math.Sin(1)) > 1e-10)
    throw new Exception("РџСЂРѕРІРµСЂРєР° РјРµС‚РѕРґР° СЃС‚СЂРµР»СЊР±С‹ РЅРµ РїСЂРѕР№РґРµРЅР°.");
var ensemble = new double[64];
double Member(int i) {
    double target = 0.3 + i * 0.005;
    double F(double s) => Integrators.Rk4(oscillator, 0, 1, new[] { 1.0, s }, 0.01).Y[0] - target;
    return RootSolver.SafeguardedNewton(F, -4, 4, 1e-12, 100).Root;
}
void RunEnsemble(int workers) => Parallel.For(0, ensemble.Length, new ParallelOptions { MaxDegreeOfParallelism = workers }, i => ensemble[i] = Member(i));
RunEnsemble(1);
double expected = ensemble.Sum();
var timing = new List<(int Workers, double Seconds, double Checksum)>();
foreach (int workers in new[] { 1, 2, 4, 8 }) {
    var times = new double[3];
    for (int k = 0; k < times.Length; k++) {
        var sw = Stopwatch.StartNew(); RunEnsemble(workers); sw.Stop(); times[k] = sw.Elapsed.TotalSeconds;
        if (ensemble.Sum() != expected) throw new Exception("РљРѕРЅС‚СЂРѕР»СЊРЅР°СЏ СЃСѓРјРјР° Р°РЅСЃР°РјР±Р»СЏ РёР·РјРµРЅРёР»Р°СЃСЊ.");
    }
    Array.Sort(times); timing.Add((workers, times[1], ensemble.Sum()));
}
var output = new {
    runtime = System.Runtime.InteropServices.RuntimeInformation.FrameworkDescription,
    os = System.Runtime.InteropServices.RuntimeInformation.OSDescription,
    processorCount = Environment.ProcessorCount,
    oscillatorRk4 = fixedResults, oscillatorRk45 = adaptiveResults,
    goddardReference = reference.Y, goddard = goddardResults,
    shooting = new { shooting.Root, shooting.Iterations, residual = Residual(shooting.Root), exact = (0.5 - Math.Cos(1)) / Math.Sin(1) },
    ensemble = timing.Select(x => new { workers = x.Workers, seconds = x.Seconds, speedup = timing[0].Seconds / x.Seconds, checksum = x.Checksum })
};
string json = JsonSerializer.Serialize(output, new JsonSerializerOptions { WriteIndented = true });
File.WriteAllText("summary_h2.json", json);
Console.WriteLine(json);
return 0;   // РєРѕРЅРµС† РїСѓС‚Рё СЌРєСЃРїРµСЂРёРјРµРЅС‚Р° Р±РµР· Р°СЂРіСѓРјРµРЅС‚РѕРІ (РїРѕРґРєРѕРјР°РЅРґР° Р±РµРЅС‡РјР°СЂРєР° РІРѕР·РІСЂР°С‰Р°РµС‚СЃСЏ СЂР°РЅСЊС€Рµ)

// ---------------- РїР°СЂР°Р»Р»РµР»СЊРЅС‹Р№ Р±РµРЅС‡РјР°СЂРє СЌРєСЃРїРµСЂРёРјРµРЅС‚Р° (speedup_24_csharp_h2.csv) ----------------
// Р—Р°РїСѓСЃРєР°РµС‚ Р·Р°РјРѕСЂРѕР¶РµРЅРЅС‹Р№ 64-С†РµР»РµРІРѕР№ СЌРєСЃРїРµСЂРёРјРµРЅС‚ СЌС‚РѕР№ СЃРµРєС†РёРё (Member РІС‹С€Рµ)
// РїСЂРё С‡РёСЃР»Р°С… РІРѕСЂРєРµСЂРѕРІ РёР· РєРѕРјР°РЅРґРЅРѕР№ СЃС‚СЂРѕРєРё Рё РїРёС€РµС‚ РѕРґРЅСѓ CSV-СЃС‚СЂРѕРєСѓ РЅР° РєР°Р¶РґРѕРµ
// С‡РёСЃР»Рѕ РІ <section>/results/speedup_24_csharp_h2.csv.  РџСЂРѕС‚РѕРєРѕР» (Р·Р°РјРѕСЂРѕР¶РµРЅРЅС‹Р№,
// РєР°Рє РІ Р·Р°РїСѓСЃРєРµ РІС‹С€Рµ): РїРѕСЃР»РµРґРѕРІР°С‚РµР»СЊРЅР°СЏ Р±Р°Р·Р° РїСЂРё РѕРґРЅРѕРј РІРѕСЂРєРµСЂРµ СЃР»СѓР¶РёС‚
// РёСЃС‚РѕС‡РЅРёРєРѕРј РєРѕРЅС‚СЂРѕР»СЊРЅРѕР№ СЃСѓРјРјС‹ Рё РїСЂРѕРіСЂРµРІРѕРј; Р·Р°С‚РµРј РґР»СЏ РєР°Р¶РґРѕРіРѕ С‡РёСЃР»Р°
// РІРѕСЂРєРµСЂРѕРІ С‚СЂРё С‚Р°Р№РјРёСЂРѕРІР°РЅРЅС‹С… РїРѕРІС‚РѕСЂРµРЅРёСЏ СЃ РїСЂРѕРІРµСЂРєРѕР№ РїРѕР±РёС‚РѕРІРѕР№ РёРґРµРЅС‚РёС‡РЅРѕСЃС‚Рё
// РєРѕРЅС‚СЂРѕР»СЊРЅРѕР№ СЃСѓРјРјС‹ (РЅР°РєРѕРїР»РµРЅРёРµ РїРѕ С„РёРєСЃРёСЂРѕРІР°РЅРЅС‹Рј РёРЅРґРµРєСЃР°Рј) Р±Р°Р·Рµ; РјРµРґРёР°РЅР° =
// СЃСЂРµРґРЅРёР№ РёР· 3 Р·Р°РјРµСЂРѕРІ.  Р§РёСЃР»Р° РІРѕСЂРєРµСЂРѕРІ вЂ” РїСЂРѕРёР·РІРѕР»СЊРЅС‹Рµ РїРѕР»РѕР¶РёС‚РµР»СЊРЅС‹Рµ С†РµР»С‹Рµ
// (РЅРµСЃРєРѕР»СЊРєРѕ РјРѕР¶РЅРѕ РїРµСЂРµР±СЂР°С‚СЊ Р·Р° РѕРґРёРЅ Р·Р°РїСѓСЃРє); СЃС‚РѕР»Р±РµС† speedup
// РїРµСЂРµСЃС‡РёС‚С‹РІР°РµС‚СЃСЏ РѕС‚РЅРѕСЃРёС‚РµР»СЊРЅРѕ СЃРѕС…СЂР°РЅС‘РЅРЅРѕР№ РјРµРґРёР°РЅС‹ workers = 1, РїРѕСЌС‚РѕРјСѓ
// СЃРЅР°С‡Р°Р»Р° Р·Р°РїСѓСЃС‚РёС‚Рµ workers = 1.  Р‘РµРЅС‡РјР°СЂРє РІС‹РґРµР»СЏРµС‚ СЃРѕР±СЃС‚РІРµРЅРЅС‹Р№ РјР°СЃСЃРёРІ
// СЂРµР·СѓР»СЊС‚Р°С‚РѕРІ (РґРёСЃРїРµС‚С‡РµСЂ РІС‹С€Рµ СЃСЂР°Р±Р°С‚С‹РІР°РµС‚ РґРѕ РєРѕРґР° СЌРєСЃРїРµСЂРёРјРµРЅС‚Р° Р±РµР·
// Р°СЂРіСѓРјРµРЅС‚РѕРІ, РїРѕСЌС‚РѕРјСѓ РїСѓС‚СЊ Р±РµР· Р°СЂРіСѓРјРµРЅС‚РѕРІ Рё РµРіРѕ РІС‹РІРѕРґС‹ РЅРµ РёР·РјРµРЅСЏСЋС‚СЃСЏ).
void WriteSpeedupRow24(string path, int w, double med, double s1, double s2, double s3)
{
    var rows = new SortedDictionary<int, double[]>();
    if (File.Exists(path))
        foreach (var line in File.ReadAllLines(path))
        {
            if (line.Length == 0 || line.StartsWith("workers")) continue;
            var p = line.Split(',');
            rows[int.Parse(p[0], CultureInfo.InvariantCulture)] = new[]
            {
                double.Parse(p[1], CultureInfo.InvariantCulture), double.Parse(p[3], CultureInfo.InvariantCulture),
                double.Parse(p[4], CultureInfo.InvariantCulture), double.Parse(p[5], CultureInfo.InvariantCulture)
            };
        }
    rows[w] = new[] { med, s1, s2, s3 };
    double baseMed = rows.ContainsKey(1) ? rows[1][0] : 0.0;
    if (w != 1 && baseMed <= 0.0)
        throw new InvalidOperationException("РІ " + path + " РЅРµС‚ Р±Р°Р·РѕРІРѕР№ СЃС‚СЂРѕРєРё workers=1; СЃРЅР°С‡Р°Р»Р° РІС‹РїРѕР»РЅРёС‚Рµ `dotnet run --project csharp -c Release -- bench 1`");
    var sb = new System.Text.StringBuilder("workers,median_seconds,speedup,sample1,sample2,sample3\n");
    foreach (var kv in rows)
    {
        double sp = kv.Key == 1 ? 1.0 : baseMed / kv.Value[0];
        sb.Append(CultureInfo.InvariantCulture, $"{kv.Key},{kv.Value[0].ToString("F6", CultureInfo.InvariantCulture)},{sp.ToString("F6", CultureInfo.InvariantCulture)},"
                    + $"{kv.Value[1].ToString("F6", CultureInfo.InvariantCulture)},{kv.Value[2].ToString("F6", CultureInfo.InvariantCulture)},{kv.Value[3].ToString("F6", CultureInfo.InvariantCulture)}\n");
    }
    File.WriteAllText(path, sb.ToString());
}

int RunBench24(string[] benchArgs)
{
    if (benchArgs.Length < 2)
        throw new ArgumentException("РёСЃРїРѕР»СЊР·РѕРІР°РЅРёРµ: dotnet run --project csharp -c Release -- bench <РІРѕСЂРєРµСЂС‹> [<РІРѕСЂРєРµСЂС‹> ...]");
    var ps = new int[benchArgs.Length - 1];
    for (int i = 0; i < ps.Length; i++)
        if (!int.TryParse(benchArgs[i + 1], out ps[i]) || ps[i] < 1)
            throw new ArgumentException("С‡РёСЃР»Р° РІРѕСЂРєРµСЂРѕРІ РґРѕР»Р¶РЅС‹ Р±С‹С‚СЊ С†РµР»С‹РјРё >= 1 (РїРѕР»СѓС‡РµРЅРѕ " + benchArgs[i + 1] + ")");
    // <section>/results вЂ” РїСѓС‚СЊ РІС‹С‡РёСЃР»СЏРµС‚СЃСЏ РѕС‚ СЂР°СЃРїРѕР»РѕР¶РµРЅРёСЏ СЃРѕР±СЂР°РЅРЅРѕР№
    // СЃР±РѕСЂРєРё, РїРѕСЌС‚РѕРјСѓ РєРѕРјР°РЅРґР° СЂР°Р±РѕС‚Р°РµС‚ РёР· Р»СЋР±РѕРіРѕ С‚РµРєСѓС‰РµРіРѕ РєР°С‚Р°Р»РѕРіР°.
    DirectoryInfo? dir = new DirectoryInfo(AppContext.BaseDirectory);
    while (dir != null && dir.Name != "csharp" && dir.Name != "csharp_h2") dir = dir.Parent;
    if (dir == null || dir.Parent == null)
        throw new InvalidOperationException("РЅРµ СѓРґР°Р»РѕСЃСЊ РЅР°Р№С‚Рё РєР°С‚Р°Р»РѕРі СЃРµРєС†РёРё");
    Directory.CreateDirectory(Path.Combine(dir.Parent.FullName, "results"));
    string csv = Path.Combine(dir.Parent.FullName, "results", "speedup_24_csharp_h2.csv" );

    // СЃРѕР±СЃС‚РІРµРЅРЅС‹Р№ РјР°СЃСЃРёРІ СЂРµР·СѓР»СЊС‚Р°С‚РѕРІ + С‚Р° Р¶Рµ СЃС…РµРјР° С‡Р»РµРЅР° Р°РЅСЃР°РјР±Р»СЏ Рё С‚Р° Р¶Рµ
    // РїР°СЂР°Р»Р»РµР»СЊРЅР°СЏ РёРґРёРѕРјР°, С‡С‚Рѕ Рё РІ Р·Р°РїСѓСЃРєРµ Р±РµР· Р°СЂРіСѓРјРµРЅС‚РѕРІ РІС‹С€Рµ (Parallel.For
    // РІ С„РёРєСЃРёСЂРѕРІР°РЅРЅС‹Рµ РёРЅРґРµРєСЃС‹)
    var ens = new double[64];
    void RunAt(int w) => Parallel.For(0, ens.Length, new ParallelOptions { MaxDegreeOfParallelism = w }, i => ens[i] = Member(i));

    // РїРѕСЃР»РµРґРѕРІР°С‚РµР»СЊРЅР°СЏ Р±Р°Р·Р°: РёСЃС‚РѕС‡РЅРёРє РєРѕРЅС‚СЂРѕР»СЊРЅРѕР№ СЃСѓРјРјС‹ Рё РїСЂРѕРіСЂРµРІ (Р·Р°РјРѕСЂРѕР¶РµРЅРЅС‹Р№ РїСЂРѕС‚РѕРєРѕР»)
    RunAt(1);
    double expected = ens.Sum();
    Console.WriteLine("СЂРµС„РµСЂРµРЅСЃРЅР°СЏ РєРѕРЅС‚СЂРѕР»СЊРЅР°СЏ СЃСѓРјРјР° sum_roots = " + expected.ToString("G12", CultureInfo.InvariantCulture));

    foreach (int w in ps)
    {
        var times = new List<double>();
        for (int rep = 0; rep < 3; rep++)
        {
            var sw = Stopwatch.StartNew();
            RunAt(w);
            sw.Stop();
            times.Add(sw.Elapsed.TotalSeconds);
            if (ens.Sum() != expected)
                throw new InvalidOperationException("РєРѕРЅС‚СЂРѕР»СЊРЅР°СЏ СЃСѓРјРјР° Р°РЅСЃР°РјР±Р»СЏ РёР·РјРµРЅРёР»Р°СЃСЊ.");
        }
        times.Sort();
        Console.WriteLine($"workers={w} РєРѕРЅС‚СЂРѕР»СЊРЅР°СЏ СЃСѓРјРјР°={expected.ToString("G12", CultureInfo.InvariantCulture)} СЃРµРєСѓРЅРґС‹={string.Join(" ", times.ConvertAll(t => t.ToString("F6", CultureInfo.InvariantCulture)))}");
        WriteSpeedupRow24(csv, w, times[1], times[0], times[1], times[2]);
    }
    Console.WriteLine("Р·Р°РїРёСЃР°РЅ " + csv);
    return 0;
}

static double MaxError(double[] x, double[] y) => x.Zip(y, (a, b) => Math.Abs(a - b)).Max();
delegate double[] Rhs(double t, double[] y);
record IntegrationResult(double[] Y, int Evaluations, int Accepted, int Rejected, List<double> Steps);

static class Integrators {
    static double[] Combine(double[] y, double h, params (double a, double[] k)[] terms) {
        var z = (double[])y.Clone();
        for (int i = 0; i < z.Length; i++) foreach (var (a, k) in terms) z[i] += h * a * k[i];
        return z;
    }
    public static IntegrationResult Rk4(Rhs f, double t, double end, double[] initial, double h) {
        double[] y = (double[])initial.Clone(); int n = 0; var steps = new List<double>();
        while (t < end) {
            double dt = Math.Min(h, end - t); if (dt <= 1e-14 * Math.Max(1, Math.Abs(end))) break;
            var k1 = f(t, y); var k2 = f(t + dt / 2, Combine(y, dt, (0.5, k1)));
            var k3 = f(t + dt / 2, Combine(y, dt, (0.5, k2))); var k4 = f(t + dt, Combine(y, dt, (1, k3)));
            y = Combine(y, dt, (1.0/6, k1), (1.0/3, k2), (1.0/3, k3), (1.0/6, k4));
            t += dt; n++; steps.Add(dt);
        }
        return new(y, 4 * n, n, 0, steps);
    }
    // Р”РѕСЂРјР°РЅ вЂ” РџСЂРёРЅСЃ 5(4), Р»РѕРєР°Р»СЊРЅР°СЏ РѕС€РёР±РєР° РЅРѕСЂРјРёСЂСѓРµС‚СЃСЏ РЅР° atol + rtol*max(|old|,|new|).
    public static IntegrationResult Rk45(Rhs f, double t, double end, double[] initial, double atol, double rtol, double h) {
        double[] y = (double[])initial.Clone(); int accepted = 0, rejected = 0; var steps = new List<double>();
        while (t < end) {
            double dt = Math.Min(h, end - t); if (dt <= 1e-14 * Math.Max(1, Math.Abs(end))) break;
            var k1 = f(t, y);
            var k2 = f(t + dt/5, Combine(y, dt, (1.0/5, k1)));
            var k3 = f(t + 3*dt/10, Combine(y, dt, (3.0/40, k1), (9.0/40, k2)));
            var k4 = f(t + 4*dt/5, Combine(y, dt, (44.0/45, k1), (-56.0/15, k2), (32.0/9, k3)));
            var k5 = f(t + 8*dt/9, Combine(y, dt, (19372.0/6561, k1), (-25360.0/2187, k2), (64448.0/6561, k3), (-212.0/729, k4)));
            var k6 = f(t + dt, Combine(y, dt, (9017.0/3168, k1), (-355.0/33, k2), (46732.0/5247, k3), (49.0/176, k4), (-5103.0/18656, k5)));
            var high = Combine(y, dt, (35.0/384, k1), (500.0/1113, k3), (125.0/192, k4), (-2187.0/6784, k5), (11.0/84, k6));
            var k7 = f(t + dt, high);
            var low = Combine(y, dt, (5179.0/57600, k1), (7571.0/16695, k3), (393.0/640, k4), (-92097.0/339200, k5), (187.0/2100, k6), (1.0/40, k7));
            double err = 0;
            for (int i=0; i<y.Length; i++) err = Math.Max(err, Math.Abs(high[i]-low[i])/(atol+rtol*Math.Max(Math.Abs(y[i]),Math.Abs(high[i]))));
            if (!double.IsFinite(err)) throw new ArithmeticException("РќРµС‡РёСЃР»РѕРІР°СЏ РѕС€РёР±РєР° РёРЅС‚РµРіСЂРёСЂРѕРІР°РЅРёСЏ.");
            if (err <= 1) { t += dt; y = high; accepted++; steps.Add(dt); } else rejected++;
            h = dt * Math.Clamp(err == 0 ? 5 : 0.9 * Math.Pow(err, -0.2), 0.2, 5);
            if (h < 1e-14 * Math.Max(1, Math.Abs(t))) throw new ArithmeticException("РСЃС‡РµСЂРїР°РЅР° С‚РѕС‡РЅРѕСЃС‚СЊ Р°РґР°РїС‚РёРІРЅРѕРіРѕ С€Р°РіР°.");
        }
        return new(y, 7 * (accepted + rejected), accepted, rejected, steps);
    }
}

static class RootSolver {
    public static (double Root, int Iterations) SafeguardedNewton(Func<double,double> f, double lo, double hi, double tol, int limit) {
        double flo=f(lo), fhi=f(hi);
        if (!double.IsFinite(flo) || !double.IsFinite(fhi) || flo*fhi>0) throw new ArgumentException("РљРѕСЂРµРЅСЊ РґРѕР»Р¶РµРЅ Р±С‹С‚СЊ Р·Р°РєР»СЋС‡С‘РЅ РІ РёРЅС‚РµСЂРІР°Р».");
        double x=(lo+hi)/2;
        for (int i=1; i<=limit; i++) {
            double fx=f(x); if (Math.Abs(fx)<tol) return (x,i);
            if (Math.Sign(fx)==Math.Sign(flo)) { lo=x; flo=fx; } else { hi=x; fhi=fx; }
            double eps=1e-5*Math.Max(1,Math.Abs(x)); double d=(f(x+eps)-f(x-eps))/(2*eps);
            double next=x-fx/d;
            x=double.IsFinite(next) && next>lo && next<hi ? next : (lo+hi)/2;
        }
        throw new ArithmeticException("РњРµС‚РѕРґ СЃС‚СЂРµР»СЊР±С‹ РЅРµ СЃРѕС€С‘Р»СЃСЏ.");
    }
}
