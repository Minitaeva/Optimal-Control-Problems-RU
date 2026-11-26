// Эталонная реализация восхождения Годдарда (глава книги, разд. 2.3).
// Максимизация конечной высоты h(tf) с ограниченной тягой, непрямой метод
// стрельбы с тремя дугами.
//
// Порт ПРОВЕРЕННОГО Python-прототипа (goddard_proto.py), замороженного в SPEC.md:
// та же система стрельбы 6x6 z = (p_h0, p_v0, p_m0, t1, t2, tf), то же
// пошаговое интегрирование RK4 по дугам (steps_per_unit = 4000, шаг 2.5e-4,
// детерминированно), тот же метод Ньютона (центральные конечные разности
// eps = 1e-6, бэктрекинг <= 12 делений пополам с отсечением худших или
// не-конечных остатков, допуск 1e-10, максимум 60 итераций), те же защиты
// (показатель экспоненты ограничен 600 в сопротивлении и производных D;
// защита порядка дуг, возвращающая штрафные остатки; не-конечные состояния ->
// штраф; исключение Гаусса с частичным выбором ведущего элемента + защита от
// точно нулевого ведущего элемента). НЕ переформулировывать — портировать в точности.
//
// Дуги: [0,t1]  T = T_max (bang); [t1,t2] T = T_s(h,v,m) (особая дуга, управление
// по состоянию, замкнутая форма); [t2,tf] T = 0 (выбег от выгорания топлива
// m(t2)=m_f). Стыки: sigma(t1) = 0 И sigma_dot(t1) = 0 (касательные); t2
// определяется условием m(t2) = m_f. Костаты непрерывны; H === 0 на всей траектории.
//
// Инициализация без лесенки (ЗАМОРОЖЕНО): единственное детерминированное
// начальное приближение z0 = (-1.0, -0.2, 0.0, 0.03, 0.075, 0.19).
//
// Используется только BCL; весь вывод независим от локали (инвариантная культура).
// Детерминизм: никаких случайных величин; ансамбль использует Halton(2,3,5,7,11,13)
// с ручным вычислением радикальной обратной величины, а контрольная сумма
// накапливается в фиксированном порядке индексов, поэтому побайтово совпадает
// для любого числа потоков P.

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Text;
using System.Threading.Tasks;

internal static class Program
{
    // Константы задачи (SPEC, нормировка Bryson/COPS/CTFlows).
    private const double DC = 310.0; // коэффициент сопротивления D_c
    private const double K = 500.0;  // скорость убывания плотности воздуха k
    private const double C = 0.5;    // скорость истечения (c в m' = -T/c)
    private const double TMAX = 3.5; // максимальная тяга
    private const double MF = 0.6;   // заданная конечная масса (выгорание топлива)
    private const int SPU = 4000;  // шагов RK4 на единицу времени (шаг 2.5e-4, ЗАМОРОЖЕНО)

    private const int EnsembleM = 64;
    private static readonly CultureInfo Inv = CultureInfo.InvariantCulture;
    private static readonly int[] HaltonBases = { 2, 3, 5, 7, 11, 13 };

    // Виды дуг: bang (T_max), особая (T_s по состоянию), выбег (T = 0).
    private enum Arc { Bang, Sing, Coast }

    // Состояние x = (h, v, m) и костата p = (p_h, p_v, p_m).
    private struct S
    {
        public double H, V, M;
        public S(double h, double v, double m) { H = h; V = v; M = m; }
    }
    private struct L
    {
        public double Ph, Pv, Pm;
        public L(double a, double b, double c) { Ph = a; Pv = b; Pm = c; }
    }

    // ---------- Модель (формулы идентичны goddard_proto.py) ----------

    private static double Drag(double h, double v)
    {
        double e = Math.Exp(Math.Min(600.0, -K * (h - 1.0))); // защита от блужданий метода Ньютона ниже h = 1
        return DC * v * v * e;
    }

    private static double Grav(double h) => 1.0 / (h * h);

    // D_h, D_v, D_vv, D_hv, g'(h) -- безопасно при v = 0 (D ~ v^2).
    private static void DPhi(double h, double v,
                             out double Dh, out double Dv, out double Dvv,
                             out double Dhv, out double gp)
    {
        double e = Math.Exp(Math.Min(600.0, -K * (h - 1.0)));
        Dh = -K * DC * v * v * e;
        Dv = 2.0 * DC * v * e;
        Dvv = 2.0 * DC * e;
        Dhv = -2.0 * K * DC * v * e;
        gp = -2.0 / (h * h * h);
    }

    // Замкнутая форма особой тяги (SPEC). Использует r = exp(k(h-1))/D_c = v^2/D
    // (точно, безопасно при v = 0).
    private static double TSing(double h, double v, double m)
    {
        double D = Drag(h, v);
        double r = Math.Exp(K * (h - 1.0)) / DC;
        double B = 125.0 * m * v * v + 250.0 * m * v * v * v
                 + 0.5 * m / (h * h) + m * v / (h * h)
                 - 0.5 * m * m * r / (h * h * h);
        return D + B / (v * v + 2.0 * v + 0.5);
    }

    private static double Control(Arc arc, S x) =>
        arc == Arc.Bang ? TMAX : arc == Arc.Sing ? TSing(x.H, x.V, x.M) : 0.0;

    // Правая часть связанной системы «состояние/костата» для управления дуги u.
    private static void Rhs(S x, L p, double u, out S dx, out L dp)
    {
        double D = Drag(x.H, x.V);
        DPhi(x.H, x.V, out double Dh, out double Dv, out _, out _, out double gp);
        double g = Grav(x.H);
        dx = new S(x.V, (u - D) / x.M - g, -u / C);
        dp = new L(p.Pv * Dh / x.M + p.Pv * gp,
                   -p.Ph + p.Pv * Dv / x.M,
                   p.Pv * (u - D) / (x.M * x.M));
    }

    // Одна дуга пошагового RK4 (управление вычисляется на каждой стадии по состоянию).
    private static void Rk4Arc(ref S x, ref L p, double t0, double t1, Arc arc, int steps)
    {
        double dt = (t1 - t0) / steps;
        for (int i = 0; i < steps; i++)
        {
            double u1 = Control(arc, x);
            Rhs(x, p, u1, out S k1x, out L k1p);
            S x2 = new S(x.H + 0.5 * dt * k1x.H, x.V + 0.5 * dt * k1x.V, x.M + 0.5 * dt * k1x.M);
            L p2 = new L(p.Ph + 0.5 * dt * k1p.Ph, p.Pv + 0.5 * dt * k1p.Pv, p.Pm + 0.5 * dt * k1p.Pm);
            double u2 = Control(arc, x2);
            Rhs(x2, p2, u2, out S k2x, out L k2p);
            S x3 = new S(x.H + 0.5 * dt * k2x.H, x.V + 0.5 * dt * k2x.V, x.M + 0.5 * dt * k2x.M);
            L p3 = new L(p.Ph + 0.5 * dt * k2p.Ph, p.Pv + 0.5 * dt * k2p.Pv, p.Pm + 0.5 * dt * k2p.Pm);
            double u3 = Control(arc, x3);
            Rhs(x3, p3, u3, out S k3x, out L k3p);
            S x4 = new S(x.H + dt * k3x.H, x.V + dt * k3x.V, x.M + dt * k3x.M);
            L p4 = new L(p.Ph + dt * k3p.Ph, p.Pv + dt * k3p.Pv, p.Pm + dt * k3p.Pm);
            double u4 = Control(arc, x4);
            Rhs(x4, p4, u4, out S k4x, out L k4p);
            x = new S(x.H + dt / 6.0 * (k1x.H + 2.0 * k2x.H + 2.0 * k3x.H + k4x.H),
                      x.V + dt / 6.0 * (k1x.V + 2.0 * k2x.V + 2.0 * k3x.V + k4x.V),
                      x.M + dt / 6.0 * (k1x.M + 2.0 * k2x.M + 2.0 * k3x.M + k4x.M));
            p = new L(p.Ph + dt / 6.0 * (k1p.Ph + 2.0 * k2p.Ph + 2.0 * k3p.Ph + k4p.Ph),
                      p.Pv + dt / 6.0 * (k1p.Pv + 2.0 * k2p.Pv + 2.0 * k3p.Pv + k4p.Pv),
                      p.Pm + dt / 6.0 * (k1p.Pm + 2.0 * k2p.Pm + 2.0 * k3p.Pm + k4p.Pm));
        }
    }

    // Переключающая функция sigma = p_v/m - p_m/c (min J = -h(tf): p_h(tf) = -1, p_v(tf) = 0).
    private static double Sigma(S x, L p) => p.Pv / x.M - p.Pm / C;

    // Точная sigma_dot = -p_h/m + p_v*D_v/m^2 + p_v*D/(c*m^2).
    private static double SigmaDot(S x, L p)
    {
        DPhi(x.H, x.V, out _, out double Dv, out _, out _, out _);
        double D = Drag(x.H, x.V);
        return -p.Ph / x.M + p.Pv * Dv / (x.M * x.M) + p.Pv * D / (C * x.M * x.M);
    }

    // Гамильтониан H = p.h*v + p_v*((u-D)/m - g) - p_m*u/c (=== 0 в оптимуме).
    private static double Ham(S x, L p, double u)
    {
        double D = Drag(x.H, x.V);
        return p.Ph * x.V + p.Pv * ((u - D) / x.M - Grav(x.H)) - p.Pm * u / C;
    }

    // ---------- Остатки метода стрельбы (6 x 6, ЗАМОРОЖЕНО) ----------

    private static double[] Penalty(double[] z)
    {
        double big = 1e3 * (1.0 + (Math.Abs(z[0]) + Math.Abs(z[1]) + Math.Abs(z[2]) +
                                   Math.Abs(z[3]) + Math.Abs(z[4]) + Math.Abs(z[5])));
        return new double[] { big, big, big, big, big, big };
    }

    private static bool Finite(S x) =>
        !double.IsNaN(x.H) && !double.IsInfinity(x.H) &&
        !double.IsNaN(x.V) && !double.IsInfinity(x.V) &&
        !double.IsNaN(x.M) && !double.IsInfinity(x.M);

    // Полный вектор остатков R(z) с конечными состояниями/костатами трёх дуг.
    private static double[] Residual(double[] z,
                                     out S x1, out L p1, out S x2, out L p2, out S x3, out L p3)
    {
        double t1 = z[3], t2 = z[4], tf = z[5];
        x1 = default; p1 = default; x2 = default; p2 = default; x3 = default; p3 = default;
        // Защита порядка: дуги должны иметь положительную длину (у корня не срабатывает).
        if (!(1e-6 < t1 && t1 < t2 - 1e-6 && t2 < tf - 1e-6 && tf < 10.0))
            return Penalty(z);
        S x = new S(1.0, 0.0, 1.0);
        L p = new L(z[0], z[1], z[2]);
        Rk4Arc(ref x, ref p, 0.0, t1, Arc.Bang, Math.Max(1, (int)(t1 * SPU)));
        x1 = x; p1 = p;
        Rk4Arc(ref x, ref p, t1, t2, Arc.Sing, Math.Max(1, (int)((t2 - t1) * SPU)));
        x2 = x; p2 = p;
        Rk4Arc(ref x, ref p, t2, tf, Arc.Coast, Math.Max(1, (int)((tf - t2) * SPU)));
        x3 = x; p3 = p;
        if (!Finite(x1) || !Finite(x2) || !Finite(x3)) return Penalty(z);
        return new double[]
        {
            Sigma(x1, p1),   // R1: sigma(t1) = 0
            SigmaDot(x1, p1),// R2: sigma_dot(t1) = 0 (касательный стык)
            x2.M - MF,       // R3: t2 определяется выгоранием топлива m(t2) = m_f
            p3.Ph + 1.0,     // R4: p_h(tf) = -1
            p3.Pv,           // R5: p_v(tf) = 0 (апогей, из H(tf) = 0)
            x3.V             // R6: v(tf) = 0
        };
    }

    // ---------- Метод Ньютона (поток управления идентичен goddard_proto.py) ----------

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

    // Исключение Гаусса с частичным выбором ведущего элемента + защита от точно
    // нулевого ведущего (SPEC: вернуть неудачу, если ведущий == 0 в точности;
    // у допустимых дуг не срабатывает).
    private static double[]? SolveLinear(double[,] J, double[] b)
    {
        const int n = 6;
        double[,] A = new double[n, n + 1];
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++) A[i, j] = J[i, j];
            A[i, n] = b[i];
        }
        for (int col = 0; col < n; col++)
        {
            int piv = col;
            for (int r = col + 1; r < n; r++)
                if (Math.Abs(A[r, col]) > Math.Abs(A[piv, col])) piv = r; // при равенстве сохраняется первый максимум
            for (int j = col; j <= n; j++)
            { double tmp = A[col, j]; A[col, j] = A[piv, j]; A[piv, j] = tmp; }
            if (A[col, col] == 0.0) return null; // защита от нулевого ведущего
            for (int r = col + 1; r < n; r++)
            {
                double f = A[r, col] / A[col, col];
                for (int c2 = col; c2 <= n; c2++) A[r, c2] -= f * A[col, c2];
            }
        }
        double[] dz = new double[n];
        for (int r = n - 1; r >= 0; r--)
        {
            double s = A[r, n];
            for (int c2 = r + 1; c2 < n; c2++) s -= A[r, c2] * dz[c2];
            dz[r] = s / A[r, r];
        }
        return dz;
    }

    // Метод Ньютона: якобиан центральных разностей (eps = 1e-6), исключение
    // Гаусса для поправки, бэктрекинг (делим пополам, пока норма остатков не
    // убывает, максимум 12 делений; худшее или не-конечное пробное значение
    // отсекается тем же сравнением норм), остановка при ||R||_inf < 1e-10,
    // максимум 60 итераций.
    private static bool Newton(double[] z0, out double[] zOut, out int iters)
    {
        const double eps = 1e-6;
        double[] z = (double[])z0.Clone();
        double[] R = Residual(z, out _, out _, out _, out _, out _, out _);
        int n = 0;
        while (NormInf(R) > 1e-10 && n < 60)
        {
            n++;
            double[,] J = new double[6, 6];
            for (int j = 0; j < 6; j++)
            {
                double[] zp = (double[])z.Clone(); zp[j] += eps;
                double[] zm = (double[])z.Clone(); zm[j] -= eps;
                double[] Rp = Residual(zp, out _, out _, out _, out _, out _, out _);
                double[] Rm = Residual(zm, out _, out _, out _, out _, out _, out _);
                for (int i = 0; i < 6; i++) J[i, j] = (Rp[i] - Rm[i]) / (2.0 * eps);
            }
            double[]? dz = SolveLinear(J, Neg(R));
            if (dz == null) { zOut = z; iters = n; return false; }
            double a = 1.0;
            double[] zn = z;
            double[] Rn = R;
            for (int bt = 0; bt < 12; bt++)
            {
                zn = new double[6];
                for (int i = 0; i < 6; i++) zn[i] = z[i] + a * dz[i];
                Rn = Residual(zn, out _, out _, out _, out _, out _, out _);
                if (NormInf(Rn) < NormInf(R)) break;
                a *= 0.5;
            }
            z = zn; R = Rn;
        }
        zOut = z; iters = n;
        return NormInf(R) < 1e-10;
    }

    // ---------- Диагностика: плотное повторное интегрирование (та же семантика,
    // что в Python diag.py: пошаговый сэмплинг по дугам в началах интервалов, один
    // шаг RK4 на интервал; N1/N2/N3 = 2000/8000/6000) ----------

    private static void DiagArc(ref S x, ref L p, double a, double b, Arc arc, int n,
                                ref double maxH, ref double maxSig)
    {
        double dt = (b - a) / n;
        for (int i = 0; i < n; i++)
        {
            double u = Control(arc, x);
            double hv = Ham(x, p, u);
            double sg = Sigma(x, p);
            maxH = Math.Max(maxH, Math.Abs(hv));
            maxSig = Math.Max(maxSig, Math.Abs(sg));
            Rk4Arc(ref x, ref p, a + i * dt, a + (i + 1) * dt, arc, 1);
        }
    }

    private static void Diagnostics(double[] z, out double[] maxHPerArc,
                                    out double maxSigBang, out double maxSigSing, out double maxSigCoast)
    {
        double t1 = z[3], t2 = z[4], tf = z[5];
        maxHPerArc = new double[3];
        maxSigBang = maxSigSing = maxSigCoast = 0.0;
        S x = new S(1.0, 0.0, 1.0);
        L p = new L(z[0], z[1], z[2]);
        DiagArc(ref x, ref p, 0.0, t1, Arc.Bang, 2000, ref maxHPerArc[0], ref maxSigBang);
        DiagArc(ref x, ref p, t1, t2, Arc.Sing, 8000, ref maxHPerArc[1], ref maxSigSing);
        DiagArc(ref x, ref p, t2, tf, Arc.Coast, 6000, ref maxHPerArc[2], ref maxSigCoast);
    }

    // ---------- Наивные сравнительные траектории (числа для книги, ЗАМОРОЖЕНО) ----------

    // Выбег из заданного состояния до v = 0 (бисекция по длительности выбега,
    // 80 итераций -- идентично протоколу freeze.py).
    private static double CoastToApogee(S x0)
    {
        double lo = 0.0, hi = 0.2;
        for (int i = 0; i < 80; i++)
        {
            double mid = 0.5 * (lo + hi);
            S xc = x0;
            L pc = new L(0.0, 0.0, 0.0);
            Rk4Arc(ref xc, ref pc, 0.0, mid, Arc.Coast, Math.Max(1, (int)(mid * SPU)));
            if (xc.V > 0.0) lo = mid; else hi = mid;
        }
        double tau = 0.5 * (lo + hi);
        S xf = x0;
        L pf = new L(0.0, 0.0, 0.0);
        Rk4Arc(ref xf, ref pf, 0.0, tau, Arc.Coast, Math.Max(1, (int)(tau * SPU)));
        return xf.H;
    }

    // Демо «неправильного переключения»: детектор знака срабатывает на
    // касательном касании t1 и начинает выбег от него (0.23543 единицы топлива
    // остаются невостребованными); потери относительно оптимума.
    private static double NaiveWrongSwitch(double t1, double hStar)
    {
        S x = new S(1.0, 0.0, 1.0);
        L p = new L(0.0, 0.0, 0.0);
        Rk4Arc(ref x, ref p, 0.0, t1, Arc.Bang, (int)(t1 * SPU));
        return hStar - CoastToApogee(x);
    }

    // Демо «bang-выбег»: полная тяга до выгорания топлива (m = m_f), затем
    // выбег; полностью пропускает особую дугу; потери относительно оптимума.
    private static double NaiveBangCoast(double hStar)
    {
        double t2s = C * (1.0 - MF) / TMAX; // = 0.05714285714285714, m(t2s) = m_f в точности
        S x = new S(1.0, 0.0, 1.0);
        L p = new L(0.0, 0.0, 0.0);
        Rk4Arc(ref x, ref p, 0.0, t2s, Arc.Bang, (int)(t2s * SPU));
        return hStar - CoastToApogee(x);
    }

    // ---------- Ансамбль + контрольная сумма (SPEC; зеркалирует протокол разд. 2.2) ----------

    // Радикальная обратная величина Халтона (детерминированно).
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

    // Решить все элементы ансамбля с параллелизмом P. Элемент i стартует из
    // z* + 1e-3*(halton(i,j) - 0.5), j = 1..6 (основания 2,3,5,7,11,13); если
    // метод Ньютона не достигает 1e-10, повторить из точного сошедшегося корня
    // (детерминированный запасной вариант). Контрольная сумма — сумма
    // t1+t2+tf+h(tf) по элементам, накапливается в фиксированном порядке
    // индексов, поэтому побайтово совпадает для любого P.
    private static double RunEnsemble(int p, double[] zStar)
    {
        double[] parts = new double[EnsembleM];
        bool[] ok = new bool[EnsembleM];
        var opts = new ParallelOptions { MaxDegreeOfParallelism = p };
        Parallel.For(0, EnsembleM, opts, i =>
        {
            int idx = i + 1;
            double[] z0 = new double[6];
            for (int j = 0; j < 6; j++)
                z0[j] = zStar[j] + 1e-3 * (Halton(idx, HaltonBases[j]) - 0.5);
            bool conv = Newton(z0, out double[] z, out _);
            if (!conv) conv = Newton(zStar, out z, out _); // детерминированный запасной вариант
            if (!conv) { ok[i] = false; return; }
            Residual(z, out _, out _, out _, out _, out S x3, out _);
            parts[i] = z[3] + z[4] + z[5] + x3.H;
            ok[i] = true;
        });
        double checksum = 0.0;
        for (int i = 0; i < EnsembleM; i++)
        {
            if (!ok[i]) throw new InvalidOperationException("элемент ансамбля не сошёлся");
            checksum += parts[i];
        }
        return checksum;
    }

    // ---------- Выходные файлы ----------

    // trajectory.csv: заголовок t,h,v,m,T,sigma; 2001 строка на равномерной сетке
    // над [0, tf] (i = 0..2000). Каждый сэмпл продвигается от начала своей дуги
    // тем же фиксированным шагом RK4 1/SPU (последний дробный шаг укорочен).
    // Числа double записываются в инвариантной культуре кратчайшей обратимой
    // записью.
    private static void WriteTrajectory(string path, double[] z)
    {
        double t1 = z[3], t2 = z[4], tf = z[5];
        const int n = 2000;
        // Начальные состояния дуг (каноническое интегрирование дуг, SPU шагов на единицу).
        S xs0 = new S(1.0, 0.0, 1.0);
        L ps0 = new L(z[0], z[1], z[2]);
        S xs1 = xs0;
        L ps1 = ps0;
        Rk4Arc(ref xs1, ref ps1, 0.0, t1, Arc.Bang, Math.Max(1, (int)(t1 * SPU)));
        S xs2 = xs1;
        L ps2 = ps1;
        Rk4Arc(ref xs2, ref ps2, t1, t2, Arc.Sing, Math.Max(1, (int)((t2 - t1) * SPU)));
        var sb = new StringBuilder(1 << 18);
        sb.Append("t,h,v,m,T,sigma\n");
        for (int i = 0; i <= n; i++)
        {
            double t = tf * i / n;
            Arc arc; double a; S x; L p;
            if (t < t1) { arc = Arc.Bang; a = 0.0; x = xs0; p = ps0; }
            else if (t < t2) { arc = Arc.Sing; a = t1; x = xs1; p = ps1; }
            else { arc = Arc.Coast; a = t2; x = xs2; p = ps2; }
            double span = t - a;
            int full = (int)(span * SPU);
            for (int s = 0; s < full; s++)
            {
                double tEnd = 1.0 / SPU; // один фиксированный шаг
                Rk4Arc(ref x, ref p, 0.0, tEnd, arc, 1);
            }
            double rem = span - full * (1.0 / SPU);
            if (rem > 1e-18) Rk4Arc(ref x, ref p, 0.0, rem, arc, 1);
            double u = Control(arc, x);
            sb.Append(t.ToString(Inv)).Append(',')
              .Append(x.H.ToString(Inv)).Append(',')
              .Append(x.V.ToString(Inv)).Append(',')
              .Append(x.M.ToString(Inv)).Append(',')
              .Append(u.ToString(Inv)).Append(',')
              .Append(Sigma(x, p).ToString(Inv)).Append('\n');
        }
        File.WriteAllText(path, sb.ToString());
    }

    // summary.json (ключи по SPEC).
    private static void WriteSummary(string path, double hStar, double[] z,
                                     double vBurn, double tsEntry, double tsExit,
                                     double maxH, double maxSigBang, double maxSigSing,
                                     double maxSigCoast, double checksum, double[] medianSec)
    {
        var sb = new StringBuilder();
        sb.Append("{\n");
        sb.Append("  \"h_star\": ").Append(hStar.ToString(Inv)).Append(",\n");
        sb.Append("  \"t1\": ").Append(z[3].ToString(Inv)).Append(",\n");
        sb.Append("  \"t2\": ").Append(z[4].ToString(Inv)).Append(",\n");
        sb.Append("  \"tf\": ").Append(z[5].ToString(Inv)).Append(",\n");
        sb.Append("  \"p0\": [").Append(z[0].ToString(Inv)).Append(", ")
                              .Append(z[1].ToString(Inv)).Append(", ")
                              .Append(z[2].ToString(Inv)).Append("],\n");
        sb.Append("  \"v_burnout\": ").Append(vBurn.ToString(Inv)).Append(",\n");
        sb.Append("  \"Ts_entry\": ").Append(tsEntry.ToString(Inv)).Append(",\n");
        sb.Append("  \"Ts_exit\": ").Append(tsExit.ToString(Inv)).Append(",\n");
        sb.Append("  \"max_H\": ").Append(maxH.ToString(Inv)).Append(",\n");
        sb.Append("  \"max_sigma_bang\": ").Append(maxSigBang.ToString(Inv)).Append(",\n");
        sb.Append("  \"max_sigma_sing\": ").Append(maxSigSing.ToString(Inv)).Append(",\n");
        sb.Append("  \"max_sigma_coast\": ").Append(maxSigCoast.ToString(Inv)).Append(",\n");
        sb.Append("  \"checksum\": ").Append(checksum.ToString(Inv)).Append(",\n");
        sb.Append("  \"speedup\": {\n");
        int[] ps = { 1, 2, 4, 8 };
        for (int pi = 0; pi < ps.Length; pi++)
        {
            sb.Append("    \"").Append(ps[pi]).Append("\": ").Append(medianSec[pi].ToString(Inv));
            sb.Append(pi < ps.Length - 1 ? ",\n" : "\n");
        }
        sb.Append("  }\n");
        sb.Append("}\n");
        File.WriteAllText(path, sb.ToString());
    }

    // ---------- Основной конвейер ----------

    // ---------------- параллельный ансамблевый бенчмарк (speedup_23_csharp.csv) ----------------
    // Запускает замороженный ансамбль sec2_3 (RunEnsemble выше) при числах
    // воркеров из командной строки и пишет одну CSV-строку на каждое число в
    // <section>/results/speedup_23_csharp.csv.  Точное z* детерминированно
    // решается заново из того же ЗАМОРОЖЕННОГО старта, что и в Main.
    // Протокол (замороженный, как в Main): нетаймированный референсный
    // проход при одном воркере служит источником контрольной суммы; затем
    // для каждого числа воркеров один нетаймированный разогревочный проход
    // и три таймированных повторения с проверкой побитовой идентичности
    // контрольной суммы референсу; медиана = средний из 3 замеров.  Числа
    // воркеров — произвольные положительные целые (несколько можно перебрать
    // за один запуск); столбец speedup пересчитывается относительно
    // сохранённой медианы workers = 1, поэтому сначала запустите
    // workers = 1.  Путь main без аргументов не изменён.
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
        string csv = Path.Combine(dir.Parent.FullName, "results", "speedup_23_csharp.csv");

        // 1) базовое решение 6x6 из ЗАМОРОЖЕННОГО детерминированного старта (как в Main)
        double[] z0 = { -1.0, -0.2, 0.0, 0.03, 0.075, 0.19 };
        if (!Newton(z0, out double[] z, out _))
            throw new InvalidOperationException("Ньютон базовой задачи не сошёлся");
        // нетаймированный референсный проход: источник контрольной суммы (замороженный протокол)
        double refr = RunEnsemble(1, z);
        Console.WriteLine("контрольная сумма ref = " + refr.ToString("F11", Inv));

        foreach (int w in ps)
        {
            RunEnsemble(w, z);                         // нетаймированный разогревочный проход (замороженный протокол)
            var times = new List<double>();
            for (int rep = 0; rep < 3; rep++)
            {
                var sw = Stopwatch.StartNew();
                double cks = RunEnsemble(w, z);
                sw.Stop();
                times.Add(sw.Elapsed.TotalSeconds);
                if (cks != refr)
                    throw new InvalidOperationException("контрольная сумма не побитово идентична по числам воркеров");
            }
            times.Sort();
            Console.WriteLine(string.Format(Inv, "workers={0} контрольная сумма={1:F11} секунды={2}", w, refr,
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

        // 1) Базовое решение 6x6 из ЗАМОРОЖЕННОГО детерминированного старта (без лесенки).
        double[] z0 = { -1.0, -0.2, 0.0, 0.03, 0.075, 0.19 };
        if (!Newton(z0, out double[] z, out int baseIters))
            throw new InvalidOperationException("базовый метод Ньютона не сошёлся");
        double[] baseR = Residual(z, out S x1, out L p1, out S x2, out L p2, out S x3, out L p3);
        if (NormInf(baseR) >= 1e-10)
            throw new InvalidOperationException("базовые остатки выше допуска");
        double hStar = x3.H, t1 = z[3], t2 = z[4], tf = z[5];
        double vBurn = x2.V;
        double tsEntry = TSing(x1.H, x1.V, x1.M);
        double tsExit = TSing(x2.H, x2.V, x2.M);

        // 2) Диагностика: плотное повторное интегрирование, max|H| и max|sigma| по дугам.
        Diagnostics(z, out double[] maxHPerArc, out double maxSigBang, out double maxSigSing, out double maxSigCoast);
        double maxH = Math.Max(maxHPerArc[0], Math.Max(maxHPerArc[1], maxHPerArc[2]));

        // 3) Наивные сравнительные траектории (числа для книги).
        double lossWrong = NaiveWrongSwitch(t1, hStar);
        double lossBC = NaiveBangCoast(hStar);

        // Проверка замороженных значений (критерии приёмки SPEC; 12-я цифра может
        // отличаться на +-1 только из-за различий ulp в libm).
        if (Math.Abs(hStar - 1.012836918319) > 1e-9) throw new InvalidOperationException("h* отклоняется от замороженного значения");
        if (Math.Abs(t1 - 0.023509684043) > 1e-9) throw new InvalidOperationException("t1 отклоняется от замороженного значения");
        if (Math.Abs(t2 - 0.072670743441) > 1e-9) throw new InvalidOperationException("t2 отклоняется от замороженного значения");
        if (Math.Abs(tf - 0.198856262104) > 1e-9) throw new InvalidOperationException("tf отклоняется от замороженного значения");
        if (!(maxH < 1e-9)) throw new InvalidOperationException("max|H| слишком велик");
        if (!(maxSigSing < 1e-9)) throw new InvalidOperationException("max|sigma| на особой дуге слишком велик");
        if (!(maxSigCoast > 0.0)) throw new InvalidOperationException("sigma должна быть положительной на дуге выбега");

        // 4) Метки stdout по SPEC (точные форматы).
        Console.WriteLine("T_star       = " + hStar.ToString("F12", Inv));
        Console.WriteLine("t1           = " + t1.ToString("F12", Inv));
        Console.WriteLine("t2           = " + t2.ToString("F12", Inv));
        Console.WriteLine("tf           = " + tf.ToString("F12", Inv));
        Console.WriteLine("v_burnout    = " + vBurn.ToString("F12", Inv));
        Console.WriteLine("Ts_entry     = " + tsEntry.ToString("F12", Inv));
        Console.WriteLine("Ts_exit      = " + tsExit.ToString("F12", Inv));
        Console.WriteLine("max_H        = " + maxH.ToString("0.000e+00", Inv));
        Console.WriteLine("max_sigma_bang  = " + maxSigBang.ToString("0.000e+00", Inv));
        Console.WriteLine("max_sigma_sing  = " + maxSigSing.ToString("0.000e+00", Inv));
        Console.WriteLine("max_sigma_coast = " + maxSigCoast.ToString("0.000e+00", Inv));

        // 5) Параллельный ансамбль + протокол замеров: P из {1, 2, 4, 8}, разогрев +
        // 3 повторения, медианное время; контрольная сумма побайтово совпадает для всех P.
        int[] ps = { 1, 2, 4, 8 };
        double[] medianSec = new double[ps.Length];
        double checksum0 = double.NaN;
        for (int pi = 0; pi < ps.Length; pi++)
        {
            RunEnsemble(ps[pi], z);                 // разогрев (и первая контрольная сумма)
            double[] reps = new double[3];
            for (int rep = 0; rep < 3; rep++)
            {
                var sw = Stopwatch.StartNew();
                double cks = RunEnsemble(ps[pi], z);
                sw.Stop();
                reps[rep] = sw.Elapsed.TotalSeconds;
                if (double.IsNaN(checksum0)) checksum0 = cks;
                else if (cks != checksum0)
                    throw new InvalidOperationException("контрольная сумма не совпадает побайтово для разных P");
            }
            Array.Sort(reps);
            medianSec[pi] = reps[1];
        }
        double checksum = checksum0;

        Console.WriteLine("checksum     = " + checksum.ToString("F11", Inv));
        Console.WriteLine("naive_wrong_switch_loss = " + lossWrong.ToString("0.000000e+00", Inv));
        Console.WriteLine("naive_bangcoast_loss    = " + lossBC.ToString("0.000000e+00", Inv));
        for (int pi = 0; pi < ps.Length; pi++)
        {
            double speedup = medianSec[0] / medianSec[pi];
            Console.WriteLine(string.Format(Inv, "P={0}  t={1:F3}s  speedup={2:F2}x",
                                            ps[pi], medianSec[pi], speedup));
        }

        // 6) Выходные файлы (рядом с проектом, т.е. в текущем каталоге).
        WriteTrajectory(Path.Combine(Directory.GetCurrentDirectory(), "trajectory.csv"), z);
        WriteSummary(Path.Combine(Directory.GetCurrentDirectory(), "summary.json"), hStar, z,
                      vBurn, tsEntry, tsExit, maxH, maxSigBang, maxSigSing, maxSigCoast,
                      checksum, medianSec);
        return 0;
    }
}
