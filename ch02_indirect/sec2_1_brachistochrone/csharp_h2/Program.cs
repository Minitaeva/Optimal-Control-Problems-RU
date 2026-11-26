// Р­С‚Р°Р»РѕРЅРЅР°СЏ СЂРµР°Р»РёР·Р°С†РёСЏ Р·Р°РґР°С‡Рё Рѕ Р±СЂР°С…РёСЃС‚РѕС…СЂРѕРЅРµ (РіР»Р°РІР° РєРЅРёРіРё, СЂР°Р·Рґ. 2.1).
// РќРµРїСЂСЏРјРѕР№ РјРµС‚РѕРґ: РїСЂРёСЃС‚СЂРµР»РєР° С†РёРєР»РѕРёРґС‹ СЃ Р·Р°С‰РёС‰С‘РЅРЅС‹Рј РјРµС‚РѕРґРѕРј РќСЊСЋС‚РѕРЅР°,
// РЅРµР·Р°РІРёСЃРёРјР°СЏ РїСЂРѕРІРµСЂРєР° РєРІР°РґСЂР°С‚СѓСЂРѕР№ РЎРёРјРїСЃРѕРЅР°, Р°РЅР°Р»РёС‚РёС‡РµСЃРєРёР№ РѕСЂРёРµРЅС‚РёСЂ РґР»СЏ
// РїСЂСЏРјРѕР№ С…РѕСЂРґС‹, РјРёРЅРёРјРёР·Р°С†РёСЏ РѕРґРЅРѕРїР°СЂР°РјРµС‚СЂРёС‡РµСЃРєРѕРіРѕ РїСЂРѕР±РЅРѕРіРѕ СЃРµРјРµР№СЃС‚РІР° РјРµС‚РѕРґРѕРј
// Р·РѕР»РѕС‚РѕРіРѕ СЃРµС‡РµРЅРёСЏ Рё РґРµС‚РµСЂРјРёРЅРёСЂРѕРІР°РЅРЅС‹Р№ РїР°СЂР°Р»Р»РµР»СЊРЅС‹Р№ Р°РЅСЃР°РјР±Р»СЊ РҐР°Р»С‚РѕРЅР°(2,3)
// (M = 256) СЃ РїСЂРѕС‚РѕРєРѕР»РѕРј Р·Р°РјРµСЂР° РІСЂРµРјРµРЅРё Рё СѓСЃРєРѕСЂРµРЅРёСЏ.
// РСЃРїРѕР»СЊР·СѓРµС‚СЃСЏ С‚РѕР»СЊРєРѕ BCL; РІРµСЃСЊ РІС‹РІРѕРґ РЅРµ Р·Р°РІРёСЃРёС‚ РѕС‚ Р»РѕРєР°Р»Рё (РёРЅРІР°СЂРёР°РЅС‚РЅР°СЏ РєСѓР»СЊС‚СѓСЂР°).
// Р”РµС‚РµСЂРјРёРЅРёСЂРѕРІР°РЅРЅРѕСЃС‚СЊ: РЅРёРєР°РєРёС… СЃР»СѓС‡Р°Р№РЅС‹С… С‡РёСЃРµР»; Р°РЅСЃР°РјР±Р»СЊ РёСЃРїРѕР»СЊР·СѓРµС‚
// РїРѕСЃР»РµРґРѕРІР°С‚РµР»СЊРЅРѕСЃС‚Рё РҐР°Р»С‚РѕРЅР° СЃ СЂСѓС‡РЅС‹Рј СЂР°РґРёРєР°Р»СЊРЅС‹Рј РѕР±СЂР°С‰РµРЅРёРµРј, Р° РєРѕРЅС‚СЂРѕР»СЊРЅР°СЏ
// СЃСѓРјРјР° РЅР°РєР°РїР»РёРІР°РµС‚СЃСЏ РІ С„РёРєСЃРёСЂРѕРІР°РЅРЅРѕРј РїРѕСЂСЏРґРєРµ РёРЅРґРµРєСЃРѕРІ, РїРѕСЌС‚РѕРјСѓ РѕРЅР°
// РїРѕР±РёС‚РѕРІРѕ РёРґРµРЅС‚РёС‡РЅР° РґР»СЏ Р»СЋР±РѕРіРѕ С‡РёСЃР»Р° РїРѕС‚РѕРєРѕРІ P.

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Threading.Tasks;

internal static class Program
{
    // РљРѕРЅСЃС‚Р°РЅС‚С‹ Р·Р°РґР°С‡Рё (SPEC).
    private const double X1 = 1.0;   // РіРѕСЂРёР·РѕРЅС‚Р°Р»СЊРЅРѕРµ СЂР°СЃСЃС‚РѕСЏРЅРёРµ  [Рј]
    private const double Y1 = 0.5;   // РІРµСЂС‚РёРєР°Р»СЊРЅРѕРµ РїР°РґРµРЅРёРµ       [Рј] (РІРЅРёР· РїРѕР»РѕР¶РёС‚РµР»СЊРЅРѕ)
    private const double G = 9.81;   // СѓСЃРєРѕСЂРµРЅРёРµ СЃРІРѕР±РѕРґРЅРѕРіРѕ РїР°РґРµРЅРёСЏ [Рј/СЃ^2]

    private const int EnsembleM = 256;
    private static readonly CultureInfo Inv = CultureInfo.InvariantCulture;

    // РџСЂРёРІРµРґС‘РЅРЅР°СЏ РєСЂР°РµРІР°СЏ Р·Р°РґР°С‡Р°: F(tau) = (tau - sin tau) - r (1 - cos tau).
    private static double F(double tau, double r)
        => (tau - Math.Sin(tau)) - r * (1.0 - Math.Cos(tau));

    // dF/dtau = (1 - cos tau) - r sin tau.
    private static double Fprime(double tau, double r)
        => (1.0 - Math.Cos(tau)) - r * Math.Sin(tau);

    // Р РµР·СѓР»СЊС‚Р°С‚ РїРѕР»РЅРѕРіРѕ СЂРµС€РµРЅРёСЏ РѕРґРЅРѕРіРѕ СЌР»РµРјРµРЅС‚Р° (Р±Р°Р·РѕРІР°СЏ Р·Р°РґР°С‡Р° РёР»Рё СЌР»РµРјРµРЅС‚ Р°РЅСЃР°РјР±Р»СЏ).
    private readonly struct SolveResult
    {
        public readonly double Tau, A, TStar, Alpha, TAlpha;
        public readonly int NewtonIters;
        public SolveResult(double tau, double a, double tStar, double alpha, double tAlpha, int iters)
        { Tau = tau; A = a; TStar = tStar; Alpha = alpha; TAlpha = tAlpha; NewtonIters = iters; }
    }

    // Р—Р°С‰РёС‰С‘РЅРЅС‹Р№ РјРµС‚РѕРґ РќСЊСЋС‚РѕРЅР° РґР»СЏ tau_f РЅР° РѕС‚СЂРµР·РєРµ [pi, 2*pi - 0.1]:
    // С€Р°Рі РќСЊСЋС‚РѕРЅР°, РїСЂРё СѓС…РѕРґРµ Р·Р° РїСЂРµРґРµР»С‹ РѕС‚СЂРµР·РєР° вЂ” С€Р°Рі Р±РёСЃРµРєС†РёРё.
    // РћСЃС‚Р°РЅРѕРІРєР° РїСЂРё |F| < 1e-13 РёР»Рё |dtau| < 1e-14 (РјР°РєСЃРёРјСѓРј 100 РёС‚РµСЂР°С†РёР№).
    private static SolveResult SolveMember(double x1, double y1, bool recordHistory, double[]? tauHist, double[]? fHist)
    {
        double r = x1 / y1;
        double lo = Math.PI;
        double hi = 2.0 * Math.PI - 0.1;

        // РџСЂРѕРІРµСЂРєР° РѕС‚СЂРµР·РєР° (SPEC С‚СЂРµР±СѓРµС‚ F(lo) < 0, F(hi) > 0).
        double flo = F(lo, r);
        double fhi = F(hi, r);
        if (!(flo < 0.0)) throw new InvalidOperationException("РїСЂРѕРІРµСЂРєР° РѕС‚СЂРµР·РєР° РЅРµ РїСЂРѕР№РґРµРЅР°: F(lo) >= 0");
        if (!(fhi > 0.0)) throw new InvalidOperationException("РїСЂРѕРІРµСЂРєР° РѕС‚СЂРµР·РєР° РЅРµ РїСЂРѕР№РґРµРЅР°: F(hi) <= 0");

        double tau = lo;            // РЅР°С‡Р°Р»СЊРЅРѕРµ РїСЂРёР±Р»РёР¶РµРЅРёРµ tau0 = pi
        double blo = lo, bhi = hi;  // РїРѕРґРґРµСЂР¶РёРІР°РµРјС‹Р№ РѕС‚СЂРµР·РѕРє СЃ РїРµСЂРµРјРµРЅРѕР№ Р·РЅР°РєР°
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
            // Р—Р°С‰РёС‚Р°: РїСЂРё РІС‹С…РѕРґРµ Р·Р° РїСЂРµРґРµР»С‹ РѕС‚СЂРµР·РєР° вЂ” С€Р°Рі Р±РёСЃРµРєС†РёРё
            // (С‚Р°РєР¶Рµ Р·Р°С‰РёС‰Р°РµС‚ РѕС‚ РЅРµ-РєРѕРЅРµС‡РЅРѕРіРѕ С€Р°РіР° РќСЊСЋС‚РѕРЅР°).
            if (double.IsNaN(tNew) || tNew <= blo || tNew >= bhi)
                tNew = 0.5 * (blo + bhi);

            double fNew = F(tNew, r);
            // РџРѕРґРґРµСЂР¶Р°РЅРёРµ РѕС‚СЂРµР·РєР° (F СЃС‚СЂРѕРіРѕ РІРѕР·СЂР°СЃС‚Р°РµС‚ РЅР° [pi, 2*pi)).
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

        // РњРёРЅРёРјРёР·Р°С†РёСЏ РІСЂРµРјРµРЅРё РїСЂРѕР±РЅРѕРіРѕ СЃРµРјРµР№СЃС‚РІР° РјРµС‚РѕРґРѕРј Р·РѕР»РѕС‚РѕРіРѕ СЃРµС‡РµРЅРёСЏ РїРѕ alpha РЅР° [0.3, 3.0].
        double alpha = GoldenSection(x1, y1, out double tAlpha);

        return new SolveResult(tau, a, tStar, alpha, tAlpha, iters);
    }

    // Р’СЂРµРјСЏ РїСЂРѕР±РЅРѕР№ РєСЂРёРІРѕР№ y = y1 (x/x1)^alpha РєРІР°РґСЂР°С‚СѓСЂРѕР№ РЎРёРјРїСЃРѕРЅР°
    // РїРѕ phi РІ [0, pi/2] СЃ РїРѕРґСЃС‚Р°РЅРѕРІРєРѕР№ x = x1 sin^2(phi) Рё
    // dx = 2 x1 sin(phi) cos(phi) dphi (SPEC), 400 РїР°РЅРµР»РµР№.
    //
    // РЈС‡РµР±РЅС‹Р№ РјРѕРјРµРЅС‚ Рѕ РіСЂР°РЅРёС‡РЅРѕР№ С‚РѕС‡РєРµ (СЃ РїРѕРїСЂР°РІРєРѕР№ РЅР° РЅРµРІРµСЂРЅРѕРµ СѓС‚РІРµСЂР¶РґРµРЅРёРµ SPEC):
    // РїСЂРµРѕР±СЂР°Р·РѕРІР°РЅРЅС‹Р№ РїРѕРґС‹РЅС‚РµРіСЂР°Р»СЊРЅС‹Р№ РІС‹СЂР°Р¶РµРЅРёРµ РќР• РѕРіСЂР°РЅРёС‡РµРЅРѕ РїСЂРё phi = 0, РєСЂРѕРјРµ
    // СЃР»СѓС‡Р°СЏ alpha = 1. РћР±РѕР·РЅР°С‡РёРІ B = (alpha*y1/x1)^2 Рё s = sin(phi), РѕРЅРѕ СЂР°РІРЅРѕ
    //   f(phi) = 2 x1 cos(phi)/sqrt(2 g y1) * s^(1-alpha) * sqrt(1 + B s^(4 alpha-4))
    // С‚Р°Рє С‡С‚Рѕ f ~ C phi^(alpha-1) СЃ C = 2 alpha y1/sqrt(2 g y1) РїСЂРё alpha < 1 Рё
    // f ~ D phi^(1-alpha) СЃ D = 2 x1/sqrt(2 g y1) РїСЂРё 1 < alpha < 2.
    // РћСЃРѕР±РµРЅРЅРѕСЃС‚СЊ РёРЅС‚РµРіСЂРёСЂСѓРµРјР°, РїРѕСЌС‚РѕРјСѓ РїРµСЂРІР°СЏ РїР°РЅРµР»СЊ [0, 2h] РёРЅС‚РµРіСЂРёСЂСѓРµС‚СЃСЏ
    // Р°РЅР°Р»РёС‚РёС‡РµСЃРєРё РїРѕ РіР»Р°РІРЅРѕРјСѓ С‡Р»РµРЅСѓ, Р° РЎРёРјРїСЃРѕРЅ СЂР°Р±РѕС‚Р°РµС‚ РЅР° [2h, pi/2].
    // РџСЂРё alpha = 1 РїРѕРґС‹РЅС‚РµРіСЂР°Р»СЊРЅРѕРµ РІС‹СЂР°Р¶РµРЅРёРµ РіР»Р°РґРєРѕРµ, Рё РµРіРѕ Р·РЅР°С‡РµРЅРёРµ РїСЂРё
    // phi = 0 СЂР°РІРЅРѕ С‚РѕС‡РЅРѕРјСѓ РїСЂРµРґРµР»Сѓ. РџСЂРё alpha >= 2 РІСЂРµРјСЏ СЂР°СЃС…РѕРґРёС‚СЃСЏ
    // (Р»РѕРіР°СЂРёС„РјРёС‡РµСЃРєРё РїСЂРё alpha = 2); СЃС‹СЂРѕРµ Р·РЅР°С‡РµРЅРёРµ РєРІР°РґСЂР°С‚СѓСЂС‹ СЃРѕС…СЂР°РЅСЏРµС‚СЃСЏ
    // РєР°Рє Р±РѕР»СЊС€РѕРµ РєРѕРЅРµС‡РЅРѕРµ Р·РЅР°С‡РµРЅРёРµ С‚РѕР»СЊРєРѕ РґР»СЏ СЃРµС‚РєРё РЅР° СЂРёСЃСѓРЅРєРµ.
    private static double TrialCurveTime(double alpha, double x1, double y1)
    {
        const int panels = 400;          // 400 РїР°РЅРµР»РµР№, 401 С‚РѕС‡РєР° (SPEC)
        double h = (Math.PI / 2.0) / panels;
        double correction = 0.0;
        double f0 = 0.0;
        int start;
        if (alpha < 1.0)
        {
            double c = 2.0 * alpha * y1 / Math.Sqrt(2.0 * G * y1);
            correction = c * Math.Pow(2.0 * h, alpha) / alpha; // РёРЅС‚РµРіСЂР°Р» C phi^(alpha-1) РїРѕ [0, 2h]
            start = 2;
        }
        else if (alpha > 1.0 && alpha < 2.0)
        {
            double d = 2.0 * x1 / Math.Sqrt(2.0 * G * y1);
            correction = d * Math.Pow(2.0 * h, 2.0 - alpha) / (2.0 - alpha); // РёРЅС‚РµРіСЂР°Р» D phi^(1-alpha) РїРѕ [0, 2h]
            start = 2;
        }
        else if (Math.Abs(alpha - 1.0) < 1e-12)
        {
            // РўРѕС‡РЅРѕРµ Р·РЅР°С‡РµРЅРёРµ РІ РіСЂР°РЅРёС‡РЅРѕР№ С‚РѕС‡РєРµ: f(0) = 2 x1 sqrt((1 + k^2)/(2 g y1)), k = y1/x1.
            double k = y1 / x1;
            f0 = 2.0 * x1 * Math.Sqrt((1.0 + k * k) / (2.0 * G * y1));
            start = 0;
        }
        else // alpha >= 2: РІРµС‚РІСЊ СЃ СЂР°СЃС…РѕРґСЏС‰РёРјСЃСЏ РІСЂРµРјРµРЅРµРј (С‚РѕР»СЊРєРѕ РґР»СЏ СЂРёСЃСѓРЅРєР°/СЃРµС‚РєРё)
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
                double yp = alpha * y / x;   // dy/dx РґР»СЏ СЃС‚РµРїРµРЅРЅРѕРіРѕ СЃРµРјРµР№СЃС‚РІР°
                f = Math.Sqrt((1.0 + yp * yp) / (2.0 * G * y)) * 2.0 * x1 * s * c;
            }
            sum += (i == start || i == panels) ? f : ((i & 1) == 1 ? 4.0 * f : 2.0 * f);
        }
        return correction + sum * h / 3.0;
    }

    // РџРѕРёСЃРє Р·РѕР»РѕС‚РѕРіРѕ СЃРµС‡РµРЅРёСЏ РґР»СЏ min T(alpha) РЅР° [0.3, 3.0], С‚РѕС‡РЅРѕСЃС‚СЊ 1e-10 РїРѕ
    // С€РёСЂРёРЅРµ РёРЅС‚РµСЂРІР°Р»Р°, РјР°РєСЃРёРјСѓРј 200 РёС‚РµСЂР°С†РёР№. Р”РµС‚РµСЂРјРёРЅРёСЂРѕРІР°РЅРѕ: С„РёРєСЃРёСЂРѕРІР°РЅРЅР°СЏ СЃС…РµРјР° РёС‚РµСЂР°С†РёР№.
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

    // Р Р°РґРёРєР°Р»СЊРЅРѕРµ РѕР±СЂР°С‰РµРЅРёРµ (РҐР°Р»С‚РѕРЅ) РІ РѕСЃРЅРѕРІР°РЅРёРё b, СЂРµР°Р»РёР·РѕРІР°РЅРѕ РІСЂСѓС‡РЅСѓСЋ СЃРѕРіР»Р°СЃРЅРѕ SPEC.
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

    // РҐСЂР°РЅРёР»РёС‰Рµ Р°РЅСЃР°РјР±Р»СЏ: СЂРµР·СѓР»СЊС‚Р°С‚С‹ РїРѕ СЌР»РµРјРµРЅС‚Р°Рј РїРёС€СѓС‚СЃСЏ РІ С„РёРєСЃРёСЂРѕРІР°РЅРЅС‹Рµ СЏС‡РµР№РєРё,
    // РїРѕСЌС‚РѕРјСѓ РЅР°РєРѕРїР»РµРЅРёРµ РєРѕРЅС‚СЂРѕР»СЊРЅРѕР№ СЃСѓРјРјС‹ РЅРµ Р·Р°РІРёСЃРёС‚ РѕС‚ РїРѕСЂСЏРґРєР°, Р·Р°РґР°РЅРЅРѕРіРѕ С‡РёСЃР»РѕРј РїРѕС‚РѕРєРѕРІ.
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

    // РќР°РєРѕРїР»РµРЅРёРµ РІ С„РёРєСЃРёСЂРѕРІР°РЅРЅРѕРј РїРѕСЂСЏРґРєРµ -> РїРѕР±РёС‚РѕРІРѕ РёРґРµРЅС‚РёС‡РЅР°СЏ РєРѕРЅС‚СЂРѕР»СЊРЅР°СЏ СЃСѓРјРјР° РґР»СЏ РІСЃРµС… P.
    private static double Checksum()
    {
        double cs = 0.0;
        for (int i = 0; i < EnsembleM; i++)
            cs += EnsT[i] + 0.01 * EnsAlpha[i];
        return cs;
    }

    // РќРµР·Р°РІРёСЃРёРјР°СЏ РїСЂРѕРІРµСЂРєР° РЎРёРјРїСЃРѕРЅРѕРј T*: РёРЅС‚РµРіСЂРёСЂРѕРІР°РЅРёРµ ds/v РІРґРѕР»СЊ
    // РІРѕСЃСЃС‚Р°РЅРѕРІР»РµРЅРЅРѕР№ С†РёРєР»РѕРёРґС‹ РїРѕ tau РІ [0, tau_f] СЃ N = 401 С‚РѕС‡РєРѕР№.
    // РЈС‡РµР±РЅС‹Р№ РјРѕРјРµРЅС‚: y(0) = 0 РґРµР»Р°РµС‚ СЃС‹СЂСѓСЋ РґСЂРѕР±СЊ sqrt(x'^2+y'^2)/sqrt(2gy)
    // РІРёРґР° 0/0 РїСЂРё tau = 0; РѕСЃРѕР±РµРЅРЅРѕСЃС‚СЊ СѓСЃС‚СЂР°РЅРёРјР°СЏ (Р°РЅР°Р»РёС‚РёС‡РµСЃРєРё ds/v =
    // sqrt(a/g) d tau, РїРѕРґС‹РЅС‚РµРіСЂР°Р»СЊРЅРѕРµ РІС‹СЂР°Р¶РµРЅРёРµ РїРѕСЃС‚РѕСЏРЅРЅРѕ), РїРѕСЌС‚РѕРјСѓ РІ Р»РµРІРѕР№
    // РіСЂР°РЅРёС‡РЅРѕР№ С‚РѕС‡РєРµ РІС‹С‡РёСЃР»СЏРµС‚СЃСЏ Р°РЅР°Р»РёС‚РёС‡РµСЃРєРёР№ РїСЂРµРґРµР» sqrt(a/g), Р° РІ РѕСЃС‚Р°Р»СЊРЅС‹С…
    // С‚РѕС‡РєР°С… вЂ” СЃС‹СЂР°СЏ РґСЂРѕР±СЊ.
    private static double QuadTime(double a, double tauF)
    {
        const int panels = 400; // 401 С‚РѕС‡РєР°
        double h = tauF / panels;
        double sum = 0.0;
        for (int i = 0; i <= panels; i++)
        {
            double f;
            if (i == 0)
            {
                f = Math.Sqrt(a / G); // Р°РЅР°Р»РёС‚РёС‡РµСЃРєРёР№ РїСЂРµРґРµР» РІ СѓСЃС‚СЂР°РЅРёРјРѕР№ РѕСЃРѕР±РµРЅРЅРѕР№ С‚РѕС‡РєРµ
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

    // ---------------- РїР°СЂР°Р»Р»РµР»СЊРЅС‹Р№ Р°РЅСЃР°РјР±Р»РµРІС‹Р№ Р±РµРЅС‡РјР°СЂРє (speedup_21_csharp_h2.csv) ----------------
    // Р—Р°РїСѓСЃРєР°РµС‚ Р·Р°РјРѕСЂРѕР¶РµРЅРЅС‹Р№ Р°РЅСЃР°РјР±Р»СЊ sec2_1 (RunEnsemble/Checksum РІС‹С€Рµ) РїСЂРё
    // С‡РёСЃР»Р°С… РІРѕСЂРєРµСЂРѕРІ РёР· РєРѕРјР°РЅРґРЅРѕР№ СЃС‚СЂРѕРєРё Рё РїРёС€РµС‚ РѕРґРЅСѓ CSV-СЃС‚СЂРѕРєСѓ РЅР° РєР°Р¶РґРѕРµ
    // С‡РёСЃР»Рѕ РІ <section>/results/speedup_21_csharp_h2.csv.  РџСЂРѕС‚РѕРєРѕР» (Р·Р°РјРѕСЂРѕР¶РµРЅРЅС‹Р№,
    // РєР°Рє РІ Main): РѕРґРёРЅ РЅРµС‚Р°Р№РјРёСЂРѕРІР°РЅРЅС‹Р№ СЂР°Р·РѕРіСЂРµРІРѕС‡РЅС‹Р№ РїСЂРѕС…РѕРґ RunEnsemble(1)
    // СЃР»СѓР¶РёС‚ РёСЃС‚РѕС‡РЅРёРєРѕРј РєРѕРЅС‚СЂРѕР»СЊРЅРѕР№ СЃСѓРјРјС‹; Р·Р°С‚РµРј РґР»СЏ РєР°Р¶РґРѕРіРѕ С‡РёСЃР»Р° РІРѕСЂРєРµСЂРѕРІ
    // С‚СЂРё С‚Р°Р№РјРёСЂРѕРІР°РЅРЅС‹С… РїРѕРІС‚РѕСЂРµРЅРёСЏ СЃ РїСЂРѕРІРµСЂРєРѕР№ РїРѕР±РёС‚РѕРІРѕР№ РёРґРµРЅС‚РёС‡РЅРѕСЃС‚Рё
    // РєРѕРЅС‚СЂРѕР»СЊРЅРѕР№ СЃСѓРјРјС‹ (РЅР°РєРѕРїР»РµРЅРёРµ РІ С„РёРєСЃРёСЂРѕРІР°РЅРЅРѕРј РїРѕСЂСЏРґРєРµ) СЂРµС„РµСЂРµРЅСЃСѓ;
    // РјРµРґРёР°РЅР° = СЃСЂРµРґРЅРёР№ РёР· 3 Р·Р°РјРµСЂРѕРІ.  Р§РёСЃР»Р° РІРѕСЂРєРµСЂРѕРІ вЂ” РїСЂРѕРёР·РІРѕР»СЊРЅС‹Рµ
    // РїРѕР»РѕР¶РёС‚РµР»СЊРЅС‹Рµ С†РµР»С‹Рµ (РЅРµСЃРєРѕР»СЊРєРѕ РјРѕР¶РЅРѕ РїРµСЂРµР±СЂР°С‚СЊ Р·Р° РѕРґРёРЅ Р·Р°РїСѓСЃРє); СЃС‚РѕР»Р±РµС†
    // speedup РїРµСЂРµСЃС‡РёС‚С‹РІР°РµС‚СЃСЏ РѕС‚РЅРѕСЃРёС‚РµР»СЊРЅРѕ СЃРѕС…СЂР°РЅС‘РЅРЅРѕР№ РјРµРґРёР°РЅС‹ workers = 1,
    // РїРѕСЌС‚РѕРјСѓ СЃРЅР°С‡Р°Р»Р° Р·Р°РїСѓСЃС‚РёС‚Рµ workers = 1.  РџСѓС‚СЊ main Р±РµР· Р°СЂРіСѓРјРµРЅС‚РѕРІ РЅРµ
    // РёР·РјРµРЅС‘РЅ.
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
            throw new InvalidOperationException("РІ " + path + " РЅРµС‚ Р±Р°Р·РѕРІРѕР№ СЃС‚СЂРѕРєРё workers=1; СЃРЅР°С‡Р°Р»Р° РІС‹РїРѕР»РЅРёС‚Рµ `dotnet run --project csharp -c Release -- bench 1`");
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
            throw new ArgumentException("РёСЃРїРѕР»СЊР·РѕРІР°РЅРёРµ: dotnet run --project csharp -c Release -- bench <РІРѕСЂРєРµСЂС‹> [<РІРѕСЂРєРµСЂС‹> ...]");
        var ps = new int[args.Length - 1];
        for (int i = 0; i < ps.Length; i++)
            if (!int.TryParse(args[i + 1], NumberStyles.Integer, Inv, out ps[i]) || ps[i] < 1)
                throw new ArgumentException("С‡РёСЃР»Р° РІРѕСЂРєРµСЂРѕРІ РґРѕР»Р¶РЅС‹ Р±С‹С‚СЊ С†РµР»С‹РјРё >= 1 (РїРѕР»СѓС‡РµРЅРѕ " + args[i + 1] + ")");
        // <section>/results вЂ” РїСѓС‚СЊ РІС‹С‡РёСЃР»СЏРµС‚СЃСЏ РѕС‚ СЂР°СЃРїРѕР»РѕР¶РµРЅРёСЏ СЃРѕР±СЂР°РЅРЅРѕР№
        // СЃР±РѕСЂРєРё, РїРѕСЌС‚РѕРјСѓ РєРѕРјР°РЅРґР° СЂР°Р±РѕС‚Р°РµС‚ РёР· Р»СЋР±РѕРіРѕ С‚РµРєСѓС‰РµРіРѕ РєР°С‚Р°Р»РѕРіР°.
        DirectoryInfo? dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir != null && dir.Name != "csharp" && dir.Name != "csharp_h2") dir = dir.Parent;
        if (dir == null || dir.Parent == null)
            throw new InvalidOperationException("РЅРµ СѓРґР°Р»РѕСЃСЊ РЅР°Р№С‚Рё РєР°С‚Р°Р»РѕРі СЃРµРєС†РёРё");
        Directory.CreateDirectory(Path.Combine(dir.Parent.FullName, "results"));
        string csv = Path.Combine(dir.Parent.FullName, "results", "speedup_21_csharp_h2.csv" );

        // РЅРµС‚Р°Р№РјРёСЂРѕРІР°РЅРЅС‹Р№ СЂР°Р·РѕРіСЂРµРІРѕС‡РЅС‹Р№ РїСЂРѕС…РѕРґ: РёСЃС‚РѕС‡РЅРёРє РєРѕРЅС‚СЂРѕР»СЊРЅРѕР№ СЃСѓРјРјС‹ (Р·Р°РјРѕСЂРѕР¶РµРЅРЅС‹Р№ РїСЂРѕС‚РѕРєРѕР»)
        RunEnsemble(1);
        double refr = Checksum();
        Console.WriteLine(string.Format(Inv, "СЂРµС„РµСЂРµРЅСЃРЅР°СЏ РєРѕРЅС‚СЂРѕР»СЊРЅР°СЏ СЃСѓРјРјР° S = {0:G12}", refr));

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
                    throw new InvalidOperationException("РєРѕРЅС‚СЂРѕР»СЊРЅР°СЏ СЃСѓРјРјР° РЅРµ РїРѕР±РёС‚РѕРІРѕ РёРґРµРЅС‚РёС‡РЅР° РїРѕ С‡РёСЃР»Р°Рј РІРѕСЂРєРµСЂРѕРІ");
            }
            times.Sort();
            Console.WriteLine(string.Format(Inv, "workers={0} РєРѕРЅС‚СЂРѕР»СЊРЅР°СЏ СЃСѓРјРјР°={1:G12} СЃРµРєСѓРЅРґС‹={2}", w, refr,
                string.Join(" ", times.ConvertAll(t => t.ToString("F6", Inv)))));
            WriteSpeedupRow(csv, w, times[1], times[0], times[1], times[2]);
        }
        Console.WriteLine("Р·Р°РїРёСЃР°РЅ " + csv);
        return 0;
    }

    private static int Main(string[] args)
    {
        if (args.Length > 0 && args[0] == "bench")
            return RunBench(args);   // РїР°СЂР°Р»Р»РµР»СЊРЅС‹Р№ Р°РЅСЃР°РјР±Р»РµРІС‹Р№ Р±РµРЅС‡РјР°СЂРє; РІРѕСЂРєРµСЂС‹ = args[1..]

        // ---------- Р Р°Р·РґРµР» 1: Р±Р°Р·РѕРІР°СЏ Р·Р°РґР°С‡Р°, РїСЂРёСЃС‚СЂРµР»РєР° С†РёРєР»РѕРёРґС‹ ----------
        const int histCap = 110;
        double[] tauHist = new double[histCap];
        double[] fHist = new double[histCap];
        SolveResult baseRes = SolveMember(X1, Y1, true, tauHist, fHist);

        double tauF = baseRes.Tau;
        double aCyc = baseRes.A;
        double tStar = baseRes.TStar;

        // РќРµРІСЏР·РєРё РєСЂР°РµРІРѕР№ Р·Р°РґР°С‡Рё.
        double resF = F(tauF, X1 / Y1);
        double resX = aCyc * (tauF - Math.Sin(tauF)) - X1;
        double resY = aCyc * (1.0 - Math.Cos(tauF)) - Y1;

        // РЎРѕС…СЂР°РЅРµРЅРёРµ РёСЃС‚РѕСЂРёРё РёС‚РµСЂР°С†РёР№ РќСЊСЋС‚РѕРЅР° РґР»СЏ РіСЂР°С„РёРєР° СЃС…РѕРґРёРјРѕСЃС‚Рё.
        using (var sw = new StreamWriter("newton_history_h2.csv"))
        {
            sw.WriteLine("k,tau,F");
            for (int i = 0; i < histCap && (i == 0 || tauHist[i] != 0.0); i++)
                sw.WriteLine(string.Format(Inv, "{0},{1:G17},{2:G17}", i, tauHist[i], fHist[i]));
        }

        // РќРµР·Р°РІРёСЃРёРјР°СЏ РїСЂРѕРІРµСЂРєР° РєРІР°РґСЂР°С‚СѓСЂРѕР№ (СЂР°Р·РґРµР» 1Р±).
        double tQuad = QuadTime(aCyc, tauF);

        // ---------- Р Р°Р·РґРµР» 2: РѕСЂРёРµРЅС‚РёСЂС‹ РґР»СЏ СЃСЂР°РІРЅРµРЅРёСЏ ----------
        // РџСЂСЏРјР°СЏ С…РѕСЂРґР°: Р°РЅР°Р»РёС‚РёС‡РµСЃРєРѕРµ РІСЂРµРјСЏ.
        double k = Y1 / X1;
        double tLine = Math.Sqrt(2.0 * X1 * (1.0 + k * k) / (G * k));

        // РџСЂРѕР±РЅРѕРµ СЃРµРјРµР№СЃС‚РІРѕ РЅР° СЃРµС‚РєРµ -> trial_family.csv (РґР°РЅРЅС‹Рµ РґР»СЏ СЂРёСЃСѓРЅРєР°).
        using (var sw = new StreamWriter("trial_family_h2.csv"))
        {
            sw.WriteLine("alpha,T");
            for (int i = 0; i <= 16; i++)
            {
                double alpha = 0.4 + 0.1 * i; // {0.4, ..., 2.0}, 17 Р·РЅР°С‡РµРЅРёР№
                sw.WriteLine(string.Format(Inv, "{0:G12},{1:G12}", alpha, TrialCurveTime(alpha, X1, Y1)));
            }
        }

        // ---------- Р Р°Р·РґРµР» 3: РїР°СЂР°Р»Р»РµР»СЊРЅС‹Р№ Р°РЅСЃР°РјР±Р»СЊ + Р·Р°РјРµСЂ РІСЂРµРјРµРЅРё ----------
        RunEnsemble(1); // СЃРЅР°С‡Р°Р»Р° РѕРґРёРЅ РЅРµР±РѕР»СЊС€РѕР№ СЂР°Р·РѕРіСЂРµРІР°СЋС‰РёР№ РїСЂРѕРіРѕРЅ (РЅРµ Р·Р°РјРµСЂСЏРµС‚СЃСЏ)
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
            medianMs[pi] = times[1];             // РјРµРґРёР°РЅРЅРѕРµ СЃС‚РµРЅРЅРѕРµ РІСЂРµРјСЏ
            checksumPerP[pi] = Checksum();       // РїСЂРѕРІРµСЂРєР° РґРµС‚РµСЂРјРёРЅРёСЂРѕРІР°РЅРЅРѕСЃС‚Рё РїРѕ P
        }
        for (int pi = 1; pi < ps.Length; pi++)
            if (checksumPerP[pi] != checksumPerP[0])
                throw new InvalidOperationException("РєРѕРЅС‚СЂРѕР»СЊРЅР°СЏ СЃСѓРјРјР° РЅРµ СЃРѕРІРїР°РґР°РµС‚ РїРѕР±РёС‚РѕРІРѕ РґР»СЏ СЂР°Р·РЅС‹С… С‡РёСЃРµР» РїРѕС‚РѕРєРѕРІ");
        double checksum = checksumPerP[0];

        // ---------- Р Р°Р·РґРµР» 4: РјР°СЂРєРёСЂРѕРІР°РЅРЅС‹Р№ РІС‹РІРѕРґ ----------
        Console.WriteLine("=== Р—Р°РґР°С‡Р° Рѕ Р±СЂР°С…РёСЃС‚РѕС…СЂРѕРЅРµ: РЅРµРїСЂСЏРјРѕР№ РјРµС‚РѕРґ / РїСЂРёСЃС‚СЂРµР»РєР° С†РёРєР»РѕРёРґС‹ (СЂР°Р·Рґ. 2.1) ===");
        Console.WriteLine("РёСЃС…РѕРґРЅР°СЏ Р·Р°РґР°С‡Р°: x1=1.0 y1=0.5 g=9.81");
        Console.WriteLine(string.Format(Inv, "tau_f        = {0:G12}", tauF));
        Console.WriteLine(string.Format(Inv, "a            = {0:G12}", aCyc));
        Console.WriteLine(string.Format(Inv, "T_star       = {0:G12}", tStar));
        Console.WriteLine(string.Format(Inv, "|F(tau_f)|   = {0:0.0e+00}", Math.Abs(resF)));
        Console.WriteLine(string.Format(Inv, "x(tf)-x1     = {0:0.0e+00}", resX));
        Console.WriteLine(string.Format(Inv, "y(tf)-y1     = {0:0.0e+00}", resY));
        Console.WriteLine(string.Format(Inv, "T_quad       = {0:G12}   (РЅРµР·Р°РІРёСЃРёРјР°СЏ РїСЂРѕРІРµСЂРєР° РЎРёРјРїСЃРѕРЅРѕРј)", tQuad));
        Console.WriteLine(string.Format(Inv, "T_line       = {0:G12}", tLine));
        Console.WriteLine(string.Format(Inv, "T_line/T_star= {0:G12}", tLine / tStar));
        Console.WriteLine(string.Format(Inv, "alpha*       = {0:G12}  T(alpha*) = {1:G12}  (РІС‹С€Рµ T_star)", baseRes.Alpha, baseRes.TAlpha));
        Console.WriteLine(string.Format(Inv, "newton_iters = {0}", baseRes.NewtonIters));
        Console.WriteLine(string.Format(Inv, "Р°РЅСЃР°РјР±Р»СЊ: M=256 РєРѕРЅС‚СЂРѕР»СЊРЅР°СЏ СЃСѓРјРјР° = {0:G12}  (РґРѕР»Р¶РЅР° СЃРѕРІРїР°РґР°С‚СЊ РґР»СЏ РІСЃРµС… P)", checksum));
        for (int pi = 0; pi < ps.Length; pi++)
        {
            double speedup = medianMs[0] / medianMs[pi];
            Console.WriteLine(string.Format(Inv, "P={0}  t={1:F3}s  speedup={2:F2}x", ps[pi], medianMs[pi] / 1000.0, speedup));
        }

        // РЎРІРѕРґРєР° РїСЂРѕРІРµСЂРєРё РІ РєРѕРЅСЃРѕР»СЊ: СЃРѕРѕР±С‰Р°РµС‚СЃСЏ СЃРѕРіР»Р°СЃРёРµ Р·РЅР°С‡РµРЅРёР№.
        Console.WriteLine(string.Format(Inv, "|T_quad - T_star| = {0:0.0e+00}", Math.Abs(tQuad - tStar)));
        return 0;
    }
}
