// Р­С‚Р°Р»РѕРЅРЅР°СЏ СЂРµР°Р»РёР·Р°С†РёСЏ РІРѕСЃС…РѕР¶РґРµРЅРёСЏ Р“РѕРґРґР°СЂРґР° (РіР»Р°РІР° РєРЅРёРіРё, СЂР°Р·Рґ. 2.3).
// РњР°РєСЃРёРјРёР·Р°С†РёСЏ РєРѕРЅРµС‡РЅРѕР№ РІС‹СЃРѕС‚С‹ h(tf) СЃ РѕРіСЂР°РЅРёС‡РµРЅРЅРѕР№ С‚СЏРіРѕР№, РЅРµРїСЂСЏРјРѕР№ РјРµС‚РѕРґ
// СЃС‚СЂРµР»СЊР±С‹ СЃ С‚СЂРµРјСЏ РґСѓРіР°РјРё.
//
// РџРѕСЂС‚ РџР РћР’Р•Р Р•РќРќРћР“Рћ Python-РїСЂРѕС‚РѕС‚РёРїР° (goddard_proto.py), Р·Р°РјРѕСЂРѕР¶РµРЅРЅРѕРіРѕ РІ SPEC.md:
// С‚Р° Р¶Рµ СЃРёСЃС‚РµРјР° СЃС‚СЂРµР»СЊР±С‹ 6x6 z = (p_h0, p_v0, p_m0, t1, t2, tf), С‚Рѕ Р¶Рµ
// РїРѕС€Р°РіРѕРІРѕРµ РёРЅС‚РµРіСЂРёСЂРѕРІР°РЅРёРµ RK4 РїРѕ РґСѓРіР°Рј (steps_per_unit = 4000, С€Р°Рі 2.5e-4,
// РґРµС‚РµСЂРјРёРЅРёСЂРѕРІР°РЅРЅРѕ), С‚РѕС‚ Р¶Рµ РјРµС‚РѕРґ РќСЊСЋС‚РѕРЅР° (С†РµРЅС‚СЂР°Р»СЊРЅС‹Рµ РєРѕРЅРµС‡РЅС‹Рµ СЂР°Р·РЅРѕСЃС‚Рё
// eps = 1e-6, Р±СЌРєС‚СЂРµРєРёРЅРі <= 12 РґРµР»РµРЅРёР№ РїРѕРїРѕР»Р°Рј СЃ РѕС‚СЃРµС‡РµРЅРёРµРј С…СѓРґС€РёС… РёР»Рё
// РЅРµ-РєРѕРЅРµС‡РЅС‹С… РѕСЃС‚Р°С‚РєРѕРІ, РґРѕРїСѓСЃРє 1e-10, РјР°РєСЃРёРјСѓРј 60 РёС‚РµСЂР°С†РёР№), С‚Рµ Р¶Рµ Р·Р°С‰РёС‚С‹
// (РїРѕРєР°Р·Р°С‚РµР»СЊ СЌРєСЃРїРѕРЅРµРЅС‚С‹ РѕРіСЂР°РЅРёС‡РµРЅ 600 РІ СЃРѕРїСЂРѕС‚РёРІР»РµРЅРёРё Рё РїСЂРѕРёР·РІРѕРґРЅС‹С… D;
// Р·Р°С‰РёС‚Р° РїРѕСЂСЏРґРєР° РґСѓРі, РІРѕР·РІСЂР°С‰Р°СЋС‰Р°СЏ С€С‚СЂР°С„РЅС‹Рµ РѕСЃС‚Р°С‚РєРё; РЅРµ-РєРѕРЅРµС‡РЅС‹Рµ СЃРѕСЃС‚РѕСЏРЅРёСЏ ->
// С€С‚СЂР°С„; РёСЃРєР»СЋС‡РµРЅРёРµ Р“Р°СѓСЃСЃР° СЃ С‡Р°СЃС‚РёС‡РЅС‹Рј РІС‹Р±РѕСЂРѕРј РІРµРґСѓС‰РµРіРѕ СЌР»РµРјРµРЅС‚Р° + Р·Р°С‰РёС‚Р° РѕС‚
// С‚РѕС‡РЅРѕ РЅСѓР»РµРІРѕРіРѕ РІРµРґСѓС‰РµРіРѕ СЌР»РµРјРµРЅС‚Р°). РќР• РїРµСЂРµС„РѕСЂРјСѓР»РёСЂРѕРІС‹РІР°С‚СЊ вЂ” РїРѕСЂС‚РёСЂРѕРІР°С‚СЊ РІ С‚РѕС‡РЅРѕСЃС‚Рё.
//
// Р”СѓРіРё: [0,t1]  T = T_max (bang); [t1,t2] T = T_s(h,v,m) (РѕСЃРѕР±Р°СЏ РґСѓРіР°, СѓРїСЂР°РІР»РµРЅРёРµ
// РїРѕ СЃРѕСЃС‚РѕСЏРЅРёСЋ, Р·Р°РјРєРЅСѓС‚Р°СЏ С„РѕСЂРјР°); [t2,tf] T = 0 (РІС‹Р±РµРі РѕС‚ РІС‹РіРѕСЂР°РЅРёСЏ С‚РѕРїР»РёРІР°
// m(t2)=m_f). РЎС‚С‹РєРё: sigma(t1) = 0 Р sigma_dot(t1) = 0 (РєР°СЃР°С‚РµР»СЊРЅС‹Рµ); t2
// РѕРїСЂРµРґРµР»СЏРµС‚СЃСЏ СѓСЃР»РѕРІРёРµРј m(t2) = m_f. РљРѕСЃС‚Р°С‚С‹ РЅРµРїСЂРµСЂС‹РІРЅС‹; H === 0 РЅР° РІСЃРµР№ С‚СЂР°РµРєС‚РѕСЂРёРё.
//
// РРЅРёС†РёР°Р»РёР·Р°С†РёСЏ Р±РµР· Р»РµСЃРµРЅРєРё (Р—РђРњРћР РћР–Р•РќРћ): РµРґРёРЅСЃС‚РІРµРЅРЅРѕРµ РґРµС‚РµСЂРјРёРЅРёСЂРѕРІР°РЅРЅРѕРµ
// РЅР°С‡Р°Р»СЊРЅРѕРµ РїСЂРёР±Р»РёР¶РµРЅРёРµ z0 = (-1.0, -0.2, 0.0, 0.03, 0.075, 0.19).
//
// РСЃРїРѕР»СЊР·СѓРµС‚СЃСЏ С‚РѕР»СЊРєРѕ BCL; РІРµСЃСЊ РІС‹РІРѕРґ РЅРµР·Р°РІРёСЃРёРј РѕС‚ Р»РѕРєР°Р»Рё (РёРЅРІР°СЂРёР°РЅС‚РЅР°СЏ РєСѓР»СЊС‚СѓСЂР°).
// Р”РµС‚РµСЂРјРёРЅРёР·Рј: РЅРёРєР°РєРёС… СЃР»СѓС‡Р°Р№РЅС‹С… РІРµР»РёС‡РёРЅ; Р°РЅСЃР°РјР±Р»СЊ РёСЃРїРѕР»СЊР·СѓРµС‚ Halton(2,3,5,7,11,13)
// СЃ СЂСѓС‡РЅС‹Рј РІС‹С‡РёСЃР»РµРЅРёРµРј СЂР°РґРёРєР°Р»СЊРЅРѕР№ РѕР±СЂР°С‚РЅРѕР№ РІРµР»РёС‡РёРЅС‹, Р° РєРѕРЅС‚СЂРѕР»СЊРЅР°СЏ СЃСѓРјРјР°
// РЅР°РєР°РїР»РёРІР°РµС‚СЃСЏ РІ С„РёРєСЃРёСЂРѕРІР°РЅРЅРѕРј РїРѕСЂСЏРґРєРµ РёРЅРґРµРєСЃРѕРІ, РїРѕСЌС‚РѕРјСѓ РїРѕР±Р°Р№С‚РѕРІРѕ СЃРѕРІРїР°РґР°РµС‚
// РґР»СЏ Р»СЋР±РѕРіРѕ С‡РёСЃР»Р° РїРѕС‚РѕРєРѕРІ P.

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Text;
using System.Threading.Tasks;

internal static class Program
{
    // РљРѕРЅСЃС‚Р°РЅС‚С‹ Р·Р°РґР°С‡Рё (SPEC, РЅРѕСЂРјРёСЂРѕРІРєР° Bryson/COPS/CTFlows).
    private const double DC = 310.0; // РєРѕСЌС„С„РёС†РёРµРЅС‚ СЃРѕРїСЂРѕС‚РёРІР»РµРЅРёСЏ D_c
    private const double K = 500.0;  // СЃРєРѕСЂРѕСЃС‚СЊ СѓР±С‹РІР°РЅРёСЏ РїР»РѕС‚РЅРѕСЃС‚Рё РІРѕР·РґСѓС…Р° k
    private const double C = 0.5;    // СЃРєРѕСЂРѕСЃС‚СЊ РёСЃС‚РµС‡РµРЅРёСЏ (c РІ m' = -T/c)
    private const double TMAX = 3.5; // РјР°РєСЃРёРјР°Р»СЊРЅР°СЏ С‚СЏРіР°
    private const double MF = 0.6;   // Р·Р°РґР°РЅРЅР°СЏ РєРѕРЅРµС‡РЅР°СЏ РјР°СЃСЃР° (РІС‹РіРѕСЂР°РЅРёРµ С‚РѕРїР»РёРІР°)
    private const int SPU = 4000;  // С€Р°РіРѕРІ RK4 РЅР° РµРґРёРЅРёС†Сѓ РІСЂРµРјРµРЅРё (С€Р°Рі 2.5e-4, Р—РђРњРћР РћР–Р•РќРћ)

    private const int EnsembleM = 64;
    private static readonly CultureInfo Inv = CultureInfo.InvariantCulture;
    private static readonly int[] HaltonBases = { 2, 3, 5, 7, 11, 13 };

    // Р’РёРґС‹ РґСѓРі: bang (T_max), РѕСЃРѕР±Р°СЏ (T_s РїРѕ СЃРѕСЃС‚РѕСЏРЅРёСЋ), РІС‹Р±РµРі (T = 0).
    private enum Arc { Bang, Sing, Coast }

    // РЎРѕСЃС‚РѕСЏРЅРёРµ x = (h, v, m) Рё РєРѕСЃС‚Р°С‚Р° p = (p_h, p_v, p_m).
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

    // ---------- РњРѕРґРµР»СЊ (С„РѕСЂРјСѓР»С‹ РёРґРµРЅС‚РёС‡РЅС‹ goddard_proto.py) ----------

    private static double Drag(double h, double v)
    {
        double e = Math.Exp(Math.Min(600.0, -K * (h - 1.0))); // Р·Р°С‰РёС‚Р° РѕС‚ Р±Р»СѓР¶РґР°РЅРёР№ РјРµС‚РѕРґР° РќСЊСЋС‚РѕРЅР° РЅРёР¶Рµ h = 1
        return DC * v * v * e;
    }

    private static double Grav(double h) => 1.0 / (h * h);

    // D_h, D_v, D_vv, D_hv, g'(h) -- Р±РµР·РѕРїР°СЃРЅРѕ РїСЂРё v = 0 (D ~ v^2).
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

    // Р—Р°РјРєРЅСѓС‚Р°СЏ С„РѕСЂРјР° РѕСЃРѕР±РѕР№ С‚СЏРіРё (SPEC). РСЃРїРѕР»СЊР·СѓРµС‚ r = exp(k(h-1))/D_c = v^2/D
    // (С‚РѕС‡РЅРѕ, Р±РµР·РѕРїР°СЃРЅРѕ РїСЂРё v = 0).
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

    // РџСЂР°РІР°СЏ С‡Р°СЃС‚СЊ СЃРІСЏР·Р°РЅРЅРѕР№ СЃРёСЃС‚РµРјС‹ В«СЃРѕСЃС‚РѕСЏРЅРёРµ/РєРѕСЃС‚Р°С‚Р°В» РґР»СЏ СѓРїСЂР°РІР»РµРЅРёСЏ РґСѓРіРё u.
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

    // РћРґРЅР° РґСѓРіР° РїРѕС€Р°РіРѕРІРѕРіРѕ RK4 (СѓРїСЂР°РІР»РµРЅРёРµ РІС‹С‡РёСЃР»СЏРµС‚СЃСЏ РЅР° РєР°Р¶РґРѕР№ СЃС‚Р°РґРёРё РїРѕ СЃРѕСЃС‚РѕСЏРЅРёСЋ).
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

    // РџРµСЂРµРєР»СЋС‡Р°СЋС‰Р°СЏ С„СѓРЅРєС†РёСЏ sigma = p_v/m - p_m/c (min J = -h(tf): p_h(tf) = -1, p_v(tf) = 0).
    private static double Sigma(S x, L p) => p.Pv / x.M - p.Pm / C;

    // РўРѕС‡РЅР°СЏ sigma_dot = -p_h/m + p_v*D_v/m^2 + p_v*D/(c*m^2).
    private static double SigmaDot(S x, L p)
    {
        DPhi(x.H, x.V, out _, out double Dv, out _, out _, out _);
        double D = Drag(x.H, x.V);
        return -p.Ph / x.M + p.Pv * Dv / (x.M * x.M) + p.Pv * D / (C * x.M * x.M);
    }

    // Р“Р°РјРёР»СЊС‚РѕРЅРёР°РЅ H = p.h*v + p_v*((u-D)/m - g) - p_m*u/c (=== 0 РІ РѕРїС‚РёРјСѓРјРµ).
    private static double Ham(S x, L p, double u)
    {
        double D = Drag(x.H, x.V);
        return p.Ph * x.V + p.Pv * ((u - D) / x.M - Grav(x.H)) - p.Pm * u / C;
    }

    // ---------- РћСЃС‚Р°С‚РєРё РјРµС‚РѕРґР° СЃС‚СЂРµР»СЊР±С‹ (6 x 6, Р—РђРњРћР РћР–Р•РќРћ) ----------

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

    // РџРѕР»РЅС‹Р№ РІРµРєС‚РѕСЂ РѕСЃС‚Р°С‚РєРѕРІ R(z) СЃ РєРѕРЅРµС‡РЅС‹РјРё СЃРѕСЃС‚РѕСЏРЅРёСЏРјРё/РєРѕСЃС‚Р°С‚Р°РјРё С‚СЂС‘С… РґСѓРі.
    private static double[] Residual(double[] z,
                                     out S x1, out L p1, out S x2, out L p2, out S x3, out L p3)
    {
        double t1 = z[3], t2 = z[4], tf = z[5];
        x1 = default; p1 = default; x2 = default; p2 = default; x3 = default; p3 = default;
        // Р—Р°С‰РёС‚Р° РїРѕСЂСЏРґРєР°: РґСѓРіРё РґРѕР»Р¶РЅС‹ РёРјРµС‚СЊ РїРѕР»РѕР¶РёС‚РµР»СЊРЅСѓСЋ РґР»РёРЅСѓ (Сѓ РєРѕСЂРЅСЏ РЅРµ СЃСЂР°Р±Р°С‚С‹РІР°РµС‚).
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
            SigmaDot(x1, p1),// R2: sigma_dot(t1) = 0 (РєР°СЃР°С‚РµР»СЊРЅС‹Р№ СЃС‚С‹Рє)
            x2.M - MF,       // R3: t2 РѕРїСЂРµРґРµР»СЏРµС‚СЃСЏ РІС‹РіРѕСЂР°РЅРёРµРј С‚РѕРїР»РёРІР° m(t2) = m_f
            p3.Ph + 1.0,     // R4: p_h(tf) = -1
            p3.Pv,           // R5: p_v(tf) = 0 (Р°РїРѕРіРµР№, РёР· H(tf) = 0)
            x3.V             // R6: v(tf) = 0
        };
    }

    // ---------- РњРµС‚РѕРґ РќСЊСЋС‚РѕРЅР° (РїРѕС‚РѕРє СѓРїСЂР°РІР»РµРЅРёСЏ РёРґРµРЅС‚РёС‡РµРЅ goddard_proto.py) ----------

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

    // РСЃРєР»СЋС‡РµРЅРёРµ Р“Р°СѓСЃСЃР° СЃ С‡Р°СЃС‚РёС‡РЅС‹Рј РІС‹Р±РѕСЂРѕРј РІРµРґСѓС‰РµРіРѕ СЌР»РµРјРµРЅС‚Р° + Р·Р°С‰РёС‚Р° РѕС‚ С‚РѕС‡РЅРѕ
    // РЅСѓР»РµРІРѕРіРѕ РІРµРґСѓС‰РµРіРѕ (SPEC: РІРµСЂРЅСѓС‚СЊ РЅРµСѓРґР°С‡Сѓ, РµСЃР»Рё РІРµРґСѓС‰РёР№ == 0 РІ С‚РѕС‡РЅРѕСЃС‚Рё;
    // Сѓ РґРѕРїСѓСЃС‚РёРјС‹С… РґСѓРі РЅРµ СЃСЂР°Р±Р°С‚С‹РІР°РµС‚).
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
                if (Math.Abs(A[r, col]) > Math.Abs(A[piv, col])) piv = r; // РїСЂРё СЂР°РІРµРЅСЃС‚РІРµ СЃРѕС…СЂР°РЅСЏРµС‚СЃСЏ РїРµСЂРІС‹Р№ РјР°РєСЃРёРјСѓРј
            for (int j = col; j <= n; j++)
            { double tmp = A[col, j]; A[col, j] = A[piv, j]; A[piv, j] = tmp; }
            if (A[col, col] == 0.0) return null; // Р·Р°С‰РёС‚Р° РѕС‚ РЅСѓР»РµРІРѕРіРѕ РІРµРґСѓС‰РµРіРѕ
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

    // РњРµС‚РѕРґ РќСЊСЋС‚РѕРЅР°: СЏРєРѕР±РёР°РЅ С†РµРЅС‚СЂР°Р»СЊРЅС‹С… СЂР°Р·РЅРѕСЃС‚РµР№ (eps = 1e-6), РёСЃРєР»СЋС‡РµРЅРёРµ
    // Р“Р°СѓСЃСЃР° РґР»СЏ РїРѕРїСЂР°РІРєРё, Р±СЌРєС‚СЂРµРєРёРЅРі (РґРµР»РёРј РїРѕРїРѕР»Р°Рј, РїРѕРєР° РЅРѕСЂРјР° РѕСЃС‚Р°С‚РєРѕРІ РЅРµ
    // СѓР±С‹РІР°РµС‚, РјР°РєСЃРёРјСѓРј 12 РґРµР»РµРЅРёР№; С…СѓРґС€РµРµ РёР»Рё РЅРµ-РєРѕРЅРµС‡РЅРѕРµ РїСЂРѕР±РЅРѕРµ Р·РЅР°С‡РµРЅРёРµ
    // РѕС‚СЃРµРєР°РµС‚СЃСЏ С‚РµРј Р¶Рµ СЃСЂР°РІРЅРµРЅРёРµРј РЅРѕСЂРј), РѕСЃС‚Р°РЅРѕРІРєР° РїСЂРё ||R||_inf < 1e-10,
    // РјР°РєСЃРёРјСѓРј 60 РёС‚РµСЂР°С†РёР№.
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

    // ---------- Р”РёР°РіРЅРѕСЃС‚РёРєР°: РїР»РѕС‚РЅРѕРµ РїРѕРІС‚РѕСЂРЅРѕРµ РёРЅС‚РµРіСЂРёСЂРѕРІР°РЅРёРµ (С‚Р° Р¶Рµ СЃРµРјР°РЅС‚РёРєР°,
    // С‡С‚Рѕ РІ Python diag.py: РїРѕС€Р°РіРѕРІС‹Р№ СЃСЌРјРїР»РёРЅРі РїРѕ РґСѓРіР°Рј РІ РЅР°С‡Р°Р»Р°С… РёРЅС‚РµСЂРІР°Р»РѕРІ, РѕРґРёРЅ
    // С€Р°Рі RK4 РЅР° РёРЅС‚РµСЂРІР°Р»; N1/N2/N3 = 2000/8000/6000) ----------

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

    // ---------- РќР°РёРІРЅС‹Рµ СЃСЂР°РІРЅРёС‚РµР»СЊРЅС‹Рµ С‚СЂР°РµРєС‚РѕСЂРёРё (С‡РёСЃР»Р° РґР»СЏ РєРЅРёРіРё, Р—РђРњРћР РћР–Р•РќРћ) ----------

    // Р’С‹Р±РµРі РёР· Р·Р°РґР°РЅРЅРѕРіРѕ СЃРѕСЃС‚РѕСЏРЅРёСЏ РґРѕ v = 0 (Р±РёСЃРµРєС†РёСЏ РїРѕ РґР»РёС‚РµР»СЊРЅРѕСЃС‚Рё РІС‹Р±РµРіР°,
    // 80 РёС‚РµСЂР°С†РёР№ -- РёРґРµРЅС‚РёС‡РЅРѕ РїСЂРѕС‚РѕРєРѕР»Сѓ freeze.py).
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

    // Р”РµРјРѕ В«РЅРµРїСЂР°РІРёР»СЊРЅРѕРіРѕ РїРµСЂРµРєР»СЋС‡РµРЅРёСЏВ»: РґРµС‚РµРєС‚РѕСЂ Р·РЅР°РєР° СЃСЂР°Р±Р°С‚С‹РІР°РµС‚ РЅР°
    // РєР°СЃР°С‚РµР»СЊРЅРѕРј РєР°СЃР°РЅРёРё t1 Рё РЅР°С‡РёРЅР°РµС‚ РІС‹Р±РµРі РѕС‚ РЅРµРіРѕ (0.23543 РµРґРёРЅРёС†С‹ С‚РѕРїР»РёРІР°
    // РѕСЃС‚Р°СЋС‚СЃСЏ РЅРµРІРѕСЃС‚СЂРµР±РѕРІР°РЅРЅС‹РјРё); РїРѕС‚РµСЂРё РѕС‚РЅРѕСЃРёС‚РµР»СЊРЅРѕ РѕРїС‚РёРјСѓРјР°.
    private static double NaiveWrongSwitch(double t1, double hStar)
    {
        S x = new S(1.0, 0.0, 1.0);
        L p = new L(0.0, 0.0, 0.0);
        Rk4Arc(ref x, ref p, 0.0, t1, Arc.Bang, (int)(t1 * SPU));
        return hStar - CoastToApogee(x);
    }

    // Р”РµРјРѕ В«bang-РІС‹Р±РµРіВ»: РїРѕР»РЅР°СЏ С‚СЏРіР° РґРѕ РІС‹РіРѕСЂР°РЅРёСЏ С‚РѕРїР»РёРІР° (m = m_f), Р·Р°С‚РµРј
    // РІС‹Р±РµРі; РїРѕР»РЅРѕСЃС‚СЊСЋ РїСЂРѕРїСѓСЃРєР°РµС‚ РѕСЃРѕР±СѓСЋ РґСѓРіСѓ; РїРѕС‚РµСЂРё РѕС‚РЅРѕСЃРёС‚РµР»СЊРЅРѕ РѕРїС‚РёРјСѓРјР°.
    private static double NaiveBangCoast(double hStar)
    {
        double t2s = C * (1.0 - MF) / TMAX; // = 0.05714285714285714, m(t2s) = m_f РІ С‚РѕС‡РЅРѕСЃС‚Рё
        S x = new S(1.0, 0.0, 1.0);
        L p = new L(0.0, 0.0, 0.0);
        Rk4Arc(ref x, ref p, 0.0, t2s, Arc.Bang, (int)(t2s * SPU));
        return hStar - CoastToApogee(x);
    }

    // ---------- РђРЅСЃР°РјР±Р»СЊ + РєРѕРЅС‚СЂРѕР»СЊРЅР°СЏ СЃСѓРјРјР° (SPEC; Р·РµСЂРєР°Р»РёСЂСѓРµС‚ РїСЂРѕС‚РѕРєРѕР» СЂР°Р·Рґ. 2.2) ----------

    // Р Р°РґРёРєР°Р»СЊРЅР°СЏ РѕР±СЂР°С‚РЅР°СЏ РІРµР»РёС‡РёРЅР° РҐР°Р»С‚РѕРЅР° (РґРµС‚РµСЂРјРёРЅРёСЂРѕРІР°РЅРЅРѕ).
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

    // Р РµС€РёС‚СЊ РІСЃРµ СЌР»РµРјРµРЅС‚С‹ Р°РЅСЃР°РјР±Р»СЏ СЃ РїР°СЂР°Р»Р»РµР»РёР·РјРѕРј P. Р­Р»РµРјРµРЅС‚ i СЃС‚Р°СЂС‚СѓРµС‚ РёР·
    // z* + 1e-3*(halton(i,j) - 0.5), j = 1..6 (РѕСЃРЅРѕРІР°РЅРёСЏ 2,3,5,7,11,13); РµСЃР»Рё
    // РјРµС‚РѕРґ РќСЊСЋС‚РѕРЅР° РЅРµ РґРѕСЃС‚РёРіР°РµС‚ 1e-10, РїРѕРІС‚РѕСЂРёС‚СЊ РёР· С‚РѕС‡РЅРѕРіРѕ СЃРѕС€РµРґС€РµРіРѕСЃСЏ РєРѕСЂРЅСЏ
    // (РґРµС‚РµСЂРјРёРЅРёСЂРѕРІР°РЅРЅС‹Р№ Р·Р°РїР°СЃРЅРѕР№ РІР°СЂРёР°РЅС‚). РљРѕРЅС‚СЂРѕР»СЊРЅР°СЏ СЃСѓРјРјР° вЂ” СЃСѓРјРјР°
    // t1+t2+tf+h(tf) РїРѕ СЌР»РµРјРµРЅС‚Р°Рј, РЅР°РєР°РїР»РёРІР°РµС‚СЃСЏ РІ С„РёРєСЃРёСЂРѕРІР°РЅРЅРѕРј РїРѕСЂСЏРґРєРµ
    // РёРЅРґРµРєСЃРѕРІ, РїРѕСЌС‚РѕРјСѓ РїРѕР±Р°Р№С‚РѕРІРѕ СЃРѕРІРїР°РґР°РµС‚ РґР»СЏ Р»СЋР±РѕРіРѕ P.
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
            if (!conv) conv = Newton(zStar, out z, out _); // РґРµС‚РµСЂРјРёРЅРёСЂРѕРІР°РЅРЅС‹Р№ Р·Р°РїР°СЃРЅРѕР№ РІР°СЂРёР°РЅС‚
            if (!conv) { ok[i] = false; return; }
            Residual(z, out _, out _, out _, out _, out S x3, out _);
            parts[i] = z[3] + z[4] + z[5] + x3.H;
            ok[i] = true;
        });
        double checksum = 0.0;
        for (int i = 0; i < EnsembleM; i++)
        {
            if (!ok[i]) throw new InvalidOperationException("СЌР»РµРјРµРЅС‚ Р°РЅСЃР°РјР±Р»СЏ РЅРµ СЃРѕС€С‘Р»СЃСЏ");
            checksum += parts[i];
        }
        return checksum;
    }

    // ---------- Р’С‹С…РѕРґРЅС‹Рµ С„Р°Р№Р»С‹ ----------

    // trajectory.csv: Р·Р°РіРѕР»РѕРІРѕРє t,h,v,m,T,sigma; 2001 СЃС‚СЂРѕРєР° РЅР° СЂР°РІРЅРѕРјРµСЂРЅРѕР№ СЃРµС‚РєРµ
    // РЅР°Рґ [0, tf] (i = 0..2000). РљР°Р¶РґС‹Р№ СЃСЌРјРїР» РїСЂРѕРґРІРёРіР°РµС‚СЃСЏ РѕС‚ РЅР°С‡Р°Р»Р° СЃРІРѕРµР№ РґСѓРіРё
    // С‚РµРј Р¶Рµ С„РёРєСЃРёСЂРѕРІР°РЅРЅС‹Рј С€Р°РіРѕРј RK4 1/SPU (РїРѕСЃР»РµРґРЅРёР№ РґСЂРѕР±РЅС‹Р№ С€Р°Рі СѓРєРѕСЂРѕС‡РµРЅ).
    // Р§РёСЃР»Р° double Р·Р°РїРёСЃС‹РІР°СЋС‚СЃСЏ РІ РёРЅРІР°СЂРёР°РЅС‚РЅРѕР№ РєСѓР»СЊС‚СѓСЂРµ РєСЂР°С‚С‡Р°Р№С€РµР№ РѕР±СЂР°С‚РёРјРѕР№
    // Р·Р°РїРёСЃСЊСЋ.
    private static void WriteTrajectory(string path, double[] z)
    {
        double t1 = z[3], t2 = z[4], tf = z[5];
        const int n = 2000;
        // РќР°С‡Р°Р»СЊРЅС‹Рµ СЃРѕСЃС‚РѕСЏРЅРёСЏ РґСѓРі (РєР°РЅРѕРЅРёС‡РµСЃРєРѕРµ РёРЅС‚РµРіСЂРёСЂРѕРІР°РЅРёРµ РґСѓРі, SPU С€Р°РіРѕРІ РЅР° РµРґРёРЅРёС†Сѓ).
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
                double tEnd = 1.0 / SPU; // РѕРґРёРЅ С„РёРєСЃРёСЂРѕРІР°РЅРЅС‹Р№ С€Р°Рі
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

    // summary.json (РєР»СЋС‡Рё РїРѕ SPEC).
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

    // ---------- РћСЃРЅРѕРІРЅРѕР№ РєРѕРЅРІРµР№РµСЂ ----------

    // ---------------- РїР°СЂР°Р»Р»РµР»СЊРЅС‹Р№ Р°РЅСЃР°РјР±Р»РµРІС‹Р№ Р±РµРЅС‡РјР°СЂРє (speedup_23_csharp_h2.csv) ----------------
    // Р—Р°РїСѓСЃРєР°РµС‚ Р·Р°РјРѕСЂРѕР¶РµРЅРЅС‹Р№ Р°РЅСЃР°РјР±Р»СЊ sec2_3 (RunEnsemble РІС‹С€Рµ) РїСЂРё С‡РёСЃР»Р°С…
    // РІРѕСЂРєРµСЂРѕРІ РёР· РєРѕРјР°РЅРґРЅРѕР№ СЃС‚СЂРѕРєРё Рё РїРёС€РµС‚ РѕРґРЅСѓ CSV-СЃС‚СЂРѕРєСѓ РЅР° РєР°Р¶РґРѕРµ С‡РёСЃР»Рѕ РІ
    // <section>/results/speedup_23_csharp_h2.csv.  РўРѕС‡РЅРѕРµ z* РґРµС‚РµСЂРјРёРЅРёСЂРѕРІР°РЅРЅРѕ
    // СЂРµС€Р°РµС‚СЃСЏ Р·Р°РЅРѕРІРѕ РёР· С‚РѕРіРѕ Р¶Рµ Р—РђРњРћР РћР–Р•РќРќРћР“Рћ СЃС‚Р°СЂС‚Р°, С‡С‚Рѕ Рё РІ Main.
    // РџСЂРѕС‚РѕРєРѕР» (Р·Р°РјРѕСЂРѕР¶РµРЅРЅС‹Р№, РєР°Рє РІ Main): РЅРµС‚Р°Р№РјРёСЂРѕРІР°РЅРЅС‹Р№ СЂРµС„РµСЂРµРЅСЃРЅС‹Р№
    // РїСЂРѕС…РѕРґ РїСЂРё РѕРґРЅРѕРј РІРѕСЂРєРµСЂРµ СЃР»СѓР¶РёС‚ РёСЃС‚РѕС‡РЅРёРєРѕРј РєРѕРЅС‚СЂРѕР»СЊРЅРѕР№ СЃСѓРјРјС‹; Р·Р°С‚РµРј
    // РґР»СЏ РєР°Р¶РґРѕРіРѕ С‡РёСЃР»Р° РІРѕСЂРєРµСЂРѕРІ РѕРґРёРЅ РЅРµС‚Р°Р№РјРёСЂРѕРІР°РЅРЅС‹Р№ СЂР°Р·РѕРіСЂРµРІРѕС‡РЅС‹Р№ РїСЂРѕС…РѕРґ
    // Рё С‚СЂРё С‚Р°Р№РјРёСЂРѕРІР°РЅРЅС‹С… РїРѕРІС‚РѕСЂРµРЅРёСЏ СЃ РїСЂРѕРІРµСЂРєРѕР№ РїРѕР±РёС‚РѕРІРѕР№ РёРґРµРЅС‚РёС‡РЅРѕСЃС‚Рё
    // РєРѕРЅС‚СЂРѕР»СЊРЅРѕР№ СЃСѓРјРјС‹ СЂРµС„РµСЂРµРЅСЃСѓ; РјРµРґРёР°РЅР° = СЃСЂРµРґРЅРёР№ РёР· 3 Р·Р°РјРµСЂРѕРІ.  Р§РёСЃР»Р°
    // РІРѕСЂРєРµСЂРѕРІ вЂ” РїСЂРѕРёР·РІРѕР»СЊРЅС‹Рµ РїРѕР»РѕР¶РёС‚РµР»СЊРЅС‹Рµ С†РµР»С‹Рµ (РЅРµСЃРєРѕР»СЊРєРѕ РјРѕР¶РЅРѕ РїРµСЂРµР±СЂР°С‚СЊ
    // Р·Р° РѕРґРёРЅ Р·Р°РїСѓСЃРє); СЃС‚РѕР»Р±РµС† speedup РїРµСЂРµСЃС‡РёС‚С‹РІР°РµС‚СЃСЏ РѕС‚РЅРѕСЃРёС‚РµР»СЊРЅРѕ
    // СЃРѕС…СЂР°РЅС‘РЅРЅРѕР№ РјРµРґРёР°РЅС‹ workers = 1, РїРѕСЌС‚РѕРјСѓ СЃРЅР°С‡Р°Р»Р° Р·Р°РїСѓСЃС‚РёС‚Рµ
    // workers = 1.  РџСѓС‚СЊ main Р±РµР· Р°СЂРіСѓРјРµРЅС‚РѕРІ РЅРµ РёР·РјРµРЅС‘РЅ.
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
        string csv = Path.Combine(dir.Parent.FullName, "results", "speedup_23_csharp_h2.csv" );

        // 1) Р±Р°Р·РѕРІРѕРµ СЂРµС€РµРЅРёРµ 6x6 РёР· Р—РђРњРћР РћР–Р•РќРќРћР“Рћ РґРµС‚РµСЂРјРёРЅРёСЂРѕРІР°РЅРЅРѕРіРѕ СЃС‚Р°СЂС‚Р° (РєР°Рє РІ Main)
        double[] z0 = { -1.0, -0.2, 0.0, 0.03, 0.075, 0.19 };
        if (!Newton(z0, out double[] z, out _))
            throw new InvalidOperationException("РќСЊСЋС‚РѕРЅ Р±Р°Р·РѕРІРѕР№ Р·Р°РґР°С‡Рё РЅРµ СЃРѕС€С‘Р»СЃСЏ");
        // РЅРµС‚Р°Р№РјРёСЂРѕРІР°РЅРЅС‹Р№ СЂРµС„РµСЂРµРЅСЃРЅС‹Р№ РїСЂРѕС…РѕРґ: РёСЃС‚РѕС‡РЅРёРє РєРѕРЅС‚СЂРѕР»СЊРЅРѕР№ СЃСѓРјРјС‹ (Р·Р°РјРѕСЂРѕР¶РµРЅРЅС‹Р№ РїСЂРѕС‚РѕРєРѕР»)
        double refr = RunEnsemble(1, z);
        Console.WriteLine("РєРѕРЅС‚СЂРѕР»СЊРЅР°СЏ СЃСѓРјРјР° ref = " + refr.ToString("F11", Inv));

        foreach (int w in ps)
        {
            RunEnsemble(w, z);                         // РЅРµС‚Р°Р№РјРёСЂРѕРІР°РЅРЅС‹Р№ СЂР°Р·РѕРіСЂРµРІРѕС‡РЅС‹Р№ РїСЂРѕС…РѕРґ (Р·Р°РјРѕСЂРѕР¶РµРЅРЅС‹Р№ РїСЂРѕС‚РѕРєРѕР»)
            var times = new List<double>();
            for (int rep = 0; rep < 3; rep++)
            {
                var sw = Stopwatch.StartNew();
                double cks = RunEnsemble(w, z);
                sw.Stop();
                times.Add(sw.Elapsed.TotalSeconds);
                if (cks != refr)
                    throw new InvalidOperationException("РєРѕРЅС‚СЂРѕР»СЊРЅР°СЏ СЃСѓРјРјР° РЅРµ РїРѕР±РёС‚РѕРІРѕ РёРґРµРЅС‚РёС‡РЅР° РїРѕ С‡РёСЃР»Р°Рј РІРѕСЂРєРµСЂРѕРІ");
            }
            times.Sort();
            Console.WriteLine(string.Format(Inv, "workers={0} РєРѕРЅС‚СЂРѕР»СЊРЅР°СЏ СЃСѓРјРјР°={1:F11} СЃРµРєСѓРЅРґС‹={2}", w, refr,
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

        // 1) Р‘Р°Р·РѕРІРѕРµ СЂРµС€РµРЅРёРµ 6x6 РёР· Р—РђРњРћР РћР–Р•РќРќРћР“Рћ РґРµС‚РµСЂРјРёРЅРёСЂРѕРІР°РЅРЅРѕРіРѕ СЃС‚Р°СЂС‚Р° (Р±РµР· Р»РµСЃРµРЅРєРё).
        double[] z0 = { -1.0, -0.2, 0.0, 0.03, 0.075, 0.19 };
        if (!Newton(z0, out double[] z, out int baseIters))
            throw new InvalidOperationException("Р±Р°Р·РѕРІС‹Р№ РјРµС‚РѕРґ РќСЊСЋС‚РѕРЅР° РЅРµ СЃРѕС€С‘Р»СЃСЏ");
        double[] baseR = Residual(z, out S x1, out L p1, out S x2, out L p2, out S x3, out L p3);
        if (NormInf(baseR) >= 1e-10)
            throw new InvalidOperationException("Р±Р°Р·РѕРІС‹Рµ РѕСЃС‚Р°С‚РєРё РІС‹С€Рµ РґРѕРїСѓСЃРєР°");
        double hStar = x3.H, t1 = z[3], t2 = z[4], tf = z[5];
        double vBurn = x2.V;
        double tsEntry = TSing(x1.H, x1.V, x1.M);
        double tsExit = TSing(x2.H, x2.V, x2.M);

        // 2) Р”РёР°РіРЅРѕСЃС‚РёРєР°: РїР»РѕС‚РЅРѕРµ РїРѕРІС‚РѕСЂРЅРѕРµ РёРЅС‚РµРіСЂРёСЂРѕРІР°РЅРёРµ, max|H| Рё max|sigma| РїРѕ РґСѓРіР°Рј.
        Diagnostics(z, out double[] maxHPerArc, out double maxSigBang, out double maxSigSing, out double maxSigCoast);
        double maxH = Math.Max(maxHPerArc[0], Math.Max(maxHPerArc[1], maxHPerArc[2]));

        // 3) РќР°РёРІРЅС‹Рµ СЃСЂР°РІРЅРёС‚РµР»СЊРЅС‹Рµ С‚СЂР°РµРєС‚РѕСЂРёРё (С‡РёСЃР»Р° РґР»СЏ РєРЅРёРіРё).
        double lossWrong = NaiveWrongSwitch(t1, hStar);
        double lossBC = NaiveBangCoast(hStar);

        // РџСЂРѕРІРµСЂРєР° Р·Р°РјРѕСЂРѕР¶РµРЅРЅС‹С… Р·РЅР°С‡РµРЅРёР№ (РєСЂРёС‚РµСЂРёРё РїСЂРёС‘РјРєРё SPEC; 12-СЏ С†РёС„СЂР° РјРѕР¶РµС‚
        // РѕС‚Р»РёС‡Р°С‚СЊСЃСЏ РЅР° +-1 С‚РѕР»СЊРєРѕ РёР·-Р·Р° СЂР°Р·Р»РёС‡РёР№ ulp РІ libm).
        if (Math.Abs(hStar - 1.012836918319) > 1e-9) throw new InvalidOperationException("h* РѕС‚РєР»РѕРЅСЏРµС‚СЃСЏ РѕС‚ Р·Р°РјРѕСЂРѕР¶РµРЅРЅРѕРіРѕ Р·РЅР°С‡РµРЅРёСЏ");
        if (Math.Abs(t1 - 0.023509684043) > 1e-9) throw new InvalidOperationException("t1 РѕС‚РєР»РѕРЅСЏРµС‚СЃСЏ РѕС‚ Р·Р°РјРѕСЂРѕР¶РµРЅРЅРѕРіРѕ Р·РЅР°С‡РµРЅРёСЏ");
        if (Math.Abs(t2 - 0.072670743441) > 1e-9) throw new InvalidOperationException("t2 РѕС‚РєР»РѕРЅСЏРµС‚СЃСЏ РѕС‚ Р·Р°РјРѕСЂРѕР¶РµРЅРЅРѕРіРѕ Р·РЅР°С‡РµРЅРёСЏ");
        if (Math.Abs(tf - 0.198856262104) > 1e-9) throw new InvalidOperationException("tf РѕС‚РєР»РѕРЅСЏРµС‚СЃСЏ РѕС‚ Р·Р°РјРѕСЂРѕР¶РµРЅРЅРѕРіРѕ Р·РЅР°С‡РµРЅРёСЏ");
        if (!(maxH < 1e-9)) throw new InvalidOperationException("max|H| СЃР»РёС€РєРѕРј РІРµР»РёРє");
        if (!(maxSigSing < 1e-9)) throw new InvalidOperationException("max|sigma| РЅР° РѕСЃРѕР±РѕР№ РґСѓРіРµ СЃР»РёС€РєРѕРј РІРµР»РёРє");
        if (!(maxSigCoast > 0.0)) throw new InvalidOperationException("sigma РґРѕР»Р¶РЅР° Р±С‹С‚СЊ РїРѕР»РѕР¶РёС‚РµР»СЊРЅРѕР№ РЅР° РґСѓРіРµ РІС‹Р±РµРіР°");

        // 4) РњРµС‚РєРё stdout РїРѕ SPEC (С‚РѕС‡РЅС‹Рµ С„РѕСЂРјР°С‚С‹).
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

        // 5) РџР°СЂР°Р»Р»РµР»СЊРЅС‹Р№ Р°РЅСЃР°РјР±Р»СЊ + РїСЂРѕС‚РѕРєРѕР» Р·Р°РјРµСЂРѕРІ: P РёР· {1, 2, 4, 8}, СЂР°Р·РѕРіСЂРµРІ +
        // 3 РїРѕРІС‚РѕСЂРµРЅРёСЏ, РјРµРґРёР°РЅРЅРѕРµ РІСЂРµРјСЏ; РєРѕРЅС‚СЂРѕР»СЊРЅР°СЏ СЃСѓРјРјР° РїРѕР±Р°Р№С‚РѕРІРѕ СЃРѕРІРїР°РґР°РµС‚ РґР»СЏ РІСЃРµС… P.
        int[] ps = { 1, 2, 4, 8 };
        double[] medianSec = new double[ps.Length];
        double checksum0 = double.NaN;
        for (int pi = 0; pi < ps.Length; pi++)
        {
            RunEnsemble(ps[pi], z);                 // СЂР°Р·РѕРіСЂРµРІ (Рё РїРµСЂРІР°СЏ РєРѕРЅС‚СЂРѕР»СЊРЅР°СЏ СЃСѓРјРјР°)
            double[] reps = new double[3];
            for (int rep = 0; rep < 3; rep++)
            {
                var sw = Stopwatch.StartNew();
                double cks = RunEnsemble(ps[pi], z);
                sw.Stop();
                reps[rep] = sw.Elapsed.TotalSeconds;
                if (double.IsNaN(checksum0)) checksum0 = cks;
                else if (cks != checksum0)
                    throw new InvalidOperationException("РєРѕРЅС‚СЂРѕР»СЊРЅР°СЏ СЃСѓРјРјР° РЅРµ СЃРѕРІРїР°РґР°РµС‚ РїРѕР±Р°Р№С‚РѕРІРѕ РґР»СЏ СЂР°Р·РЅС‹С… P");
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

        // 6) Р’С‹С…РѕРґРЅС‹Рµ С„Р°Р№Р»С‹ (СЂСЏРґРѕРј СЃ РїСЂРѕРµРєС‚РѕРј, С‚.Рµ. РІ С‚РµРєСѓС‰РµРј РєР°С‚Р°Р»РѕРіРµ).
        WriteTrajectory(Path.Combine(Directory.GetCurrentDirectory(), "trajectory_h2.csv"), z);
        WriteSummary(Path.Combine(Directory.GetCurrentDirectory(), "summary_h2.json"), hStar, z,
                      vBurn, tsEntry, tsExit, maxH, maxSigBang, maxSigSing, maxSigCoast,
                      checksum, medianSec);
        return 0;
    }
}
