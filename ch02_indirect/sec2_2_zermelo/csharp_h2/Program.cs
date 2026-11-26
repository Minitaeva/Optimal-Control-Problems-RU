// Р­С‚Р°Р»РѕРЅРЅР°СЏ СЂРµР°Р»РёР·Р°С†РёСЏ РЅР°РІРёРіР°С†РёРё Р¦РµСЂРјРµР»Рѕ (РіР»Р°РІР° РєРЅРёРіРё, СЂР°Р·Рґ. 2.2).
// РњРёРЅРёРјР°Р»СЊРЅРѕРµ РІСЂРµРјСЏ СЃ РѕРіСЂР°РЅРёС‡РµРЅРЅРѕР№ СЃРєРѕСЂРѕСЃС‚СЊСЋ РїРѕРІРѕСЂРѕС‚Р° РІ РѕРґРЅРѕСЂРѕРґРЅРѕРј РїРѕРїРµСЂРµС‡РЅРѕРј
// С‚РµС‡РµРЅРёРё, РЅРµРїСЂСЏРјРѕР№ РјРµС‚РѕРґ.
//
// РљР°РЅРѕРЅРёС‡РµСЃРєР°СЏ С„РѕСЂРјСѓР»РёСЂРѕРІРєР° РјРµС‚РѕРґР° СЃС‚СЂРµР»СЊР±С‹ (SPEC_CANONICAL.md, Р·Р°РјРµРЅСЏРµС‚ СЂР°Р·РґРµР» 1
// С„Р°Р№Р»Р° SPEC.md): РЅРµРёР·РІРµСЃС‚РЅС‹Рµ z = (c, s, q, t_s, T); РєСЂРµР№СЃРµСЂСЃРєРёР№ СѓС‡Р°СЃС‚РѕРє РЇР’Р›РЇР•РўРЎРЇ
// РћРЎРћР‘Р«Рњ (pth == 0), Р° СЃС‚С‹Рє РєР°СЃР°С‚РµР»СЊРЅС‹Р№, РїРѕСЌС‚РѕРјСѓ СЃРёСЃС‚РµРјР° СЃС‚СЂРµР»СЊР±С‹ РёСЃРїРѕР»СЊР·СѓРµС‚
// СѓСЃР»РѕРІРёСЏ РЅР° СЃС‚С‹РєРµ
//     R3 = pth(t_s) = 0,  R4 = pthdot(t_s) = v (c sin(theta_s) - s cos(theta_s)) = 0
// РІРјРµСЃС‚Рµ СЃ РѕСЃС‚Р°С‚РєР°РјРё РЅР° РєРѕРЅС†Р°С… Рё СѓСЃР»РѕРІРёРµРј СЃРІРѕР±РѕРґРЅРѕРіРѕ РєРѕРЅРµС‡РЅРѕРіРѕ РІСЂРµРјРµРЅРё H(T) = 0.
// Р­С‚Р° СЃРёСЃС‚РµРјР° 5x5 РіР»Р°РґРєР°СЏ: С„Р°Р·Р° РїРѕРІРѕСЂРѕС‚Р° РёРЅС‚РµРіСЂРёСЂСѓРµС‚СЃСЏ СЃ РџРћРЎРўРћРЇРќРќР«Рњ СѓРїСЂР°РІР»РµРЅРёРµРј
// u_turn = -sign(q) (РІ РѕРїС‚РёРјСѓРјРµ pth СЃРѕС…СЂР°РЅСЏРµС‚ Р·РЅР°Рє Рё Р»РёС€СЊ РєР°СЃР°РµС‚СЃСЏ РЅСѓР»СЏ РІ t_s,
// РїРѕСЌС‚РѕРјСѓ РІРЅСѓС‚СЂРё РїРѕРІРѕСЂРѕС‚Р° РѕР±СЂР°Р±РѕС‚РєР° СЃРѕР±С‹С‚РёР№ РЅРµ РЅСѓР¶РЅР°), Р° РєСЂРµР№СЃРµСЂСЃРєРёР№ СѓС‡Р°СЃС‚РѕРє
// РїСЂРѕРґРІРёРіР°РµС‚ x, y РђРќРђР›РРўРР§Р•РЎРљР РїСЂРё theta_s = theta(t_s).  РќР°РїСЂР°РІР»РµРЅРёРµ РїРѕРІРѕСЂРѕС‚Р°
// СЃРѕРіР»Р°СЃРѕРІР°РЅРѕ СЃРѕ Р·РЅР°РєРѕРј (theta*_analytic - theta_i) С‡РµСЂРµР· Р»РµСЃРµРЅРєСѓ РЅР°С‡Р°Р»СЊРЅС‹С…
// РїСЂРёР±Р»РёР¶РµРЅРёР№.
//
// РСЃРїРѕР»СЊР·СѓРµС‚СЃСЏ С‚РѕР»СЊРєРѕ BCL; РІРµСЃСЊ РІС‹РІРѕРґ РЅРµР·Р°РІРёСЃРёРј РѕС‚ Р»РѕРєР°Р»Рё (РёРЅРІР°СЂРёР°РЅС‚РЅР°СЏ РєСѓР»СЊС‚СѓСЂР°).
// Р”РµС‚РµСЂРјРёРЅРёР·Рј: РЅРёРєР°РєРёС… СЃР»СѓС‡Р°Р№РЅС‹С… РІРµР»РёС‡РёРЅ; Р°РЅСЃР°РјР±Р»СЊ РёСЃРїРѕР»СЊР·СѓРµС‚ Halton(2,3) СЃ СЂСѓС‡РЅС‹Рј
// РІС‹С‡РёСЃР»РµРЅРёРµРј СЂР°РґРёРєР°Р»СЊРЅРѕР№ РѕР±СЂР°С‚РЅРѕР№ РІРµР»РёС‡РёРЅС‹, Р° РєРѕРЅС‚СЂРѕР»СЊРЅР°СЏ СЃСѓРјРјР° РЅР°РєР°РїР»РёРІР°РµС‚СЃСЏ
// РІ С„РёРєСЃРёСЂРѕРІР°РЅРЅРѕРј РїРѕСЂСЏРґРєРµ РёРЅРґРµРєСЃРѕРІ, РїРѕСЌС‚РѕРјСѓ РїРѕР±Р°Р№С‚РѕРІРѕ СЃРѕРІРїР°РґР°РµС‚ РґР»СЏ Р»СЋР±РѕРіРѕ
// С‡РёСЃР»Р° РїРѕС‚РѕРєРѕРІ P.

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Threading.Tasks;

internal static class Program
{
    // РљРѕРЅСЃС‚Р°РЅС‚С‹ Р·Р°РґР°С‡Рё (SPEC).
    private const double Vel = 5.0;    // СЃРєРѕСЂРѕСЃС‚СЊ Р°РїРїР°СЂР°С‚Р° РѕС‚РЅРѕСЃРёС‚РµР»СЊРЅРѕ РІРѕРґС‹
    private const double Flow = 2.0;   // СЃРєРѕСЂРѕСЃС‚СЊ РїРѕРїРµСЂРµС‡РЅРѕРіРѕ С‚РµС‡РµРЅРёСЏ +y
    private const double Omega = 0.5;  // РїСЂРµРґРµР»СЊРЅР°СЏ СЃРєРѕСЂРѕСЃС‚СЊ РїРѕРІРѕСЂРѕС‚Р° |thetadot| = omega
    private const double ThI = 0.3;    // РЅР°С‡Р°Р»СЊРЅС‹Р№ РєСѓСЂСЃ theta(0)
    private const double H = 0.01;     // С„РёРєСЃРёСЂРѕРІР°РЅРЅС‹Р№ С€Р°Рі Р СѓРЅРіРµвЂ”РљСѓС‚С‚С‹ 4-РіРѕ РїРѕСЂСЏРґРєР°

    private const int EnsembleM = 64;
    private static readonly CultureInfo Inv = CultureInfo.InvariantCulture;

    // Р РµР·СѓР»СЊС‚Р°С‚ С„Р°Р·С‹ РїРѕРІРѕСЂРѕС‚Р° (Р СѓРЅРіРµвЂ”РљСѓС‚С‚Р° 4-РіРѕ РїРѕСЂСЏРґРєР°, С„РёРєСЃРёСЂРѕРІР°РЅРЅС‹Р№ С€Р°Рі,
    // РїРѕСЃР»РµРґРЅРёР№ С€Р°Рі СѓРєРѕСЂРѕС‡РµРЅ).
    private struct TurnResult
    {
        public double X, Y, Th, Pth, MaxH;
        public TurnResult(double x, double y, double th, double pth, double maxH)
        { X = x; Y = y; Th = th; Pth = pth; MaxH = maxH; }
    }

    // РЈРїСЂР°РІР»РµРЅРёРµ РІРѕ РІСЂРµРјСЏ РїРѕРІРѕСЂРѕС‚Р°: u = -sign(q), q = pth(0) (РїРѕСЃС‚РѕСЏРЅРЅРѕРµ: РІ РѕРїС‚РёРјСѓРјРµ
    // pth СЃРѕС…СЂР°РЅСЏРµС‚ Р·РЅР°Рє Рё Р»РёС€СЊ РєР°СЃР°РµС‚СЃСЏ РЅСѓР»СЏ РЅР° СЃС‚С‹РєРµ).
    private static double UTurn(double q) => q >= 0.0 ? -1.0 : 1.0;

    // РџСЂР°РІР°СЏ С‡Р°СЃС‚СЊ: xdot, ydot, thetadot, pthdot.
    private static (double, double, double, double) Deriv(double th, double c, double s, double u)
    {
        double dth = Omega * u;
        double pthdot = Vel * (c * Math.Sin(th) - s * Math.Cos(th));
        return (Vel * Math.Cos(th), Vel * Math.Sin(th) + Flow, dth, pthdot);
    }

    // РРЅС‚РµРіСЂРёСЂРѕРІР°РЅРёРµ С„Р°Р·С‹ РїРѕРІРѕСЂРѕС‚Р° РЅР° [0, ts] РјРµС‚РѕРґРѕРј Р СѓРЅРіРµвЂ”РљСѓС‚С‚С‹ 4-РіРѕ РїРѕСЂСЏРґРєР°,
    // С€Р°Рі H (РїРѕСЃР»РµРґРЅРёР№ С€Р°Рі СѓРєРѕСЂРѕС‡РµРЅ).  |H(t)| СЃСЌРјРїР»РёСЂСѓРµС‚СЃСЏ РєР°Р¶РґС‹Рµ 10 С€Р°РіРѕРІ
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

    // РџРѕР»РЅС‹Р№ РІРµРєС‚РѕСЂ РѕСЃС‚Р°С‚РєРѕРІ R(z) Рё РґРёР°РіРЅРѕСЃС‚РёРєР°.  z = (c, s, q, t_s, T).
    // Р¤Р°Р·Р° 2 (РєСЂРµР№СЃРµСЂСЃРєРёР№ СѓС‡Р°СЃС‚РѕРє, pth == 0) РїСЂРѕРґРІРёРіР°РµС‚ x, y Р°РЅР°Р»РёС‚РёС‡РµСЃРєРё РїСЂРё theta_s.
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
            r.Pth,                                                            // R3: СЃС‚С‹Рє, sigma(t_s) = 0
            Vel * (c * Math.Sin(r.Th) - s * Math.Cos(r.Th)),                  // R4: РєР°СЃР°РЅРёРµ, sigma_dot(t_s) = 0
            1.0 + c * Vel * Math.Cos(r.Th) + s * (Vel * Math.Sin(r.Th) + Flow) // R5: H(T) = 0
        };
    }

    // РњРµС‚РѕРґ РќСЊСЋС‚РѕРЅР° 5x5: СЏРєРѕР±РёР°РЅ С†РµРЅС‚СЂР°Р»СЊРЅС‹РјРё СЂР°Р·РЅРѕСЃС‚СЏРјРё (eps = 1e-6; РєР°Р¶РґС‹Р№
    // РїСЂРѕР±РЅС‹Р№ СЂР°СЃС‡С‘С‚ вЂ” РѕРґРЅРѕ РїРѕР»РЅРѕРµ РґРµС‚РµСЂРјРёРЅРёСЂРѕРІР°РЅРЅРѕРµ РІС‹С‡РёСЃР»РµРЅРёРµ С‚СЂР°РµРєС‚РѕСЂРёРё),
    // СЂРѕСЃС…РѕРґРѕРІР°РЅРёРµ (С€Р°Рі РґРµР»РёС‚СЃСЏ РїРѕРїРѕР»Р°Рј, РїРѕРєР° РЅРѕСЂРјР° РѕСЃС‚Р°С‚РєРѕРІ РЅРµ СѓР±С‹РІР°РµС‚, РЅРµ Р±РѕР»РµРµ
    // 12 РґРµР»РµРЅРёР№), РѕСЃС‚Р°РЅРѕРІРєР° РїСЂРё ||R||_inf < 1e-10, РјР°РєСЃРёРјСѓРј 60 РёС‚РµСЂР°С†РёР№.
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
            // РћРіСЂР°РЅРёС‡РёС‚РµР»СЊ РґРѕРїСѓСЃС‚РёРјРѕСЃС‚Рё РїСЂРѕР±РЅС‹С… С€Р°РіРѕРІ (Р·Р°РґРѕРєСѓРјРµРЅС‚РёСЂРѕРІР°РЅРЅР°СЏ Р·Р°С‰РёС‚Р°):
            // РїСЂР°РІРёР»Рѕ РїСЂРёС‘РјРєРё С‚СЂРµР±СѓРµС‚ 0 < t_s < T, РїРѕСЌС‚РѕРјСѓ РїСЂРѕР±РЅС‹Рµ С‚РѕС‡РєРё РІРЅРµ
            // С‰РµРґСЂРѕР№ РґРѕРїСѓСЃС‚РёРјРѕР№ РѕР±Р»Р°СЃС‚Рё РґРµР»СЏС‚СЃСЏ РїРѕРїРѕР»Р°Рј РІРјРµСЃС‚Рѕ РёРЅС‚РµРіСЂРёСЂРѕРІР°РЅРёСЏ;
            // РЅР° СЃС…РѕРґРёРјРѕСЃС‚СЊ СЂРµР·СѓР»СЊС‚Р°С‚Р° СЌС‚Рѕ РЅРµ РІР»РёСЏРµС‚.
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

    // РњРµС‚РѕРґ Р“Р°СѓСЃСЃР° СЃ С‡Р°СЃС‚РёС‡РЅС‹Рј РІС‹Р±РѕСЂРѕРј РІРµРґСѓС‰РµРіРѕ СЌР»РµРјРµРЅС‚Р°; null РїСЂРё (РїРѕС‡С‚Рё)
    // РІС‹СЂРѕР¶РґРµРЅРЅРѕР№ СЃРёСЃС‚РµРјРµ.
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

    // ---------- РђРЅР°Р»РёС‚РёС‡РµСЃРєРёР№ СЌС‚Р°Р»РѕРЅ (СЂР°Р·РґРµР» 2 SPEC.md, СЃ СѓС‡С‘С‚РѕРј РІРµС‚РІРµР№) ----------
    // g(theta*) РїСЂРё С„РёРєСЃРёСЂРѕРІР°РЅРЅРѕР№ РІРµС‚РІРё РїРѕРІРѕСЂРѕС‚Р° om = +/- Omega (РґРѕР»Р¶РЅРѕ Р±С‹С‚СЊ
    // t_s = (th - ThI)/om >= 0 Рё РІСЂРµРјСЏ РєСЂРµР№СЃРµСЂР° tau >= 0); NaN, РµСЃР»Рё РІРµС‚РІСЊ
    // РЅРµРґРѕРїСѓСЃС‚РёРјР°.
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

    // РЎРєР°Р»СЏСЂРЅС‹Р№ РєРѕСЂРµРЅСЊ g(theta*) = 0 РЅР° (-pi/2 + 1e-6, pi/2 - 1e-6): РіСЂСѓР±С‹Р№ РїРѕРёСЃРє
    // РїРµСЂРІРѕР№ СЃРјРµРЅС‹ Р·РЅР°РєР°, Р·Р°С‚РµРј СЃС‚СЂР°С…РѕРІР°РЅРЅС‹Р№ Р±РёСЃРµРєС†РёРѕРЅРЅС‹Р№ РјРµС‚РѕРґ РќСЊСЋС‚РѕРЅР°
    // (РґРѕРїСѓСЃРє |g| < 1e-13).
    // Р’РѕР·РІСЂР°С‰Р°РµС‚ (theta*, T_analytic, t_s) РёР»Рё null, РµСЃР»Рё РґРѕРїСѓСЃС‚РёРјРѕРіРѕ РєРѕСЂРЅСЏ РЅРµС‚.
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
        // Р”Р°РЅРЅС‹Рµ РІРµС‚РІРё СЃРѕС€РµРґС€РµРіРѕСЃСЏ РєРѕСЂРЅСЏ.
        double om = BranchOm(th);
        double ts = (th - ThI) / om;
        if (ts < 0.0) return null;
        double xt = (Vel / om) * (Math.Sin(th) - Math.Sin(ThI));
        double tau = (x1 - xt) / (Vel * Math.Cos(th));
        if (tau < 0.0 || Math.Cos(th) <= 0.0) return null;
        return (th, ts + tau, ts);
    }

    // Р’С‹Р±РѕСЂ РІРµС‚РІРё: РїРѕРІРѕСЂРѕС‚ РІРІРµСЂС… (om = +Omega) РїСЂРё theta* > theta_i, РёРЅР°С‡Рµ РІРЅРёР·.
    private static double BranchOm(double th) => th > ThI ? Omega : -Omega;

    // ---------- РљРѕРЅРІРµР№РµСЂ РѕРґРЅРѕР№ С†РµР»Рё ----------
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
        if (an == null) throw new InvalidOperationException("С†РµР»СЊ РЅРµРґРѕСЃС‚РёР¶РёРјР°: Р°РЅР°Р»РёС‚РёС‡РµСЃРєРёР№ РєРѕСЂРµРЅСЊ РЅРµ РЅР°Р№РґРµРЅ");
        double tha = an.Value.Item1, tan = an.Value.Item2, tsan = an.Value.Item3;
        double mu = -1.0 / (Vel + Flow * Math.Sin(tha));
        double sgn = tha > ThI ? 1.0 : -1.0;

        // Р”РµС‚РµСЂРјРёРЅРёСЂРѕРІР°РЅРЅР°СЏ Р»РµСЃРµРЅРєР° РЅР°С‡Р°Р»СЊРЅС‹С… РїСЂРёР±Р»РёР¶РµРЅРёР№ (SPEC_CANONICAL.md);
        // РїСЂРёРЅРёРјР°СЋС‚СЃСЏ СЃРѕС€РµРґС€РёРµСЃСЏ РєРѕСЂРЅРё СЃ 0 < t_s < T Рё cos(theta_s) > 0;
        // РµСЃР»Рё СЃС…РѕРґСЏС‚СЃСЏ РЅРµСЃРєРѕР»СЊРєРѕ вЂ” Р±РµСЂС‘С‚СЃСЏ РјРёРЅРёРјР°Р»СЊРЅРѕРµ T.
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
        if (best == null) throw new InvalidOperationException("РјРµС‚РѕРґ РќСЊСЋС‚РѕРЅР° РЅРµ СЃРѕС€С‘Р»СЃСЏ РЅРё РёР· РѕРґРЅРѕРіРѕ РЅР°С‡Р°Р»СЊРЅРѕРіРѕ РїСЂРёР±Р»РёР¶РµРЅРёСЏ");
        return best;
    }

    // Р Р°РґРёРєР°Р»СЊРЅР°СЏ РѕР±СЂР°С‚РЅР°СЏ РІРµР»РёС‡РёРЅР° РҐР°Р»С‚РѕРЅР° (РґРµС‚РµСЂРјРёРЅРёСЂРѕРІР°РЅРЅРѕ; РѕСЃРЅРѕРІР°РЅРёСЏ 2 Рё 3
    // РґР»СЏ Р°РЅСЃР°РјР±Р»СЏ).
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

    // Р РµС€Р°РµС‚ РІСЃРµ С‡Р»РµРЅС‹ Р°РЅСЃР°РјР±Р»СЏ СЃ РїР°СЂР°Р»Р»РµР»РёР·РјРѕРј P.  Р’РѕР·РІСЂР°С‰Р°РµС‚ РєРѕРЅС‚СЂРѕР»СЊРЅСѓСЋ СЃСѓРјРјСѓ
    // (СЃСѓРјРјР° T_i + 0.01 t_s,i + 0.001 theta*_i РїРѕ СЂРµС€С‘РЅРЅС‹Рј, РЅРµСЃРєРёРїРЅСѓС‚С‹Рј С‡Р»РµРЅР°Рј) Рё
    // С‡РёСЃР»Рѕ РЅРµСЃРєРёРїРЅСѓС‚С‹С… (РЅРµРґРѕСЃС‚РёР¶РёРјС‹С…) С‡Р»РµРЅРѕРІ.  Р РµР·СѓР»СЊС‚Р°С‚С‹ РїРёС€СѓС‚СЃСЏ РІ РјР°СЃСЃРёРІС‹ РїРѕ
    // РёРЅРґРµРєСЃР°Рј, РїРѕСЌС‚РѕРјСѓ РїРѕСЂСЏРґРѕРє РєРѕРЅС‚СЂРѕР»СЊРЅРѕР№ СЃСѓРјРјС‹ РЅРµ Р·Р°РІРёСЃРёС‚ РѕС‚ P.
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
        Console.WriteLine(string.Format(Inv, "|pth(T)|     = {0:0.0e+00}", 0.0)); // pth == 0 РЅР° РєСЂРµР№СЃРµСЂСЃРєРѕРј СѓС‡Р°СЃС‚РєРµ
        Console.WriteLine(string.Format(Inv, "T_analytic   = {0:G12}   (Р·Р°РјРєРЅСѓС‚Р°СЏ Р°РЅР°Р»РёС‚РёС‡РµСЃРєР°СЏ РїСЂРѕРІРµСЂРєР°)", r.TAn));
        Console.WriteLine(string.Format(Inv, "|T-T_analytic| = {0:0.0e+00}", Math.Abs(r.Z[4] - r.TAn)));
    }

    // РџСЂРѕРІРµСЂРєРё РїРѕ СЂР°Р·РґРµР»Сѓ 6 SPEC РґР»СЏ РѕРґРЅРѕР№ С†РµР»Рё.
    private static void Verify(TargetResult r)
    {
        if (!(Math.Abs(r.Res[0]) < 1e-9 && Math.Abs(r.Res[1]) < 1e-9))
            throw new InvalidOperationException("РѕСЃС‚Р°С‚РєРё РЅР° РєРѕРЅС†Р°С… СЃР»РёС€РєРѕРј РІРµР»РёРєРё");
        if (!(r.MaxH < 1e-8)) throw new InvalidOperationException("max|H(t)| СЃР»РёС€РєРѕРј РІРµР»РёРє");
        if (!(Math.Abs(r.Z[4] - r.TAn) < 1e-8 && Math.Abs(r.Ths - r.ThAn) < 1e-8 &&
              Math.Abs(r.Z[3] - r.TsAn) < 1e-8))
            throw new InvalidOperationException("РЅРµСЃРѕРІРїР°РґРµРЅРёРµ РјРµС‚РѕРґР° СЃС‚СЂРµР»СЊР±С‹ СЃ Р°РЅР°Р»РёС‚РёРєРѕР№");
    }

    // ---------------- РїР°СЂР°Р»Р»РµР»СЊРЅС‹Р№ Р°РЅСЃР°РјР±Р»РµРІС‹Р№ Р±РµРЅС‡РјР°СЂРє (speedup_22_csharp_h2.csv) ----------------
    // Р—Р°РїСѓСЃРєР°РµС‚ Р·Р°РјРѕСЂРѕР¶РµРЅРЅС‹Р№ Р°РЅСЃР°РјР±Р»СЊ sec2_2 (RunEnsemble РІС‹С€Рµ) РїСЂРё С‡РёСЃР»Р°С…
    // РІРѕСЂРєРµСЂРѕРІ РёР· РєРѕРјР°РЅРґРЅРѕР№ СЃС‚СЂРѕРєРё Рё РїРёС€РµС‚ РѕРґРЅСѓ CSV-СЃС‚СЂРѕРєСѓ РЅР° РєР°Р¶РґРѕРµ С‡РёСЃР»Рѕ РІ
    // <section>/results/speedup_22_csharp_h2.csv.  РџСЂРѕС‚РѕРєРѕР» (Р·Р°РјРѕСЂРѕР¶РµРЅРЅС‹Р№, РєР°Рє РІ
    // Main): РЅРµС‚Р°Р№РјРёСЂРѕРІР°РЅРЅС‹Р№ СЂРµС„РµСЂРµРЅСЃРЅС‹Р№ РїСЂРѕС…РѕРґ РїСЂРё РѕРґРЅРѕРј РІРѕСЂРєРµСЂРµ СЃР»СѓР¶РёС‚
    // РёСЃС‚РѕС‡РЅРёРєРѕРј РєРѕРЅС‚СЂРѕР»СЊРЅРѕР№ СЃСѓРјРјС‹; Р·Р°С‚РµРј РґР»СЏ РєР°Р¶РґРѕРіРѕ С‡РёСЃР»Р° РІРѕСЂРєРµСЂРѕРІ РѕРґРёРЅ
    // РЅРµС‚Р°Р№РјРёСЂРѕРІР°РЅРЅС‹Р№ СЂР°Р·РѕРіСЂРµРІРѕС‡РЅС‹Р№ РїСЂРѕС…РѕРґ Рё С‚СЂРё С‚Р°Р№РјРёСЂРѕРІР°РЅРЅС‹С… РїРѕРІС‚РѕСЂРµРЅРёСЏ СЃ
    // РїСЂРѕРІРµСЂРєРѕР№ РёРґРµРЅС‚РёС‡РЅРѕСЃС‚Рё РєРѕРЅС‚СЂРѕР»СЊРЅРѕР№ СЃСѓРјРјС‹ (Рё С‡РёСЃР»Р° РїСЂРѕРїСѓС‰РµРЅРЅС‹С… С‡Р»РµРЅРѕРІ)
    // СЂРµС„РµСЂРµРЅСЃСѓ; РјРµРґРёР°РЅР° = СЃСЂРµРґРЅРёР№ РёР· 3 Р·Р°РјРµСЂРѕРІ.  Р§РёСЃР»Р° РІРѕСЂРєРµСЂРѕРІ вЂ”
    // РїСЂРѕРёР·РІРѕР»СЊРЅС‹Рµ РїРѕР»РѕР¶РёС‚РµР»СЊРЅС‹Рµ С†РµР»С‹Рµ (РЅРµСЃРєРѕР»СЊРєРѕ РјРѕР¶РЅРѕ РїРµСЂРµР±СЂР°С‚СЊ Р·Р° РѕРґРёРЅ
    // Р·Р°РїСѓСЃРє); СЃС‚РѕР»Р±РµС† speedup РїРµСЂРµСЃС‡РёС‚С‹РІР°РµС‚СЃСЏ РѕС‚РЅРѕСЃРёС‚РµР»СЊРЅРѕ СЃРѕС…СЂР°РЅС‘РЅРЅРѕР№
    // РјРµРґРёР°РЅС‹ workers = 1, РїРѕСЌС‚РѕРјСѓ СЃРЅР°С‡Р°Р»Р° Р·Р°РїСѓСЃС‚РёС‚Рµ workers = 1.  РџСѓС‚СЊ main
    // Р±РµР· Р°СЂРіСѓРјРµРЅС‚РѕРІ РЅРµ РёР·РјРµРЅС‘РЅ.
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
        string csv = Path.Combine(dir.Parent.FullName, "results", "speedup_22_csharp_h2.csv" );

        // РЅРµС‚Р°Р№РјРёСЂРѕРІР°РЅРЅС‹Р№ СЂРµС„РµСЂРµРЅСЃРЅС‹Р№ РїСЂРѕС…РѕРґ: РёСЃС‚РѕС‡РЅРёРє РєРѕРЅС‚СЂРѕР»СЊРЅРѕР№ СЃСѓРјРјС‹ (Р·Р°РјРѕСЂРѕР¶РµРЅРЅС‹Р№ РїСЂРѕС‚РѕРєРѕР»)
        double refr = RunEnsemble(1, out int skippedRef);
        Console.WriteLine(string.Format(Inv, "СЂРµС„РµСЂРµРЅСЃРЅР°СЏ РєРѕРЅС‚СЂРѕР»СЊРЅР°СЏ СЃСѓРјРјР° S = {0:G12}  (РїСЂРѕРїСѓС‰РµРЅРѕ = {1})", refr, skippedRef));

        foreach (int w in ps)
        {
            RunEnsemble(w, out _);                     // РЅРµС‚Р°Р№РјРёСЂРѕРІР°РЅРЅС‹Р№ СЂР°Р·РѕРіСЂРµРІРѕС‡РЅС‹Р№ РїСЂРѕС…РѕРґ (Р·Р°РјРѕСЂРѕР¶РµРЅРЅС‹Р№ РїСЂРѕС‚РѕРєРѕР»)
            var times = new List<double>();
            for (int rep = 0; rep < 3; rep++)
            {
                var sw = Stopwatch.StartNew();
                double cks = RunEnsemble(w, out int skipped);
                sw.Stop();
                times.Add(sw.Elapsed.TotalSeconds);
                if (cks != refr)
                    throw new InvalidOperationException("РєРѕРЅС‚СЂРѕР»СЊРЅР°СЏ СЃСѓРјРјР° РЅРµ РїРѕР±РёС‚РѕРІРѕ РёРґРµРЅС‚РёС‡РЅР° РїРѕ С‡РёСЃР»Р°Рј РІРѕСЂРєРµСЂРѕРІ");
                if (skipped != skippedRef)
                    throw new InvalidOperationException("С‡РёСЃР»Рѕ РїСЂРѕРїСѓС‰РµРЅРЅС‹С… РёР·РјРµРЅРёР»РѕСЃСЊ РїРѕ С‡РёСЃР»Р°Рј РІРѕСЂРєРµСЂРѕРІ");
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

        Console.WriteLine("=== РќР°РІРёРіР°С†РёСЏ Р¦РµСЂРјРµР»Рѕ: РјРёРЅРёРјР°Р»СЊРЅРѕРµ РІСЂРµРјСЏ СЃ РѕРіСЂР°РЅРёС‡РµРЅРЅРѕР№ СЃРєРѕСЂРѕСЃС‚СЊСЋ РїРѕРІРѕСЂРѕС‚Р° (СЂР°Р·Рґ. 2.2) ===");
        Console.WriteLine("Р±Р°Р·РѕРІР°СЏ Р·Р°РґР°С‡Р°: v=5.0 V=2.0 omega=0.5 theta_i=0.3");
        // Р‘Р°Р·РѕРІР°СЏ Р·Р°РґР°С‡Р° B1 = (100, 30).
        TargetResult b1 = SolveTarget(100.0, 30.0);
        Verify(b1);
        PrintTargetBlock("target B     = (100.0, 30.0)", b1);

        // Р‘Р°Р·РѕРІР°СЏ Р·Р°РґР°С‡Р° B2 = (80, -40).
        TargetResult b2 = SolveTarget(80.0, -40.0);
        Verify(b2);
        PrintTargetBlock("target B2    = (80.0, -40.0)", b2);

        // РџР°СЂР°Р»Р»РµР»СЊРЅС‹Р№ Р°РЅСЃР°РјР±Р»СЊ + РїСЂРѕС‚РѕРєРѕР» Р·Р°РјРµСЂРѕРІ: P РІ {1, 2, 4, 8}, СЂР°Р·РѕРіСЂРµРІ + 3
        // РїРѕРІС‚РѕСЂРµРЅРёСЏ, РјРµРґРёР°РЅРЅРѕРµ РІСЂРµРјСЏ; РєРѕРЅС‚СЂРѕР»СЊРЅР°СЏ СЃСѓРјРјР° РїРѕР±Р°Р№С‚РѕРІРѕ РѕРґРёРЅР°РєРѕРІР° РґР»СЏ
        // РІСЃРµС… P.
        int[] ps = { 1, 2, 4, 8 };
        double[] medianMs = new double[ps.Length];
        double checksum0 = double.NaN;
        for (int pi = 0; pi < ps.Length; pi++)
        {
            RunEnsemble(ps[pi], out _);                 // СЂР°Р·РѕРіСЂРµРІ (Р·РґРµСЃСЊ Р¶Рµ РїРµСЂРІР°СЏ РєРѕРЅС‚СЂРѕР»СЊРЅР°СЏ СЃСѓРјРјР°)
            double[] reps = new double[3];
            for (int rep = 0; rep < 3; rep++)
            {
                var sw = Stopwatch.StartNew();
                double cks = RunEnsemble(ps[pi], out _);
                sw.Stop();
                reps[rep] = sw.Elapsed.TotalMilliseconds;
                if (double.IsNaN(checksum0)) checksum0 = cks;
                else if (cks != checksum0)
                    throw new InvalidOperationException("РєРѕРЅС‚СЂРѕР»СЊРЅР°СЏ СЃСѓРјРјР° РЅРµ СЃРѕРІРїР°РґР°РµС‚ РїРѕР±Р°Р№С‚РѕРІРѕ РґР»СЏ СЂР°Р·РЅС‹С… P");
            }
            Array.Sort(reps);
            medianMs[pi] = reps[1];
        }
        double checksum = checksum0;

        Console.WriteLine(string.Format(Inv, "ensemble: M=64 checksum = {0:G12}  (РґРѕР»Р¶РЅР° СЃРѕРІРїР°РґР°С‚СЊ РґР»СЏ РІСЃРµС… P)", checksum));
        for (int pi = 0; pi < ps.Length; pi++)
        {
            double speedup = medianMs[0] / medianMs[pi];
            Console.WriteLine(string.Format(Inv, "P={0}  t={1:F3}s  speedup={2:F2}x", ps[pi], medianMs[pi] / 1000.0, speedup));
        }
        return 0;
    }
}
