#!/usr/bin/env python
"""
Broadband kinematic rupture generator (Graves & Pitarka style) seeded by an inverted 15 x 15 x 7 km model.

  ~/venvs/ffi/bin/python gen_rupture.py --model ../runs_v2/run13_final_lp025_74sta/run13_preferred_model_seed6.txt \
        --fault ../runs_v2/run13_final_lp025_74sta/seed6/fault_model.txt --dx 1.0 --seed 1 --out rupture_s6_dx1

Steps
 1. Coarse model (lat lon depth slip_cm rake strike dip t_rup t1 t2, USGS patch order) -> fields on the (ix, iy) grid.
 2. Fine grid of dx km sub-sources on the same plane (geometry from an affine fit lon/lat/depth = f(s, w) to the 225
    patch centres; the plane is planar in the solver frame).
 3. Slip: bilinear interpolation of the coarse slip (the inverted, data-constrained wavelengths) + a k^-2 random field
    for wavelengths shorter than 2 patches, spectrally matched at the crossover, blended with a smooth taper; negative
    values clipped; then every coarse patch is rescaled so its integrated slip equals the inverted value exactly
    (low-frequency consistency by construction, moment preserved).
 4. Rake: interpolated, plus a small random component (sigma 10 deg) on the fine scale.
 5. Rupture time: interpolated coarse rupture-time field plus (a) a slip-correlated term (rupture faster through high
    slip, Graves & Pitarka 2010) and (b) a k^-2 random perturbation; the mean over each coarse patch is restored to the
    inverted rupture time so the low-frequency timing is unchanged.
 6. Rise time: tau = tau_ref * sqrt(slip / mean slip) with the Somerville/GP scaling tau_mean = 1.6e-9 M0^(1/3) (M0 in
    dyn cm), doubled at depth < 5 km with a linear transition to 8 km; or --rise-from-model to use the coarse T1+T2.
 7. Slip-rate function: Liu et al. (2006) as used in GP2010, unit integral; written as cumulative normalised slip blocks.
Outputs <out>/ with Hercules SRFH source files (coords/strike/dip/rake/slip/area/slipfunction/source.in,
srfh_depth_reference = sea_level) and <out>/rupture.npz (all fine fields) + <out>/rupture.png.
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def liu_stf(tau, dt):
    """Liu, Archuleta & Hartzell (2006) slip-rate function (GP2010 eq. A1-A3), sampled at dt, unit integral."""
    tau1 = 0.13 * tau
    tau2 = tau - tau1
    t = np.arange(0.0, tau + dt, dt)
    c1 = np.pi / (1.4 * np.pi * tau1 + 1.2 * tau1 + 0.3 * np.pi * tau2)
    s = np.zeros_like(t)
    m1 = t < tau1
    m2 = (t >= tau1) & (t < 2 * tau1)
    m3 = (t >= 2 * tau1) & (t < tau)
    s[m1] = c1 * (0.7 - 0.7 * np.cos(np.pi * t[m1] / tau1) + 0.6 * np.sin(0.5 * np.pi * t[m1] / tau1))
    s[m2] = c1 * (1.0 - 0.7 * np.cos(np.pi * t[m2] / tau1) + 0.3 * np.cos(np.pi * (t[m2] - tau1) / tau2))
    s[m3] = c1 * (0.3 + 0.3 * np.cos(np.pi * (t[m3] - tau1) / tau2))
    s = np.clip(s, 0.0, None)
    s /= np.trapezoid(s, dx=dt)
    return t, s


def sinusoidal_centroid(T1, T2, dt=0.001):
    """Centroid time of the inversion code's slip-rate function: (1 - cos(pi t/T1))/(T1+T2) on [0, T1),
    (1 + cos(pi (T1 - t)/T2))/(T1+T2) on [T1, T1+T2)."""
    T1, T2 = max(float(T1), dt), max(float(T2), dt)
    t = np.arange(0.0, T1 + T2, dt)
    s = np.where(t < T1, 1.0 - np.cos(np.pi * t / T1), 1.0 + np.cos(np.pi * (T1 - t) / T2))
    return float(np.sum(t * s) / np.sum(s))


def k2_field(ny, nx, dy, dx, rng, hurst=None):
    """Random field with |F(k)| ~ (1 + (k a)^2)^-(1 + H) ... here plain k^-2 amplitude (H = 1 -> a=inf limit):
    unit-variance real field on the (ny, nx) grid with spacing (dy, dx) km."""
    ky = np.fft.fftfreq(ny, dy)
    kx = np.fft.fftfreq(nx, dx)
    KY, KX = np.meshgrid(ky, kx, indexing="ij")
    k = np.sqrt(KX ** 2 + KY ** 2)
    amp = np.zeros_like(k)
    amp[k > 0] = k[k > 0] ** -2.0
    phase = np.exp(2j * np.pi * rng.random((ny, nx)))
    F = amp * phase
    f = np.real(np.fft.ifft2(F))
    f -= f.mean()
    f /= f.std()
    return f


def static_stress_drop(slip_m, dx_m, mu_pa, rake_deg, nu=0.25, ext_cells=0, taper_cells=1):
    """Static stress drop [Pa] on a planar fault in a homogeneous whole space from the slip field, in the wavenumber
    domain (Andrews 1980; Ripperger & Mai 2004): stress_drop(k) = K(k) D(k), K = mu/(2|k|) [(k_par^2)/(1-nu) + k_perp^2]
    with k_par the wavenumber component along the slip direction (rake measured from strike, x = along strike, y = down
    dip). Zero-padded to twice the fault size so the fault is finite; positive = stress released by the slip."""
    ny, nx = slip_m.shape
    # the inverted plane is truncated, not a rupture boundary: continue the edge slip outward over `ext` cells and taper
    # it to zero over `tap` cells so that the truncation does not count as a stress drop; then zero-pad to 2x
    ext, tap = int(ext_cells), int(taper_cells)
    e = np.pad(slip_m, ext, mode="edge")
    e = np.pad(e, tap, mode="edge")
    w1 = np.ones(e.shape[0]); w2 = np.ones(e.shape[1])
    ramp = 0.5 * (1 - np.cos(np.pi * (np.arange(tap) + 1) / (tap + 1)))
    w1[:tap] = ramp; w1[-tap:] = ramp[::-1]; w2[:tap] = ramp; w2[-tap:] = ramp[::-1]
    e = e * w1[:, None] * w2[None, :]
    NY, NX = 2 * e.shape[0], 2 * e.shape[1]
    pad = np.zeros((NY, NX)); pad[:e.shape[0], :e.shape[1]] = e
    kx = 2 * np.pi * np.fft.fftfreq(NX, dx_m)
    ky = 2 * np.pi * np.fft.fftfreq(NY, dx_m)
    KY, KX = np.meshgrid(ky, kx, indexing="ij")
    k = np.hypot(KX, KY)
    r = np.radians(rake_deg)
    k_par2 = (KX * np.cos(r) + KY * np.sin(r)) ** 2
    k_perp2 = (-KX * np.sin(r) + KY * np.cos(r)) ** 2
    Kk = np.zeros_like(k)
    Kk[k > 0] = mu_pa / (2 * k[k > 0]) * (k_par2[k > 0] / (1 - nu) + k_perp2[k > 0])
    o = ext + tap
    ds = np.real(np.fft.ifft2(Kk * np.fft.fft2(pad)))[o:o + ny, o:o + nx]
    return ds


def radial_spectrum(field, dy, dx):
    F = np.abs(np.fft.fft2(field))
    ky = np.fft.fftfreq(field.shape[0], dy)
    kx = np.fft.fftfreq(field.shape[1], dx)
    KY, KX = np.meshgrid(ky, kx, indexing="ij")
    return np.sqrt(KX ** 2 + KY ** 2), F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--fault", required=True, help="fault_model.txt (14-line header; index lon lat depth ix iy ...)")
    ap.add_argument("--nx", type=int, default=15)
    ap.add_argument("--ny", type=int, default=15)
    ap.add_argument("--patch-km", type=float, default=7.0)
    ap.add_argument("--dx", type=float, default=1.0, help="fine sub-source spacing [km]")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--hf-amp", type=float, default=1.0, help="scale of the k^-2 slip component relative to spectral matching")
    ap.add_argument("--trup-slip-coef", type=float, default=0.5, help="rupture-time advance [s] per std of (slip - mean) (GP2010 style)")
    ap.add_argument("--trup-rand-s", type=float, default=0.4, help="std of the k^-2 rupture-time perturbation [s]")
    ap.add_argument("--rake-rand-deg", type=float, default=10.0)
    ap.add_argument("--rise-from-model", action="store_true", help="use the coarse T1+T2 instead of the GP scaling")
    ap.add_argument("--rise-scale", type=float, default=1.0, help="multiplier on the GP mean rise time")
    ap.add_argument("--stf-dt", type=float, default=0.01)
    ap.add_argument("--hf-slip-min", type=float, default=0.0,
                    help="coarse-patch slip [m] below which sub-sources get NO k^-2 slip component (smooth LF slip only) and "
                         "their rise times are multiplied by --lowslip-rise-factor: confines high-frequency radiation to the "
                         "high-slip regions (strong-motion-generation-area idea); 0 = off")
    ap.add_argument("--lowslip-rise-factor", type=float, default=3.0)
    ap.add_argument("--rise-stressdrop", action="store_true",
                    help="stress-drop-weighted rise time: tau_i = C sqrt(mu_i slip_i / max(stress_drop_i, floor)), with the static stress "
                         "drop computed from the inverted (smooth) slip, and C fixed so that the total HF weight sum(M0_i/tau_i^2) equals "
                         "that of the rise rule otherwise selected (the HF level is preserved, only its distribution changes: HF radiation "
                         "per sub-source becomes proportional to the local stress drop, Brune/Madariaga scaling)")
    ap.add_argument("--sd-floor", type=float, default=0.05, help="stress-drop floor as a fraction of the moment-weighted mean positive stress drop")
    ap.add_argument("--sd-nu", type=float, default=0.25, help="Poisson ratio for the static stiffness kernel")
    ap.add_argument("--sd-smooth", type=float, default=1.0, help="Gaussian sigma [patches] applied to the stress drop: the slip model is piecewise constant "
                    "on the patches, so its gradients (hence stress drop) are defined only at the patch scale and above")
    ap.add_argument("--hf-time-weights", default=None,
                    help="npz with arrays t [s] and q (apparent HF source time function from the data, e.g. back-projection): the HF weight "
                         "of each sub-source is made proportional to q(t_rup) by scaling its rise time tau_i -> tau_i / sqrt(max(q(t_rup_i), floor)/q_max), "
                         "then renormalised so that the total HF weight sum(M0/tau^2) equals that of the rule otherwise selected")
    ap.add_argument("--hf-time-floor", type=float, default=0.05, help="floor on q/q_max (rise times grow at most by 1/sqrt(floor))")
    ap.add_argument("--rake-keep-slip", type=float, default=0.3, help="keep the inverted patch rake exactly where the inverted slip exceeds this [m]")
    ap.add_argument("--no-centroid-match", action="store_true", help="do not match per-patch moment centroids to the coarse model")
    ap.add_argument("--hypo", default="5,6", help="hypocentre cell ix,iy (1-based)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)

    nx, ny, P = a.nx, a.ny, a.patch_km
    m = np.loadtxt(a.model)
    fm = np.loadtxt(a.fault, skiprows=14)
    assert m.shape[0] == nx * ny == fm.shape[0]
    ix, iy = fm[:, 4].astype(int), fm[:, 5].astype(int)
    order = np.argsort((iy - 1) * nx + (ix - 1))
    assert np.all(order == np.arange(nx * ny)), "fault_model.txt not in (iy-1)*nx+ix order"
    strike, dip = float(m[0, 5]), float(m[0, 6])
    mu_area = np.load(os.path.join(os.path.dirname(a.fault), "mu_area.npy"))
    slip_c = (m[:, 3] / 100.0).reshape(ny, nx)
    rake_c = m[:, 4].reshape(ny, nx)
    trup_c = m[:, 7].reshape(ny, nx)
    rise_c = (m[:, 8] + m[:, 9]).reshape(ny, nx)
    M0 = float(np.dot(mu_area, m[:, 3] / 100.0))
    mu_c = (mu_area / (P * 1e3) ** 2).reshape(ny, nx)

    # --- plane geometry: affine fit lon/lat/depth(s, w) on the patch centres
    s_c = (np.arange(nx) + 0.5) * P
    w_c = (np.arange(ny) + 0.5) * P
    Sc, Wc = np.meshgrid(s_c, w_c)
    A = np.column_stack([np.ones(nx * ny), Sc.ravel(), Wc.ravel()])
    lon_c, lat_c, dep_c = fm[:, 1], fm[:, 2], fm[:, 3]
    coef = np.linalg.lstsq(A, np.column_stack([lon_c, lat_c, dep_c]), rcond=None)[0]
    res = A @ coef - np.column_stack([lon_c, lat_c, dep_c])
    print(f"plane affine fit residuals: lon {np.abs(res[:, 0]).max():.5f} deg, lat {np.abs(res[:, 1]).max():.5f} deg, depth {np.abs(res[:, 2]).max():.4f} km")

    # --- fine grid
    nfx, nfy = int(round(nx * P / a.dx)), int(round(ny * P / a.dx))
    dxf = nx * P / nfx
    s_f = (np.arange(nfx) + 0.5) * dxf
    w_f = (np.arange(nfy) + 0.5) * dxf
    Sf, Wf = np.meshgrid(s_f, w_f)
    from scipy.interpolate import RegularGridInterpolator
    def interp(field, method="linear"):
        f = RegularGridInterpolator((w_c, s_c), field, method=method, bounds_error=False, fill_value=None)
        return f(np.column_stack([Wf.ravel(), Sf.ravel()])).reshape(nfy, nfx)
    slip_lf = np.clip(interp(slip_c), 0.0, None)
    # rake: slip-weighted Gaussian smoothing (1.5 patches) so that low-slip patches, whose inverted rake is unconstrained,
    # inherit the rake of the surrounding slip
    from scipy.ndimage import gaussian_filter
    wgt = gaussian_filter(slip_c, 1.5, mode="nearest")
    rc_s = np.degrees(np.arctan2(gaussian_filter(slip_c * np.sin(np.radians(rake_c)), 1.5, mode="nearest"),
                                 gaussian_filter(slip_c * np.cos(np.radians(rake_c)), 1.5, mode="nearest") + 1e-9 * (wgt < 1e-9)))
    cosr, sinr = interp(np.cos(np.radians(rc_s))), interp(np.sin(np.radians(rc_s)))
    rake_smooth = np.degrees(np.arctan2(sinr, cosr))
    # where the inverted slip is significant the inverted patch rake is kept exactly (the 0.25 Hz fit depends on the
    # strike-slip / dip-slip split of each asperity patch); the smoothed field is used only on low-slip patches
    rake_patch = interp(rake_c, "nearest")
    slip_patch = interp(slip_c, "nearest")
    rake_f = np.where(slip_patch > a.rake_keep_slip, rake_patch, rake_smooth)
    trup_lf = interp(trup_c)
    rise_lf = interp(rise_c)
    dep_f = coef[0, 2] + coef[1, 2] * Sf + coef[2, 2] * Wf
    lon_f = coef[0, 0] + coef[1, 0] * Sf + coef[2, 0] * Wf
    lat_f = coef[0, 1] + coef[1, 1] * Sf + coef[2, 1] * Wf
    mu_f = interp(mu_c, "nearest")

    # --- slip: spectral blend LF (interpolated) + k^-2 random above the crossover wavenumber
    kc = 1.0 / (2.0 * P)                       # cycles/km: wavelengths shorter than 2 patches are not inverted
    rnd = k2_field(nfy, nfx, dxf, dxf, rng)
    K, F_lf = radial_spectrum(slip_lf, dxf, dxf)
    _, F_rnd = radial_spectrum(rnd, dxf, dxf)
    band = (K > 0.7 * kc) & (K < 1.0 * kc)
    scale = np.median(F_lf[band]) / np.median(F_rnd[band])
    H = 0.5 * (1 + np.tanh((kc - K) / (0.25 * kc)))          # 1 at long wavelengths, 0 at short
    F_blend = np.fft.fft2(slip_lf) * H + np.fft.fft2(rnd) * scale * a.hf_amp * (1 - H)
    slip_f = np.real(np.fft.ifft2(F_blend))
    slip_f = np.clip(slip_f, 0.0, None)
    lowslip = slip_patch < a.hf_slip_min                        # fine cells in coarse patches below the HF threshold
    if a.hf_slip_min > 0:
        slip_f = np.where(lowslip, slip_lf, slip_f)             # no k^-2 roughness there
        print(f"HF confinement: {lowslip.sum()} of {lowslip.size} sub-sources in patches with slip < {a.hf_slip_min} m "
              f"({float(np.sum((mu_f * slip_lf)[lowslip]) / np.sum(mu_f * slip_lf)):.2f} of the moment) get smooth slip and rise x{a.lowslip_rise_factor}")
    # restore the inverted slip integral in every coarse patch (exact LF consistency, moment preserved)
    n_sub = int(round(P / dxf))
    for j in range(ny):
        for i in range(nx):
            blk = slip_f[j * n_sub:(j + 1) * n_sub, i * n_sub:(i + 1) * n_sub]
            target = slip_c[j, i]
            if blk.mean() > 1e-6:
                blk *= target / blk.mean()
            else:
                blk[:] = target
    M0_f = float(np.sum(mu_f * slip_f) * (dxf * 1e3) ** 2)
    print(f"fine grid {nfx} x {nfy} at {dxf:.3f} km, {nfx * nfy} sub-sources; M0 coarse {M0:.3e} fine {M0_f:.3e} N m "
          f"(Mw {(np.log10(M0_f) - 9.1) / 1.5:.2f}); slip max coarse {slip_c.max():.2f} fine {slip_f.max():.2f} m")

    # --- rake perturbation
    rake_f = np.clip(rake_f + a.rake_rand_deg * k2_field(nfy, nfx, dxf, dxf, rng), 30.0, 130.0)

    # --- rupture time: slip-correlated advance + k^-2 perturbation, coarse-patch mean restored
    z = (slip_f - slip_f[slip_f > 0.05].mean()) / max(slip_f[slip_f > 0.05].std(), 1e-6)
    pert = -a.trup_slip_coef * np.clip(z, -2, 2) + a.trup_rand_s * k2_field(nfy, nfx, dxf, dxf, rng)
    trup_f = trup_lf + pert
    for j in range(ny):
        for i in range(nx):
            blk = trup_f[j * n_sub:(j + 1) * n_sub, i * n_sub:(i + 1) * n_sub]
            blk += trup_c[j, i] - blk.mean()
    hx, hy = (int(v) for v in a.hypo.split(","))
    trup_f = np.clip(trup_f, 0.0, None)
    # the hypocentre cell keeps the earliest time at its centre
    jc, ic = (hy - 0.5) * n_sub, (hx - 0.5) * n_sub
    d_h = np.sqrt((Sf - (hx - 0.5) * P) ** 2 + (Wf - (hy - 0.5) * P) ** 2)
    trup_f = np.maximum(trup_f, d_h / 4.5)        # causality floor: nothing before a 4.5 km/s front from the hypocentre

    # --- rise time
    if a.rise_from_model:
        rise_f = np.clip(rise_lf * a.rise_scale, 0.3, None)          # --rise-scale also multiplies the model rise times
        note = "coarse T1+T2 interpolated" + (f" x{a.rise_scale}" if a.rise_scale != 1.0 else "")
    else:
        tau_mean = 1.6e-9 * (M0_f * 1e7) ** (1.0 / 3.0) * a.rise_scale
        w = slip_f > 0.05
        rise_f = tau_mean * np.sqrt(np.maximum(slip_f, 0.01) / slip_f[w].mean())
        depth_fac = np.where(dep_f < 5.0, 2.0, np.where(dep_f < 8.0, 2.0 - (dep_f - 5.0) / 3.0, 1.0))
        rise_f = rise_f * depth_fac
        note = f"GP2010: tau_mean {tau_mean:.2f} s (x{a.rise_scale}), sqrt(slip) scaling, x2 above 5 km depth"
    if a.hf_slip_min > 0:
        rise_f = np.where(lowslip, rise_f * a.lowslip_rise_factor, rise_f)
    rise_f = np.clip(rise_f, 0.2, 8.0)
    stress_drop = None
    if a.rise_stressdrop:
        # static stress drop of the inverted (smooth) slip model on the fine grid; the k^-2 roughness is NOT included
        # (|k| would amplify it into noise): the rule uses the data-constrained part of the slip only
        rake_mean = float(np.degrees(np.arctan2(np.sum(slip_lf * np.sin(np.radians(rake_f))), np.sum(slip_lf * np.cos(np.radians(rake_f))))))
        mu_mean = float(np.sum(mu_f * slip_lf) / np.sum(slip_lf))
        n_pt = int(round(P / dxf))
        stress_drop = static_stress_drop(slip_lf, dxf * 1e3, mu_mean, rake_mean, a.sd_nu, ext_cells=n_pt, taper_cells=2 * n_pt)
        # the bilinear patch model has kinks at the patch edges that |k| turns into spikes; the stress drop is evaluated at
        # the patch scale and above (Gaussian low-pass, sigma = --sd-smooth patches)
        from scipy.ndimage import gaussian_filter as _gf
        stress_drop = _gf(stress_drop, a.sd_smooth * P / dxf, mode="nearest") if a.sd_smooth > 0 else stress_drop
        m0_w = mu_f * slip_lf
        sd_ref = float(np.sum(m0_w * np.clip(stress_drop, 0, None)) / np.sum(m0_w))
        sd_eff = np.maximum(stress_drop, a.sd_floor * sd_ref)
        tau_raw = np.sqrt(mu_f * np.maximum(slip_f, 0.01) / sd_eff)
        keep_ = slip_f > 0.01
        hf_ref = float(np.sum((mu_f * slip_f / rise_f ** 2)[keep_]))           # HF weight of the reference rule
        hf_raw = float(np.sum((mu_f * slip_f / tau_raw ** 2)[keep_]))
        C = np.sqrt(hf_raw / hf_ref)                                             # tau = C tau_raw -> same total HF weight
        rise_f = np.clip(C * tau_raw, 0.2, 8.0)
        note = (f"stress-drop rule: tau = {C:.3e} sqrt(mu slip / max(stress_drop, {a.sd_floor} x {sd_ref / 1e6:.2f} MPa)), HF weight matched to [{note}]")
        hi = stress_drop > sd_ref
        print(f"stress drop (smooth slip, rake {rake_mean:.0f} deg, mu {mu_mean / 1e9:.1f} GPa): moment-weighted mean {sd_ref / 1e6:.2f} MPa, "
              f"max {stress_drop.max() / 1e6:.1f} MPa, {np.mean(stress_drop < 0) * 100:.0f}% of the area with stress increase; "
              f"rise on patches above the mean stress drop: median {np.median(rise_f[hi & keep_]):.2f} s, below: {np.median(rise_f[~hi & keep_]):.2f} s, "
              f"moment share above the mean: {np.sum(m0_w[hi]) / np.sum(m0_w):.2f}")

    if a.hf_time_weights:
        hq = np.load(a.hf_time_weights); tq, qq = hq["t"], hq["q"]
        kq = max(int(round(2.0 / (tq[1] - tq[0]))), 1); qq = np.convolve(qq, np.ones(kq) / kq, "same")      # 2 s smoothing
        wq = np.interp(trup_f, tq, qq / qq.max(), left=qq[0] / qq.max(), right=0.0)
        wq = np.maximum(wq, a.hf_time_floor)
        keep_ = slip_f > 0.01
        hf_ref = float(np.sum((mu_f * slip_f / rise_f ** 2)[keep_]))
        rise_new = rise_f / np.sqrt(wq)
        hf_new = float(np.sum((mu_f * slip_f / rise_new ** 2)[keep_]))
        rise_f = np.clip(rise_new * np.sqrt(hf_new / hf_ref), 0.2, 8.0)
        hfw_ = np.where(keep_, mu_f * slip_f / rise_f ** 2, 0.0)
        note = f"HF time weights from {os.path.basename(a.hf_time_weights)} (floor {a.hf_time_floor}) on [{note}]"
        print(f"HF time weighting: q(t_rup) median {np.median(wq[keep_]):.2f}, share of sub-sources on the floor {np.mean(wq[keep_] <= a.hf_time_floor + 1e-9):.2f}; "
              f"rise median on slip > 0.5 m {np.median(rise_f[slip_f > 0.5]):.2f} s")

    # --- match the moment-rate centroid of every coarse patch to the inverted model (rupture time + centroid of the
    # inversion's sinusoidal T1/T2 function), so the low-frequency phase is preserved whatever the fine STF shape/timing
    if not a.no_centroid_match:
        tL, sL = liu_stf(1.0, 0.001)
        c_liu = float(np.sum(tL * sL) / np.sum(sL))             # centroid of the Liu pulse as a fraction of tau
        t1_c, t2_c = m[:, 8].reshape(ny, nx), m[:, 9].reshape(ny, nx)
        shift_max = 0.0
        for j in range(ny):
            for i in range(nx):
                sl = slice(j * n_sub, (j + 1) * n_sub), slice(i * n_sub, (i + 1) * n_sub)
                wgt_b = slip_f[sl]
                if wgt_b.sum() <= 0:
                    continue
                c_fine = np.sum(wgt_b * (trup_f[sl] + c_liu * rise_f[sl])) / wgt_b.sum()
                c_coarse = trup_c[j, i] + sinusoidal_centroid(t1_c[j, i], t2_c[j, i])
                trup_f[sl] += c_coarse - c_fine
                shift_max = max(shift_max, abs(c_coarse - c_fine))
        trup_f = np.maximum(trup_f, d_h / 4.5)
        print(f"centroid matching: Liu centroid {c_liu:.3f} tau; largest patch shift {shift_max:.2f} s")
    hfw = np.where(slip_f > 0.01, mu_f * slip_f / rise_f ** 2, 0.0)
    print(f"HF weight (M0/tau^2) by rupture-onset time: {np.sum(hfw[trup_f > 10]) / hfw.sum() * 100:.0f}% after 10 s, "
          f"{np.sum(hfw[trup_f > 20]) / hfw.sum() * 100:.0f}% after 20 s, {np.sum(hfw[trup_f > 25]) / hfw.sum() * 100:.0f}% after 25 s "
          f"(moment: {np.sum((mu_f * slip_f)[trup_f > 20]) / np.sum(mu_f * slip_f) * 100:.0f}% after 20 s)")
    print(f"rise time: {note}; median on slip > 0.5 m: {np.median(rise_f[slip_f > 0.5]):.2f} s; "
          f"rupture time 0-{trup_f.max():.1f} s; slip-weighted rake {np.degrees(np.arctan2(np.sum(slip_f * np.sin(np.radians(rake_f))), np.sum(slip_f * np.cos(np.radians(rake_f))))):.0f} deg")

    # --- write SRFH source files
    keep = slip_f.ravel() > 0.01          # drop sub-sources with < 1 cm slip
    idx = np.where(keep)[0]
    n = len(idx)
    area = (dxf * 1e3) ** 2
    with open(os.path.join(a.out, "coords.in"), "w") as f:
        for k in idx:
            f.write(f"{lon_f.ravel()[k]:.6f} {lat_f.ravel()[k]:.6f} {dep_f.ravel()[k] * 1e3:.3f}\n")
    for name, vals in (("strike.in", np.full(n, strike)), ("dip.in", np.full(n, dip)), ("rake.in", rake_f.ravel()[idx]),
                       ("slip.in", slip_f.ravel()[idx]), ("area.in", np.full(n, area))):
        np.savetxt(os.path.join(a.out, name), vals, fmt="%.4f")
    dt = a.stf_dt
    with open(os.path.join(a.out, "slipfunction.in"), "w") as f:
        for k in idx:
            t, s = liu_stf(float(rise_f.ravel()[k]), dt)
            cum = np.concatenate([[0.0], np.cumsum(0.5 * (s[1:] + s[:-1]) * dt)])
            cum /= cum[-1]
            cum = np.append(cum, [1.0, 1.0])          # hold the final value
            f.write(f"{len(cum)}\n{trup_f.ravel()[k]:.4f}\n{dt}\n")
            f.write("\n".join(f"{v:.6f}" for v in cum) + "\n")
    with open(os.path.join(a.out, "source.in"), "w") as f:
        f.write("source_is_filtered        =    0.00\nthreshold_frequency       =   18.00\nnumber_of_poles           =   14.00\n"
                "source_function_type      =  discrete\nnumber_of_time_windows    =  1\ntime_windows              =    0.00\n"
                f"type_of_source            =  srfh\nnumber_of_point_sources   =  {n}\n"
                f"# gen_rupture.py seed {a.seed} from {os.path.basename(a.model)}: {nfx}x{nfy} sub-sources of {dxf:.3f} km, Liu STF, {note}\n"
                "srfh_depth_reference      =  sea_level\n")
    np.savez(os.path.join(a.out, "rupture.npz"), slip=slip_f, rake=rake_f, trup=trup_f, rise=rise_f, lon=lon_f, lat=lat_f, depth_km=dep_f,
             mu=mu_f, dx_km=dxf, s_km=s_f, w_km=w_f, slip_coarse=slip_c, rake_coarse=rake_c, trup_coarse=trup_c, rise_coarse=rise_c,
             strike=strike, dip=dip, M0=M0_f, kept=keep.reshape(nfy, nfx), n_sub=n_sub,
             stress_drop_MPa=(stress_drop / 1e6 if stress_drop is not None else np.zeros_like(slip_f)))
    json.dump({"model": a.model, "seed": a.seed, "dx_km": dxf, "n_sources": n, "M0_Nm": M0_f, "Mw": (np.log10(M0_f) - 9.1) / 1.5,
               "rise": note, "hf_amp": a.hf_amp, "trup_slip_coef": a.trup_slip_coef, "trup_rand_s": a.trup_rand_s, "rake_rand_deg": a.rake_rand_deg,
               "stf_dt": dt, "stf": "Liu et al. 2006", "hf_slip_min_m": a.hf_slip_min, "lowslip_rise_factor": a.lowslip_rise_factor,
               "rise_stressdrop": bool(a.rise_stressdrop), "sd_floor": a.sd_floor, "sd_nu": a.sd_nu, "sd_smooth_patches": a.sd_smooth, "hf_time_weights": a.hf_time_weights, "hf_time_floor": a.hf_time_floor}, open(os.path.join(a.out, "rupture.json"), "w"), indent=1)
    print(f"wrote {n} SRFH point sources to {a.out}/ (coords/strike/dip/rake/slip/area/slipfunction/source.in), rupture.npz")

    # --- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    ext = [0, nx * P, ny * P, 0]
    panels = [(slip_c, "inverted slip [m] (7 km)", "hot_r"), (slip_f, f"fine slip [m] ({dxf:.2f} km, k^-2 above 1/14 km)", "hot_r"),
              (trup_f, "rupture time [s]", "viridis"), (rise_f, "rise time [s]", "viridis"),
              ((stress_drop / 1e6, "static stress drop of the smooth slip [MPa]", "RdBu_r") if stress_drop is not None else (rake_f, "rake [deg]", "twilight"))]
    for ax, (v, ttl, cm) in zip(axes.ravel()[:5], panels):
        kw = {"vmin": -np.abs(v).max(), "vmax": np.abs(v).max()} if cm == "RdBu_r" else {}
        im = ax.imshow(v, extent=ext, cmap=cm, aspect="equal", interpolation="nearest", **kw)
        if "rupture" in ttl:
            ax.contour(Sf, Wf, trup_f, levels=np.arange(0, 60, 2), colors="w", linewidths=0.4)
        ax.plot((hx - 0.5) * P, (hy - 0.5) * P, "*", color="lime", ms=12, mec="k")
        ax.set_title(ttl, fontsize=9); fig.colorbar(im, ax=ax, shrink=0.8)
    # spectrum panel in place of the last
    ax = axes[1, 2]; ax.clear()
    K_f, F_f = radial_spectrum(slip_f, dxf, dxf)
    kb = np.logspace(np.log10(1 / (nx * P)), np.log10(0.5 / dxf), 25)
    for F_, lab in ((F_lf, "interpolated coarse"), (F_f, "fine model")):
        ymed = [np.median(F_[(K_f >= kb[i]) & (K_f < kb[i + 1])]) if np.any((K_f >= kb[i]) & (K_f < kb[i + 1])) else np.nan for i in range(len(kb) - 1)]
        ax.loglog(0.5 * (kb[1:] + kb[:-1]), ymed, label=lab)
    kk = np.array([kc, 0.5 / dxf]); ax.loglog(kk, np.nanmedian(F_f[(K_f > 0.9 * kc) & (K_f < 1.1 * kc)]) * (kk / kc) ** -2, "k--", label="k^-2")
    ax.axvline(kc, color="0.5", lw=0.8); ax.set_xlabel("wavenumber [1/km]"); ax.set_title("radial slip spectrum", fontsize=9); ax.legend(fontsize=8)
    fig.suptitle(f"{os.path.basename(a.model)} -> {n} sub-sources, Mw {(np.log10(M0_f) - 9.1) / 1.5:.2f}, seed {a.seed}", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "rupture.png"), dpi=120)
    print(f"wrote {a.out}/rupture.png")


if __name__ == "__main__":
    main()
