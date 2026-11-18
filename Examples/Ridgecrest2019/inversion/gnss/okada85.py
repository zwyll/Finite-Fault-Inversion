"""
Okada (1985) surface displacements of a rectangular dislocation in a homogeneous elastic half-space.

Conventions (Aki & Richards): strike phi measured clockwise from north, the fault dips to the right of
the strike direction (dip direction = phi + 90), rake 0 = left-lateral strike slip (U1 > 0),
rake 90 = reverse dip slip (U2 > 0, hanging wall moves up-dip). Observation points at the free surface.
Output displacements are east, north, up in the same units as the slip.
"""
import numpy as np

ALPHA = 0.5  # mu / (lambda + mu) for a Poisson solid


def _chinnery(f, x, p, L, W, *args):
    return f(x, p, *args) - f(x, p - W, *args) - f(x - L, p, *args) + f(x - L, p - W, *args)


def _common(xi, eta, q, dip):
    sd, cd = np.sin(dip), np.cos(dip)
    R = np.sqrt(xi * xi + eta * eta + q * q)
    X = np.sqrt(xi * xi + q * q)
    yt = eta * cd + q * sd          # y tilde
    dt = eta * sd - q * cd          # d tilde
    # Okada 1985 eqs 28-29 (cos(dip) != 0)
    I5 = ALPHA * 2.0 / cd * np.arctan((eta * (X + q * cd) + X * (R + X) * sd) / (xi * (R + X) * cd))
    I4 = ALPHA / cd * (np.log(R + dt) - sd * np.log(R + eta))
    I3 = ALPHA * (yt / (cd * (R + dt)) - np.log(R + eta)) + sd / cd * I4
    I2 = ALPHA * (-np.log(R + eta)) - I3
    I1 = ALPHA * (-xi / (cd * (R + dt))) - sd / cd * I5
    with np.errstate(divide="ignore", invalid="ignore"):
        atn = np.where(np.abs(q) > 0, np.arctan(xi * eta / (q * R)), 0.0)
    return sd, cd, R, yt, dt, I1, I2, I3, I4, I5, atn


def _ss(xi, eta, q, dip):
    sd, cd, R, yt, dt, I1, I2, I3, I4, I5, atn = _common(xi, eta, q, dip)
    ux = -(xi * q / (R * (R + eta)) + atn + I1 * sd) / (2 * np.pi)
    uy = -(yt * q / (R * (R + eta)) + q * cd / (R + eta) + I2 * sd) / (2 * np.pi)
    uz = -(dt * q / (R * (R + eta)) + q * sd / (R + eta) + I4 * sd) / (2 * np.pi)
    return np.stack([ux, uy, uz])


def _ds(xi, eta, q, dip):
    sd, cd, R, yt, dt, I1, I2, I3, I4, I5, atn = _common(xi, eta, q, dip)
    ux = -(q / R - I3 * sd * cd) / (2 * np.pi)
    uy = -(yt * q / (R * (R + xi)) + cd * atn - I1 * sd * cd) / (2 * np.pi)
    uz = -(dt * q / (R * (R + xi)) + sd * atn - I5 * sd * cd) / (2 * np.pi)
    return np.stack([ux, uy, uz])


def okada_fault_frame(x, y, d, dip, L, W):
    """Okada's own frame: origin at the surface projection of the bottom-left corner of the fault,
    x along strike, y perpendicular pointing up-dip (away from the dip direction), d = depth of the
    bottom edge, fault spanning 0..L along strike and 0..W up-dip. Returns (u_ss, u_dd), each (3, n)
    = (ux, uy, uz) for unit strike slip and unit (reverse) dip slip."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    sd, cd = np.sin(dip), np.cos(dip)
    p = y * cd + d * sd
    q = y * sd - d * cd
    u_ss = _chinnery(_ss, x, p, L, W, q, dip)
    u_ds = _chinnery(_ds, x, p, L, W, q, dip)
    return u_ss, u_ds


def okada_patch_enu(obs_e, obs_n, ce, cn, cz, strike_deg, dip_deg, L, W):
    """Unit-slip surface displacements (E, N, Up) at observation points (obs_e, obs_n) [same length unit
    as the patch, e.g. km] for a rectangular patch with centre (ce, cn) at depth cz > 0, strike/dip in
    degrees, length L along strike, width W down dip. Returns (u_ss, u_ds), each (3, n_obs)."""
    phi = np.radians(strike_deg); dip = np.radians(dip_deg)
    s_hat = np.array([np.sin(phi), np.cos(phi)])            # along strike (E, N)
    d_hat = np.array([np.cos(phi), -np.sin(phi)])           # horizontal dip direction (E, N)
    # bottom-left corner (start of strike, bottom edge) -> Okada origin
    bottom_c = np.array([ce, cn]) + d_hat * (W / 2) * np.cos(dip)
    origin = bottom_c - s_hat * (L / 2)
    d_bottom = cz + (W / 2) * np.sin(dip)
    re = np.asarray(obs_e, float) - origin[0]
    rn = np.asarray(obs_n, float) - origin[1]
    x = re * s_hat[0] + rn * s_hat[1]
    y = -(re * d_hat[0] + rn * d_hat[1])                   # +y points up-dip (anti dip direction)
    u_ss, u_ds = okada_fault_frame(x, y, d_bottom, dip, L, W)
    y_hat = -d_hat
    out = []
    for u in (u_ss, u_ds):
        ue = u[0] * s_hat[0] + u[1] * y_hat[0]
        un = u[0] * s_hat[1] + u[1] * y_hat[1]
        out.append(np.stack([ue, un, u[2]]))
    return out[0], out[1]


if __name__ == "__main__":
    # Okada (1985) Table 2, finite rectangular source: x=2, y=3, d=4, dip=70, L=3, W=2, U=1
    u_ss, u_ds = okada_fault_frame(2.0, 3.0, 4.0, np.radians(70.0), 3.0, 2.0)
    ref_ss = np.array([-8.689e-3, -4.298e-3, -2.747e-3])
    ref_ds = np.array([-4.682e-3, -3.527e-2, -3.564e-2])
    print("strike-slip", u_ss.ravel(), "ref", ref_ss)
    print("dip-slip   ", u_ds.ravel(), "ref", ref_ds)
    ok = np.allclose(u_ss.ravel(), ref_ss, rtol=2e-3) and np.allclose(u_ds.ravel(), ref_ds, rtol=2e-3)
    print("TABLE-2 CHECK", "PASS" if ok else "FAIL")
