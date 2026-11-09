"""Shared geometry helpers: local projection about the hypocentre and static Green's-function assembly."""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
INV = os.path.dirname(HERE)
LAT0, LON0 = 23.819, 121.562          # USGS PDE hypocentre (fault_model.txt header)
KM_PER_DEG_LAT = 110.57
KM_PER_DEG_LON = 111.32 * np.cos(np.radians(LAT0))
STRIKE, DIP, L_KM, W_KM = 26.0, 58.0, 7.0, 7.0


def to_local_km(lon, lat):
    return (np.asarray(lon, float) - LON0) * KM_PER_DEG_LON, (np.asarray(lat, float) - LAT0) * KM_PER_DEG_LAT


def load_patches(path=os.path.join(INV, "fault_model.txt")):
    fm = np.loadtxt(path, skiprows=14)
    return {"index": fm[:, 0].astype(int), "lon": fm[:, 1], "lat": fm[:, 2], "depth": fm[:, 3],
            "ix": fm[:, 4].astype(int), "iy": fm[:, 5].astype(int), "slip": fm[:, 6], "rake": fm[:, 7],
            "t_rup": fm[:, 8]}


def build_static_gf(lons, lats, patches=None, strike=STRIKE, dip=DIP, L=L_KM, W=W_KM):
    """(3*n_sta, 2*n_patch) Okada half-space matrix for 1 m of slip. Rows: station-major, components
    E, N, Up. Columns: 2k = strike slip (rake 0), 2k+1 = reverse dip slip (rake 90) on patch k."""
    from okada85 import okada_patch_enu
    if patches is None:
        patches = load_patches()
    oe, on = to_local_km(lons, lats)
    pe, pn = to_local_km(patches["lon"], patches["lat"])
    n_sta, n_p = len(oe), len(pe)
    G = np.zeros((3 * n_sta, 2 * n_p))
    for k in range(n_p):
        u_ss, u_ds = okada_patch_enu(oe, on, pe[k], pn[k], patches["depth"][k], strike, dip, L, W)
        G[:, 2 * k] = u_ss.T.reshape(-1)        # (n_sta, 3) -> station-major E,N,U
        G[:, 2 * k + 1] = u_ds.T.reshape(-1)
    return G


def slip_vector(slip_m, rake_deg):
    """Interleaved [ss_0, ds_0, ss_1, ds_1, ...] for G @ v."""
    r = np.radians(rake_deg)
    v = np.empty(2 * len(slip_m))
    v[0::2] = slip_m * np.cos(r)
    v[1::2] = slip_m * np.sin(r)
    return v
