"""Ridgecrest geometry helpers: local km projection and multi-plane Okada static Green's functions (per-patch strike/dip)."""
import csv, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
INV = os.path.dirname(HERE)
LAT0, LON0 = 35.7695, -117.5993          # M7.1 hypocentre (projection origin only)
KM_PER_DEG_LAT = 110.95
KM_PER_DEG_LON = 111.32 * np.cos(np.radians(LAT0))


def to_local_km(lon, lat):
    return (np.asarray(lon, float) - LON0) * KM_PER_DEG_LON, (np.asarray(lat, float) - LAT0) * KM_PER_DEG_LAT


def load_patches(path=os.path.join(INV, "kernels", "all", "patches.csv")):
    """patches.csv of assemble_multiplane.py -> dict of arrays in kernel column order."""
    rows = list(csv.DictReader(open(path)))
    f = lambda k: np.array([float(r[k]) for r in rows])
    return {"index": f("index").astype(int), "plane": np.array([r["plane"] for r in rows]), "plane_id": f("plane_id").astype(int),
            "ix": f("ix").astype(int), "iy": f("iy").astype(int), "lon": f("lon"), "lat": f("lat"), "depth": f("depth_km"),
            "topo_km": f("topo_m") / 1e3, "strike": f("strike"), "dip": f("dip"), "rake_prior": f("rake_prior"),
            "L_km": np.sqrt(f("area_m2")) / 1e3, "W_km": np.sqrt(f("area_m2")) / 1e3}


def build_static_gf(lons, lats, P, depth_ref="local_ground"):
    """(3*n_sta, 2*n_patch) Okada half-space matrix for 1 m of slip; rows station-major E, N, Up; columns 2k = strike
    slip (rake 0), 2k+1 = reverse dip slip (rake 90). Patch depth below the half-space surface = depth below sea level +
    the ground elevation above the patch (depth_ref 'local_ground') or the depth below sea level ('sea_level')."""
    import sys
    sys.path.insert(0, HERE)
    from okada85 import okada_patch_enu
    oe, on = to_local_km(lons, lats); pe, pn = to_local_km(P["lon"], P["lat"])
    n_sta, n_p = len(oe), len(pe)
    G = np.zeros((3 * n_sta, 2 * n_p))
    for k in range(n_p):
        cz = P["depth"][k] + (P["topo_km"][k] if depth_ref == "local_ground" else 0.0)
        u_ss, u_ds = okada_patch_enu(oe, on, pe[k], pn[k], cz, P["strike"][k], P["dip"][k], P["L_km"][k], P["W_km"][k])
        G[:, 2 * k] = u_ss.T.reshape(-1)
        G[:, 2 * k + 1] = u_ds.T.reshape(-1)
    return G


def slip_vector(slip_m, rake_deg):
    r = np.radians(rake_deg); v = np.empty(2 * len(slip_m))
    v[0::2] = slip_m * np.cos(r); v[1::2] = slip_m * np.sin(r)
    return v
