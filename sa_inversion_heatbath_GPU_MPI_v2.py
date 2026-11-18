"""
Simulated annealing for kinematic finite-fault inversion with the heat-bath rule, on a GPU; optional replica exchange
between temperatures with MPI.

One engine serves all earthquakes. Nothing in this file is specific to an event: the data layout and the settings of
a run are read from the run directory, from which the engine is started.

Files of the run directory (the names are settings, *_FILE):
- run_config.json                  settings of the run, JSON {"NAME": value}. Any upper-case setting of this file can be
                                   given; names that start with "_" are comments. Optional.
- kernel_manifest.json             Green's-function library: number of patches, stations, components and samples,
                                   sampling interval, patch grid and patch size (the data layout), station order,
                                   patches without kernels. The layout can also be given in run_config.json
                                   (N_SUBFAULTS, N_STATIONS, N_COMPONENTS, DT, N_POINTS, GRID_NX, GRID_NY).
- green_functions_matrix_1hz.npy   kernels, shape (n_traces * N_POINTS, 2 * N_SUBFAULTS): one strike-slip and one
                                   dip-slip column per patch
- obs_velocity_raw.txt             observed velocity, shape (n_traces * N_POINTS,)
- subfault_distances.txt           distance [m] from the hypocentre to every patch (two header lines)
- fault_model.txt                  patch table, 14 header lines; columns index lon lat depth ix iy slip rake t_rup
                                   t_rise t_fall and, for a fault with several planes, plane_id strike dip
- optional: excluded_stations.txt (stations dropped at load time), mu_area.npy (rigidity x area per patch, for the
  moment), neighbours.json (smoothing graph of a fault with several planes), static_gnss_offsets.txt and
  static_gnss_green_functions.npy (USE_STATIC_GNSS; format in load_static_gnss)

Model and search:
- Parameters per patch: slip [m], rake [deg], T1 [s], T2 [s], rupture velocity [m/s]
- Forward model: linear combination of the strike-slip and dip-slip kernels with rake mixing, convolved with an
  asymmetric cosine slip-rate function (T1/T2); the rupture velocity is converted to an onset time through
  distance / velocity
- One proposal changes one patch; the per-patch contributions are cached and the misfit is updated incrementally
- Acceptance: 'heatbath' (logistic 1/(1+exp(dE/T))) or 'metropolis'
- With MPI, every rank runs one temperature and neighbouring temperatures exchange models periodically

Options, all neutral by default (see the settings below and Examples/):
- band-pass filter (HIGHPASS_CUTOFF_HZ), amplitude term (AMP_MISFIT_*), rupture filter within a patch
  (PATCH_SMEAR_KM), static GNSS offsets (USE_STATIC_GNSS)
- start from zero slip or from a model file (INITIAL_MODEL), parameter types that are not searched (FROZEN_PARAMS),
  rise time tied to slip (RISE_TIME_MODE), fixed smoothing references (SMOOTH_BASELINE_MODE)
- faults with several planes: strike and dip per patch, rake bounds per plane (RAKE_PER_PATCH), planes held at zero
  slip (PLANES_FIXED_ZERO), smoothing on a neighbour graph (NEIGHBOURS_FILE) instead of one rectangular grid
- fast move paths (FAST_GPU_MOVE, FAST_GPU_LAZY, FAST_GPU_BATCH, FAST_CPU_NATIVE) and WISP-style moves
  (MOVE_ALL_PARAMS, MOVE_STEP_MODE)

Outputs:
- <CHECKPOINT_BASENAME>.txt (best model), <CHECKPOINT_BASENAME>_rank{N}.txt (one per MPI rank),
  <CHECKPOINT_BASENAME>_best.txt (best of all ranks), checkpoints during the run
- *_static_gnss_fit.txt (observed and predicted offsets, with USE_STATIC_GNSS)

Usage, from the run directory:
    python /path/to/sa_inversion_heatbath_GPU_MPI_v2.py
    mpirun -np 8 python /path/to/sa_inversion_heatbath_GPU_MPI_v2.py     # eight temperatures with replica exchange
"""
import math
import os
import sys
from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, filtfilt, sosfiltfilt

try:
    from mpi4py import MPI
    HAS_MPI = True
except ImportError:
    HAS_MPI = False
    MPI = None


# -----------------
# Input file paths (centralized)
# -----------------
GREEN_FUNCTIONS_FILE = "green_functions_matrix_1hz.npy"          # shape: (n_traces*N_POINTS, 2*N_SUBFAULTS)
OBSERVED_VELOCITY_FILE = "obs_velocity_raw.txt"            # shape: (n_traces*N_POINTS,)
SUBFAULT_DISTANCES_FILE = "subfault_distances.txt"           # skiprows=2
FAULT_GEOMETRY_FILE = "fault_model.txt"                      # optional, strike/dip + geometry
STATION_ORDER_FILE = "kernel_manifest.json"                  # kernel manifest: data layout, station_order of the kernel rows
RUN_CONFIG_FILE = "run_config.json"                          # optional settings of the run, JSON {"NAME": value}


def _read_run_config():
    """Settings of the run from RUN_CONFIG_FILE. Names that start with "_" are comments."""
    if not os.path.exists(RUN_CONFIG_FILE):
        return {}
    import json
    with open(RUN_CONFIG_FILE) as fh:
        return {k: v for k, v in json.load(fh).items() if not k.startswith("_")}


_RUN_CONFIG = _read_run_config()
STATION_ORDER_FILE = _RUN_CONFIG.get("STATION_ORDER_FILE", STATION_ORDER_FILE)   # read below, before the other settings
FIXED_ZERO_SUBFAULTS_1BASED = []   # filled from kernel_manifest.json zero_columns_subfaults_1based (patches without kernels)


def _load_fixed_zero_subfaults():
    """Patches whose kernel columns are zero (outside the model) get slip bounds (0, 0)."""
    global FIXED_ZERO_SUBFAULTS_1BASED
    if os.path.exists(STATION_ORDER_FILE):
        import json
        with open(STATION_ORDER_FILE) as fh:
            FIXED_ZERO_SUBFAULTS_1BASED = [int(i) for i in json.load(fh).get("zero_columns_subfaults_1based", [])]
    return FIXED_ZERO_SUBFAULTS_1BASED


_load_fixed_zero_subfaults()
EXCLUDED_STATIONS_FILE = "excluded_stations.txt"             # one station name per line; dropped at load
MU_AREA_FILE = "mu_area.npy"                                 # per-patch rigidity x area [N m / m], moment constraint
STATIC_GNSS_DATA_FILE = "static_gnss_offsets.txt"            # used when USE_STATIC_GNSS=True
STATIC_GNSS_GF_FILE = "static_gnss_green_functions.npy"      # shape: (3*n_gnss_stations, 2*N_SUBFAULTS)

# -----------------
# Configuration
# -----------------
_LAYOUT_KEYS = ('N_SUBFAULTS', 'N_STATIONS', 'N_COMPONENTS', 'DT', 'N_POINTS', 'GRID_NX', 'GRID_NY')


def _read_layout():
    """Data layout of the run: number of patches, stations, components and samples, sampling interval, patch grid
    and patch size. Taken from RUN_CONFIG_FILE where given there, else from the kernel manifest (STATION_ORDER_FILE).
    A fault with several planes has no single grid: GRID_NX x GRID_NY is then N_SUBFAULTS x 1 and is not used, the
    smoothing works on the neighbour graph (NEIGHBOURS_FILE)."""
    lay = {'N_COMPONENTS': 3}
    if os.path.exists(STATION_ORDER_FILE):
        import json
        with open(STATION_ORDER_FILE) as fh:
            man = json.load(fh)
        for key, name in (('N_SUBFAULTS', 'n_subfaults'), ('N_STATIONS', 'n_stations'), ('N_COMPONENTS', 'n_components'),
                          ('DT', 'dt_s'), ('N_POINTS', 'n_points')):
            if man.get(name) is not None:
                lay[key] = man[name]
        grid = man.get('subfault_grid') or {}
        if grid.get('nx_along_strike') and grid.get('ny_down_dip'):
            lay['GRID_NX'], lay['GRID_NY'] = grid['nx_along_strike'], grid['ny_down_dip']
        sizes = {(p.get('dx_km'), p.get('dy_km')) for p in ([man['plane_meta']] if man.get('plane_meta') else man.get('planes') or [])}
        if len(sizes) == 1 and None not in next(iter(sizes)):
            lay['SUBFAULT_LENGTH_KM'], lay['SUBFAULT_WIDTH_KM'] = next(iter(sizes))
    for key in _LAYOUT_KEYS + ('SUBFAULT_LENGTH_KM', 'SUBFAULT_WIDTH_KM'):
        if key in _RUN_CONFIG:
            lay[key] = _RUN_CONFIG[key]
    missing = [key for key in ('N_SUBFAULTS', 'N_STATIONS', 'DT', 'N_POINTS') if key not in lay]
    if missing:
        raise SystemExit(f'data layout not given: {", ".join(missing)}. Start the engine in a run directory that holds '
                         f'{STATION_ORDER_FILE} (written with the kernels), or give these settings in {RUN_CONFIG_FILE}.')
    if 'GRID_NX' not in lay or 'GRID_NY' not in lay:
        lay['GRID_NX'], lay['GRID_NY'] = lay['N_SUBFAULTS'], 1
    return lay


_LAYOUT = _read_layout()
N_SUBFAULTS = int(_LAYOUT['N_SUBFAULTS'])
N_STATIONS = int(_LAYOUT['N_STATIONS'])          # kernel stations; reduced at load time by EXCLUDED_STATIONS_FILE
N_COMPONENTS = int(_LAYOUT['N_COMPONENTS'])
DT = float(_LAYOUT['DT'])
N_POINTS = int(_LAYOUT['N_POINTS'])
N_PAD = N_POINTS * 2

# Patch grid of a single plane (for the smoothness terms); see _read_layout for several planes.
GRID_NX = int(_LAYOUT['GRID_NX'])
GRID_NY = int(_LAYOUT['GRID_NY'])
assert GRID_NX * GRID_NY == N_SUBFAULTS, "GRID_NX*GRID_NY must equal N_SUBFAULTS"

# Window and filtering
N_POINTS_USED = N_POINTS
FS = 1.0 / DT
NYQUIST = 0.5 * FS
FILTER_ORDER = 4
LOWPASS_CUTOFF_HZ = 1.0
HIGHPASS_CUTOFF_HZ = 0.05          # band-pass low corner; 0/None = low-pass only
USE_FILTER = True                  # Apply filtering. When True, G and d_obs are pre-filtered at startup
NORMALIZE_TRACES = True

# Bounds
SLIP_BOUNDS = (0.0, 6.0)
RAKE_BOUNDS = (-180.0, 180.0)
T1_BOUNDS = (0.2, 8.0)
T2_BOUNDS = (0.2, 8.0)
V_RUP_MIN = 1.25  # km/s
V_RUP_MAX = 3.75  # km/s

# -----------------
# Regularization
# -----------------
REGULARIZE = True
LAMBDA_SLIP = 2.0
LAMBDA_RUP = 2.0
# When True: use smoothness-based penalties (neighbor differences) and normalize by number of differences.
# When False: use simple magnitude L2 penalties (sum of squares) with no normalization.
NORMALIZE_PENALTIES = True
SECOND_ORDER_RUPTURE_SMOOTHING = True  # When True, add 2nd-order (curvature) smoothness for rupture velocity
SMOOTH_BASELINE_EPS = 1e-12  # Avoid divide-by-zero when normalizing to initial model smoothness
USE_MOMENT_CONSTRAINT = True
MOMENT_TARGET = None           # in N·m: target of the moment term; None = no moment term
RIGIDITY_PA = 4.0e10           # fallback only; mu_area.npy (per patch) is used when present
SUBFAULT_LENGTH_KM = _LAYOUT.get('SUBFAULT_LENGTH_KM')   # patch size from the kernel manifest or the run configuration;
SUBFAULT_WIDTH_KM = _LAYOUT.get('SUBFAULT_WIDTH_KM')     # needed for the moment term
LAMBDA_MOMENT = 1e-1

# -----------------
# Static GNSS (coseismic offsets), inverted jointly with the waveforms
# -----------------
# Constrains final slip and moment independently of rupture timing: only slip and rake
# change the static prediction, T1/T2/rupture velocity do not.
USE_STATIC_GNSS = False
STATIC_GNSS_WEIGHT = 10.0          # weight of the static term; the term equals this value for a model without slip
STATIC_GNSS_USE_VERTICAL = True    # Set False to drop vertical offsets (usually 2-3x noisier)
STATIC_GNSS_MIN_SIGMA = 1e-3       # Floor on 1-sigma offset uncertainties (m)

# -----------------------------
# Wavelet (MYW) misfit settings
# -----------------------------
USE_WAVELET_MISFIT = False             # Enable wavelet-based misfit (Ji et al. 2002 style)
WAVELET_TYPE = 'myw'                  # 'myw' = Meyer–Yamada (ported); else any PyWavelets name
WAVELET_LEVEL = 9                     # Decomposition level (FS=100 Hz)
WAVELET_L1_WEIGHT = 0.5               # L1 weight for low-freq bands
WAVELET_L2_WEIGHT = 0.5               # L2 weight for low-freq bands
WAVELET_HIGHFREQ_START = 3            # Start correlation at band 3 (A,D9,D8 use L1/L2)
USE_GPU_MYW_ACCEL = True              # Accelerate Meyer–Yamada decomposition using CuPy (GPU) if available
MYW_IMPLEMENTATION_MODE = 'fortran'   # 'fortran' (faithful rwt1/rwt2) or 'legacy' (FFT windows)

# Wavelet misfit balancing and normalization
WAVELET_BAND_NORMALIZE_LOW = False     # Normalize low-band L1/L2 by observed-band scale
WAVELET_LOW_GROUP_WEIGHT = 1.0        # Weight for low-frequency group (A, D_high,... up to split)
WAVELET_HIGH_GROUP_WEIGHT = 0.1       # Weight for high-frequency group (correlation bands)

# Optional period window (disabled by default to keep config minimal)
USE_WAVELET_BAND_RANGE = True
WAVELET_PERIOD_MIN_S = 0.03
WAVELET_PERIOD_MAX_S = 60.0

# Critical scale (seconds) for splitting low vs. high groups when using spectral/time grouping
# If None, a default split will be chosen at the geometric midpoint of [f_min, f_max]
CRITICAL_SCALE_SECONDS = 1.25

# ===============================
# Alternative spectral group misfit (without full wavelet transform)
# Enables the same low (amplitude) vs high (correlation) splitting using
# period window + critical scale even when USE_WAVELET_MISFIT = False.
# ===============================
USE_SPECTRAL_GROUP_MISFIT = False   # When True and USE_WAVELET_MISFIT=False, use banded frequency misfit
FREQ_GROUP_NUM_BANDS = 2            # Number of logarithmically spaced bands inside [f_min, f_max]
FREQ_GROUP_MIN_STD = 1e-8           # Variance threshold for correlation validity
SPECTRAL_BAND_DIAG = True           # Print per-band contributions occasionally in diagnostics
SPECTRAL_BAND_DIAG_MAX = 8          # Max bands to print per line
SPECTRAL_BAND_SUMMARY = True       # Print a one-shot startup summary of spectral bands (rank 0 only)

# Combined time-domain misfit (no wavelets, no spectral grouping):
# low group = amplitude L1/L2 on full-band traces; high group = correlation on full-band traces
USE_L1L2_CORR_TIME_MISFIT = True
USE_ENVELOPE_CORRELATION_TIME = False     # If True, use envelope-correlation for the time-domain high group
USE_ENVELOPE_CORRELATION_SPECTRAL = False # If True, use envelope-correlation for spectral high bands
AMP_MISFIT_WEIGHT = 0.0        # weight of the amplitude term added to the L1L2+corr misfit (0 = off): per station
                               # (3 components together) [and per band] log(RMS_syn / RMS_obs)^2; counters the L2 bias that
                               # drives synthetic amplitude to cc x data amplitude when phases do not match
AMP_MISFIT_BANDS_HZ = []       # [] = full-band station RMS ratio; else band edges [f0, f1, ...] -> spectral energy ratio per band
AMP_MISFIT_CLIP = 0.1          # RMS ratio clipped to [CLIP, 1/CLIP] (finite penalty for the zero-slip start)
PATCH_SMEAR_KM = 0.0           # > 0 convolves every patch's slip-rate function with a centroid-preserving boxcar of
                               # duration PATCH_SMEAR_KM*1000 / v_rup (within-patch rupture propagation). The point-patch kernels
                               # otherwise radiate the whole patch at one instant; a fine (sub-patch) realisation of the model then loses
                               # low-frequency amplitude (about 25 % at 0.15-0.25 Hz for 7 km patches in one test). 0 = off.

# SA schedule
ACCEPTANCE_MODE = 'heatbath'  # 'metropolis' | 'heatbath'
T0 = 1.0
T_MIN = 1e-8
COOLING = 0.95
MAX_OUTER = 300
INNER_PER_TEMP = 4000
MOVE_ALL_PARAMS = False       # True: one move perturbs every free parameter of the chosen subfault (WISP style); False: one random parameter
MOVE_STEP_MODE = 'gauss'      # 'gauss': fixed Gaussian steps; 'asa': WISP-style heavy-tailed steps that shrink with T
ASA_TAU0 = 0.01               # 'asa' step scale at T0 (WISP's starting temperature)
ASA_TAU_POWER = 0.5           # 'asa': tau = ASA_TAU0 * (T/T0)**ASA_TAU_POWER

# Random seed for reproducibility (set to None for random)
RNG_SEED = None

# -----------------
# Replica Exchange (Parallel Tempering) Configuration
# -----------------
USE_REPLICA_EXCHANGE = False        # Enable MPI-based parallel tempering
TEMPERATURE_LADDER_MODE = 'geometric'  # 'geometric' or 'exponential_spacing'
EXCHANGE_INTERVAL = 1              # Attempt replica swaps every N outer steps (1 = every temp)
EXCHANGE_EVEN_ODD = True           # Alternate even/odd pairs to allow all replicas to exchange
COOL_REPLICA_LADDER = False         # If False, keep replica ladder fixed during run (no rank-0 cooling)
COOL_REPLICA_LADDER_AFTER_FRAC = None  # e.g., 0.8 -> enable ladder cooling after 80% of outer steps
COOL_REPLICA_LADDER_AFTER_STEP = 50  # absolute outer step to enable ladder cooling (overrides frac)

# Diagnostics / logging options
SHOW_ACCEPTANCE_BREAKDOWN = True  # Print uphill vs downhill acceptance per temperature

# Checkpointing (saves model every N temperature steps)
CHECKPOINT_EVERY_SWEEPS = 50
CHECKPOINT_BASENAME = "final_model_sa"

# Temperature auto-calibration (no CLI needed)
CALIBRATE_T0 = True            # If True, estimate T0 to hit target uphill acceptance
TARGET_UPHILL_ACCEPT = 0.25    # Target uphill acceptance probability for median ΔE
WARMUP_MOVES = 800             # Number of warm-up proposals to sample for T0 calibration

# Performance options
PRECOMPUTE_G_FFT = True       # Precompute and cache rFFT of G for each subfault (large memory, big speedup)
FFT_COMPLEX64 = True          # Store cached FFTs as complex64 to save memory (slight precision loss)
USE_GPU_FORWARD = True        # Keep G, d_obs, d_syn on GPU and do forward on GPU when possible
FAST_GPU_MOVE = False         # fast GPU proposal evaluation (_FastGPUMove); L1/L2 + correlation (+ amplitude) misfit only
FAST_GPU_DTYPE = 'float64'    # 'float64' = the engine's arithmetic; 'float32' = single-precision spectra and traces
FAST_GPU_LAZY = True          # FAST_GPU_MOVE: closed-form source spectrum, stored FFT plans, arrays written only on acceptance
FAST_GPU_BATCH = 1            # FAST_GPU_LAZY: proposals per kernel launch (1 = one at a time); same chain and results for any value
FAST_GPU_BATCH_CPU = 1        # FAST_GPU_BATCH: proposals whose GNSS and regularisation terms are computed while the device works
FAST_CPU_NATIVE = False       # FAST_GPU_LAZY: proposals, GNSS and regularisation terms and decisions in compiled code (needs a C compiler); same results
FAST_CPU_MOVE = False         # fast CPU proposal evaluation (_FastCPUMove), used when the GPU path is off
FAST_CPU_THREADS = 1          # Python threads over the traces for FAST_CPU_MOVE
FAST_T0_CALIBRATION = True    # with a fast move path: T0 calibration trial moves go through it (not the CPU forward + filter)
PREFILTER_THREADS = 1         # threads over the Green's-function columns in the start-up filter (same numbers for any count)

# One-shot spectral/wavelet bands summary guards (must be False to enable printing once)
_spectral_summary_printed = False
_wavelet_summary_printed = False

# LRU caches for STF frequency-domain (base shape with S=1.0)
STF_FREQ_CACHE_MAX = 100000 # N_PAD/2*8*STF_FREQ_CACHE_MAX (bytes)
_stf_freq_cache_cpu = {}
_stf_freq_cache_order_cpu = []  # maintain order for eviction
_stf_freq_cache_gpu = {}
_stf_freq_cache_order_gpu = []

# -------------
# Helpers
# -------------

NEIGHBOURS_FILE = 'neighbours.json'   # smoothing graph of a fault with several planes; absent -> rectangular GRID_NX x GRID_NY
RAKE_PER_PATCH = False        # True: rake bounds per patch from the plane's rake prior (fault_model.txt column 8) +- RAKE_HALF_WIDTH_DEG
RAKE_HALF_WIDTH_DEG = 45.0
RAKE_BOUNDS_BY_PLANE = {}     # {plane_id (str): [lo, hi]} overrides of the per-plane rake bounds
PLANES_FIXED_ZERO = []        # plane ids (fault_model.txt column 12) whose patches keep slip = 0
INITIAL_MODEL = 'random'      # 'random' (uniform within bounds) | 'zero' (slip 0, rake/rise/v_rup from INITIAL_*) | 'file'
INITIAL_RISE_S = 2.0          # 'zero' start: T1 = T2 = INITIAL_RISE_S / 2
INITIAL_VRUP_MPS = 2500.0     # 'zero' start: uniform rupture velocity
INITIAL_MODEL_FILE = None     # 'file' start: inversion output model (lat lon depth slip_cm rake strike dip t_rup t1 t2, patch order)
FROZEN_PARAMS = []            # subset of 'slip', 'rake', 't1', 't2', 'vrup' that proposals never touch (two-stage inversions)
RISE_TIME_MODE = 'free'       # 'free' (T1, T2 inverted) | 'slip_scaled' (T1 = T2 = 0.5 * clip(RISE_SCALE_S * sqrt(slip), RISE_MIN_S, RISE_MAX_S); add 't1','t2' to FROZEN_PARAMS)
RISE_SCALE_S = 2.0            # slip_scaled: rise time [s] for 1 m of slip (Graves-Pitarka style tau ~ sqrt(slip))
RISE_MIN_S = 0.5
RISE_MAX_S = 4.0

def _rise_pair(slip, t1, t2):
    if RISE_TIME_MODE != 'slip_scaled':
        return t1, t2
    T = min(max(RISE_SCALE_S * max(float(slip), 0.0) ** 0.5, RISE_MIN_S), RISE_MAX_S)
    return 0.5 * T, 0.5 * T
SMOOTH_BASELINE_MODE = 'initial'  # 'initial' (normalise roughness by the start model's) | 'fixed' (SLIP/RUP_SMOOTH_REF; needed for a zero start)
SLIP_SMOOTH_REF = 0.25        # m^2: mean squared neighbour slip difference giving a unit slip term ('fixed')
RUP_SMOOTH_REF = 250.0 ** 2   # (m/s)^2: same for rupture velocity


def _apply_run_config():
    """Apply the settings of RUN_CONFIG_FILE. The data layout and the patch size were applied by _read_layout."""
    if not _RUN_CONFIG:
        return
    for k, v in _RUN_CONFIG.items():
        if k in _LAYOUT_KEYS or k in ('SUBFAULT_LENGTH_KM', 'SUBFAULT_WIDTH_KM', 'STATION_ORDER_FILE'):
            continue
        if k in ('N_PAD', 'FS', 'NYQUIST', 'N_POINTS_USED', 'RUN_CONFIG_FILE'):
            raise SystemExit(f'{RUN_CONFIG_FILE}: {k} cannot be set (derived from the data layout)')
        if k not in globals() or not k.isupper():
            raise SystemExit(f'{RUN_CONFIG_FILE}: unknown setting {k}')
        globals()[k] = tuple(v) if isinstance(globals()[k], tuple) else v
    print(f'{RUN_CONFIG_FILE} applied: ' + ', '.join(f'{k}={v}' for k, v in _RUN_CONFIG.items()))
    if REGULARIZE and USE_MOMENT_CONSTRAINT and MOMENT_TARGET and (SUBFAULT_LENGTH_KM is None or SUBFAULT_WIDTH_KM is None):
        raise SystemExit('MOMENT_TARGET is set but the patch size is unknown: give SUBFAULT_LENGTH_KM and SUBFAULT_WIDTH_KM '
                         f'in {RUN_CONFIG_FILE} (or dx_km and dy_km of the plane in {STATION_ORDER_FILE})')


_apply_run_config()
_PATCH_PLANE = [0] * N_SUBFAULTS
_PATCH_STRIKE = None
_PATCH_DIP = None
_PATCH_RAKE_PRIOR = [0.0] * N_SUBFAULTS
_GRAPH = None


def _load_patch_table():
    """fault_model.txt columns: index lon lat depth ix iy slip rake t_rup t1 t2 plane_id strike dip (multi-plane layout)."""
    global _PATCH_PLANE, _PATCH_STRIKE, _PATCH_DIP, _PATCH_RAKE_PRIOR, _GRAPH
    if os.path.exists(FAULT_GEOMETRY_FILE):
        fm = np.loadtxt(FAULT_GEOMETRY_FILE, skiprows=14)
        if fm.shape[0] != N_SUBFAULTS:
            raise SystemExit(f'{FAULT_GEOMETRY_FILE}: {fm.shape[0]} patches, expected {N_SUBFAULTS}')
        if fm.shape[1] >= 14:
            _PATCH_PLANE = [int(v) for v in fm[:, 11]]
            _PATCH_STRIKE = fm[:, 12].astype(float)
            _PATCH_DIP = fm[:, 13].astype(float)
        _PATCH_RAKE_PRIOR = [float(v) for v in fm[:, 7]]
    if NEIGHBOURS_FILE and os.path.exists(NEIGHBOURS_FILE):
        import json
        with open(NEIGHBOURS_FILE) as fh:
            g = json.load(fh)
        if int(g['n_patches']) != N_SUBFAULTS:
            raise SystemExit(f'{NEIGHBOURS_FILE}: {g["n_patches"]} patches, expected {N_SUBFAULTS}')
        pairs = np.asarray(g['pairs'], dtype=int).reshape(-1, 2)
        trip = np.asarray(g['triplets'], dtype=int).reshape(-1, 3)
        _GRAPH = {'i': pairs[:, 0], 'j': pairs[:, 1], 'missing': np.asarray(g['missing'], dtype=float),
                  'ta': trip[:, 0], 'tb': trip[:, 1], 'tc': trip[:, 2]}


_load_patch_table()


def _wrap_near(val, lo, hi):
    """Shift an angle by multiples of 360 so it lies nearest to the middle of [lo, hi]."""
    mid = 0.5 * (lo + hi)
    return val - 360.0 * round((val - mid) / 360.0)


def _wrap180(val):
    return ((float(val) + 180.0) % 360.0) - 180.0 if abs(float(val)) > 180.0 else float(val)


def _rake_bounds(k):
    if not RAKE_PER_PATCH:
        return RAKE_BOUNDS
    ov = RAKE_BOUNDS_BY_PLANE.get(str(_PATCH_PLANE[k]))
    if ov is not None:
        return (float(ov[0]), float(ov[1]))
    return (_PATCH_RAKE_PRIOR[k] - RAKE_HALF_WIDTH_DEG, _PATCH_RAKE_PRIOR[k] + RAKE_HALF_WIDTH_DEG)


_ALLOWED_WHICH = [i for i, nm in enumerate(('slip', 'rake', 't1', 't2', 'vrup')) if nm not in FROZEN_PARAMS]
if not _ALLOWED_WHICH:
    raise SystemExit('FROZEN_PARAMS freezes every parameter type')


def create_sinusoidal_stf(S, T1, T2, dt, npts):
    stf = np.zeros(npts, dtype=np.float64)
    T1 = max(float(T1), dt)
    T2 = max(float(T2), dt)
    t_total = T1 + T2
    n_t1 = int(round(T1 / dt))
    n_t2 = int(round(T2 / dt))
    n_total = n_t1 + n_t2
    if n_total <= 0 or n_total > npts:
        return stf
    if n_t1 > 0:
        t_rise = np.arange(0, n_t1) * dt
        v_rise = (1.0 - np.cos(np.pi * t_rise / T1)) / t_total
        stf[:n_t1] = v_rise
    if n_t2 > 0:
        t_fall = np.arange(n_t1, n_total) * dt
        v_fall = (1.0 + np.cos(np.pi * (T1 - t_fall) / T2)) / t_total
        stf[n_t1:n_total] = v_fall
    stf *= S
    return stf

def _get_sinusoidal_stf_freq_base(T1, T2, dt, npts, use_gpu=False, cp=None):
    """Return rFFT of base STF (S=1) padded to N_PAD; cached with LRU eviction.
    Uses separate caches for CPU vs GPU. Key is (T1,T2)."""
    key = (float(T1), float(T2))
    if use_gpu:
        cache = _stf_freq_cache_gpu
        order = _stf_freq_cache_order_gpu
    else:
        cache = _stf_freq_cache_cpu
        order = _stf_freq_cache_order_cpu
    if key in cache:
        return cache[key]
    # Build time-domain base STF with S=1
    stf_base = create_sinusoidal_stf(1.0, T1, T2, dt, npts)
    if use_gpu:
        arr = cp.asarray(stf_base)
        stf_freq = cp.fft.rfft(arr, n=N_PAD)
    else:
        stf_freq = np.fft.rfft(stf_base, n=N_PAD)
    cache[key] = stf_freq
    order.append(key)
    if len(order) > STF_FREQ_CACHE_MAX:
        old_key = order.pop(0)
        cache.pop(old_key, None)
    return stf_freq

def get_sinusoidal_stf_freq(S, T1, T2, dt, npts, use_gpu=False, cp=None):
    """Return rFFT of STF with slip S using cached base shape. Multiply base spectrum by S."""
    base = _get_sinusoidal_stf_freq_base(T1, T2, dt, npts, use_gpu=use_gpu, cp=cp)
    return base * S


_SMEAR_FREQ = {}
def _apply_patch_smear(stf_freq, v_rup, xp):
    """Multiply an STF spectrum by sinc(f*T), T = PATCH_SMEAR_KM / v_rup: zero-phase boxcar (keeps the patch centroid)."""
    if PATCH_SMEAR_KM <= 0.0 or v_rup is None:
        return stf_freq
    key = xp.__name__
    if key not in _SMEAR_FREQ:
        _SMEAR_FREQ[key] = xp.asarray(np.fft.rfftfreq(N_PAD, DT))
    T = PATCH_SMEAR_KM * 1000.0 / max(float(v_rup), 1e-6)
    return stf_freq * xp.sinc(_SMEAR_FREQ[key] * T)


def subfault_forward_contrib(k, params_k, G_ss_k, G_ds_k):
    """Return flattened time-domain contribution of subfault k with parameters params_k.
    params_k = (slip, rake_deg, T1, T2, t_rup)
    G_ss_k, G_ds_k: arrays shaped (n_traces, N_POINTS) for this subfault.
    """
    S, rake_deg, T1, T2, t_rup = params_k[:5]
    v_rup = params_k[5] if len(params_k) > 5 else None
    n_traces = N_STATIONS * N_COMPONENTS
    # STF and FFTs
    stf = create_sinusoidal_stf(S, T1, T2, DT, N_POINTS)
    stf_freq = _apply_patch_smear(np.fft.rfft(stf, n=N_PAD), v_rup, np)
    # Convolve each trace via freq-domain multiply
    Gss_f = np.fft.rfft(G_ss_k, n=N_PAD, axis=1)
    Gds_f = np.fft.rfft(G_ds_k, n=N_PAD, axis=1)
    conv_ss = Gss_f * stf_freq
    conv_ds = Gds_f * stf_freq
    v_ss = np.fft.irfft(conv_ss, n=N_PAD, axis=1)[:, :N_POINTS]
    v_ds = np.fft.irfft(conv_ds, n=N_PAD, axis=1)[:, :N_POINTS]
    # Rake mixing
    rake_rad = np.deg2rad(rake_deg)
    v_mix = v_ss * np.cos(rake_rad) + v_ds * np.sin(rake_rad)
    # Rupture time shift
    n_shift = int(round(t_rup / DT))
    if n_shift > 0:
        v_mix = np.roll(v_mix, n_shift, axis=1)
        v_mix[:, :n_shift] = 0.0
    return v_mix.reshape(n_traces * N_POINTS)


def subfault_forward_contrib_from_fft(params_k, Gss_f_k, Gds_f_k):
    """Compute flattened contribution using precomputed frequency-domain G (per subfault).
    Gss_f_k, Gds_f_k: arrays shaped (n_traces, N_pad_rfft) complex.
    """
    S, rake_deg, T1, T2, t_rup = params_k[:5]
    v_rup = params_k[5] if len(params_k) > 5 else None
    n_traces = N_STATIONS * N_COMPONENTS
    # Cached STF rFFT
    stf_freq = _apply_patch_smear(get_sinusoidal_stf_freq(S, T1, T2, DT, N_POINTS, use_gpu=False), v_rup, np)
    # Convolve via freq-domain multiply
    conv_ss = Gss_f_k * stf_freq
    conv_ds = Gds_f_k * stf_freq
    v_ss = np.fft.irfft(conv_ss, n=N_PAD, axis=1)[:, :N_POINTS]
    v_ds = np.fft.irfft(conv_ds, n=N_PAD, axis=1)[:, :N_POINTS]
    # Rake mixing
    rake_rad = np.deg2rad(rake_deg)
    v_mix = v_ss * np.cos(rake_rad) + v_ds * np.sin(rake_rad)
    # Rupture time shift
    n_shift = int(round(t_rup / DT))
    if n_shift > 0:
        v_mix = np.roll(v_mix, n_shift, axis=1)
        v_mix[:, :n_shift] = 0.0
    return v_mix.reshape(n_traces * N_POINTS)


def subfault_forward_contrib_from_fft_gpu(params_k, Gss_f_k, Gds_f_k, cp):
    """GPU version using precomputed frequency-domain G (cupy arrays)."""
    S, rake_deg, T1, T2, t_rup = params_k[:5]
    v_rup = params_k[5] if len(params_k) > 5 else None
    n_traces = N_STATIONS * N_COMPONENTS
    # Cached STF rFFT (GPU)
    stf_freq = _apply_patch_smear(get_sinusoidal_stf_freq(S, T1, T2, DT, N_POINTS, use_gpu=True, cp=cp), v_rup, cp)
    conv_ss = Gss_f_k * stf_freq
    conv_ds = Gds_f_k * stf_freq
    v_ss = cp.fft.irfft(conv_ss, n=N_PAD, axis=1)[:, :N_POINTS]
    v_ds = cp.fft.irfft(conv_ds, n=N_PAD, axis=1)[:, :N_POINTS]
    rake_rad = cp.deg2rad(cp.asarray(rake_deg))
    v_mix = v_ss * cp.cos(rake_rad) + v_ds * cp.sin(rake_rad)
    n_shift = int(round(float(t_rup) / DT))
    if n_shift > 0:
        v_mix = cp.roll(v_mix, n_shift, axis=1)
        v_mix[:, :n_shift] = 0.0
    return v_mix.reshape(n_traces * N_POINTS)


def build_bounds(subfault_distances):
    """Return all_bounds list matching parameter vector layout: [4*N_SUBFAULTS + N_SUBFAULTS]."""
    all_bounds = []
    fixed0 = set(FIXED_ZERO_SUBFAULTS_1BASED)
    for k in range(N_SUBFAULTS):
        sb = (0.0, 0.0) if ((k + 1) in fixed0 or _PATCH_PLANE[k] in PLANES_FIXED_ZERO) else SLIP_BOUNDS
        all_bounds.extend([sb, _rake_bounds(k), T1_BOUNDS, T2_BOUNDS])
    vmin = V_RUP_MIN * 1000.0
    vmax = V_RUP_MAX * 1000.0
    for _ in range(N_SUBFAULTS):
        # Store rupture velocity bounds directly (m/s)
        all_bounds.append((vmin, vmax))
    return all_bounds


def clamp(val, lo, hi):
    return min(max(val, lo), hi)


_ASA_TAU = None  # current 'asa' step scale (None = ASA_TAU0, i.e. T = T0, as in the T0 calibration)


def _propose_asa(rng, val, bounds):
    lo, hi = bounds
    span = hi - lo
    if span <= 0.0:
        return clamp(val, lo, hi)
    tau = ASA_TAU0 if _ASA_TAU is None else _ASA_TAU
    cand = val
    for _ in range(1000):
        u = rng.random()
        y = math.copysign(tau * ((1.0 + 1.0 / tau) ** abs(2.0 * u - 1.0) - 1.0), u - 0.5)
        cand = val + y * span
        if lo <= cand <= hi:
            return cand
    return clamp(cand, lo, hi)


def propose_param(rng, val, bounds, step, wrap=False):
    if MOVE_STEP_MODE == 'asa':
        return _propose_asa(rng, val, bounds)
    lo, hi = bounds
    if wrap:
        # For rake (degrees), wrap around [-180,180]
        delta = rng.normal(0.0, step)
        cand = val + delta
        # wrap to [-180,180]
        while cand > 180.0:
            cand -= 360.0
        while cand < -180.0:
            cand += 360.0
        return clamp(cand, lo, hi)
    else:
        span = hi - lo
        delta = rng.normal(0.0, step * span)
        cand = val + delta
        return clamp(cand, lo, hi)


@dataclass
class SAResult:
    x_best: np.ndarray
    f_best: float
    history: list


def compute_initial_model(rng, bounds):
    lo = np.array([b[0] for b in bounds], dtype=np.float64)
    hi = np.array([b[1] for b in bounds], dtype=np.float64)
    rake_mid = 0.5 * (RAKE_BOUNDS[0] + RAKE_BOUNDS[1])
    if INITIAL_MODEL == 'file':
        m = np.loadtxt(INITIAL_MODEL_FILE, comments='#')
        if m.shape[0] != N_SUBFAULTS:
            raise SystemExit(f'{INITIAL_MODEL_FILE}: {m.shape[0]} patches, expected {N_SUBFAULTS}')
        dist = np.loadtxt(SUBFAULT_DISTANCES_FILE, skiprows=2).reshape(-1)
        x0 = np.zeros(len(bounds), dtype=np.float64)
        for sf in range(N_SUBFAULTS):
            x0[4*sf + 0] = clamp(m[sf, 3] / 100.0, *bounds[4*sf])
            x0[4*sf + 1] = clamp(_wrap_near(m[sf, 4], *bounds[4*sf + 1]), *bounds[4*sf + 1])
            x0[4*sf + 2] = clamp(m[sf, 8], *T1_BOUNDS)
            x0[4*sf + 3] = clamp(m[sf, 9], *T2_BOUNDS)
            v = dist[sf] / m[sf, 7] if (m[sf, 7] > 1e-6 and dist[sf] > 0) else INITIAL_VRUP_MPS
            x0[4*N_SUBFAULTS + sf] = clamp(v, V_RUP_MIN * 1000.0, V_RUP_MAX * 1000.0)
        print(f'initial model from {INITIAL_MODEL_FILE}: slip max {x0[0:4*N_SUBFAULTS:4].max():.2f} m, frozen {FROZEN_PARAMS}')
        return x0
    if INITIAL_MODEL == 'zero':
        x0 = np.zeros(len(bounds), dtype=np.float64)
        for sf in range(N_SUBFAULTS):
            x0[4*sf + 0] = 0.0
            x0[4*sf + 1] = 0.5 * (bounds[4*sf + 1][0] + bounds[4*sf + 1][1])
            x0[4*sf + 2] = clamp(0.5 * INITIAL_RISE_S, *T1_BOUNDS)
            x0[4*sf + 3] = clamp(0.5 * INITIAL_RISE_S, *T2_BOUNDS)
            x0[4*N_SUBFAULTS + sf] = clamp(INITIAL_VRUP_MPS, V_RUP_MIN * 1000.0, V_RUP_MAX * 1000.0)
        return x0
    x0 = rng.uniform(lo, hi)
    # Make a reasonable rake initialization around the middle of the rake bounds
    for sf in range(N_SUBFAULTS):
        x0[4*sf + 1] = rng.normal(0.5 * (bounds[4*sf + 1][0] + bounds[4*sf + 1][1]), 20.0)
        x0[4*sf + 1] = clamp(x0[4*sf + 1], *bounds[4*sf + 1])
    return x0


def _init_smoothness_baseline(x0):
    """Compute baseline smoothness (mean of squared differences) from initial model.
    Stored globally for slip and rupture so regularization is dimensionless and comparable
    to the starting model, per Ji Chen et al. (2002) practice.
    """
    global _slip_smooth0, _rup_smooth0
    if SMOOTH_BASELINE_MODE == 'fixed':
        _slip_smooth0, _rup_smooth0 = float(SLIP_SMOOTH_REF), float(RUP_SMOOTH_REF)
        return
    slips0 = x0[0:4 * N_SUBFAULTS:4]
    rups0 = x0[4 * N_SUBFAULTS:4 * N_SUBFAULTS + N_SUBFAULTS]
    s_sum0, s_num0 = _smoothness_penalty(slips0, _reg_grid_shape, penalize_type='slip')
    r_sum0, r_num0 = _smoothness_penalty(rups0, _reg_grid_shape, penalize_type='rup')
    _slip_smooth0 = (s_sum0 / float(max(1, s_num0))) if s_num0 > 0 else 1.0
    _rup_smooth0 = (r_sum0 / float(max(1, r_num0))) if r_num0 > 0 else 1.0


def compute_per_subfault_contribs(x, G_matrix, Gss_f_list=None, Gds_f_list=None, subfault_distances=None):
    n_traces = N_STATIONS * N_COMPONENTS
    contribs = [None] * N_SUBFAULTS
    # Extract SS/DS blocks for each subfault
    for k in range(N_SUBFAULTS):
        v_k = max(x[4*N_SUBFAULTS + k], 1e-6)
        dist_k = float(subfault_distances[k]) if subfault_distances is not None else 1.0
        t_k = dist_k / v_k  # convert stored velocity to rupture time for forward model
        params_k = (
            x[4*k + 0],  # slip
            x[4*k + 1],  # rake
            *_rise_pair(x[4*k + 0], x[4*k + 2], x[4*k + 3]),  # T1, T2 (RISE_TIME_MODE)
            t_k,  # rupture time derived from velocity
            v_k,  # rupture velocity (within-patch smear, PATCH_SMEAR_KM)
        )
        if Gss_f_list is not None and Gds_f_list is not None and Gss_f_list[k] is not None:
            contribs[k] = subfault_forward_contrib_from_fft(params_k, Gss_f_list[k], Gds_f_list[k])
        else:
            G_ss_k = G_matrix[:, 2*k].reshape((n_traces, N_POINTS))
            G_ds_k = G_matrix[:, 2*k + 1].reshape((n_traces, N_POINTS))
            contribs[k] = subfault_forward_contrib(k, params_k, G_ss_k, G_ds_k)
    return contribs


def precompute_g_ffts(G_matrix):
    """Precompute rFFT of G for each subfault; returns lists Gss_f_list, Gds_f_list.
    Note: consumes significant memory. Uses complex64 if FFT_COMPLEX64=True.
    """
    n_traces = N_STATIONS * N_COMPONENTS
    dtype = np.complex64 if FFT_COMPLEX64 else np.complex128
    Gss_f_list = [None] * N_SUBFAULTS
    Gds_f_list = [None] * N_SUBFAULTS
    for k in range(N_SUBFAULTS):
        G_ss_k = G_matrix[:, 2*k].reshape((n_traces, N_POINTS))
        G_ds_k = G_matrix[:, 2*k + 1].reshape((n_traces, N_POINTS))
        Gss_f = np.fft.rfft(G_ss_k, n=N_PAD, axis=1).astype(dtype, copy=False)
        Gds_f = np.fft.rfft(G_ds_k, n=N_PAD, axis=1).astype(dtype, copy=False)
        Gss_f_list[k] = Gss_f
        Gds_f_list[k] = Gds_f
    return Gss_f_list, Gds_f_list


def precompute_g_ffts_gpu(G_matrix_gpu, cp):
    """Precompute rFFT of G on GPU for each subfault; returns cupy arrays per subfault."""
    n_traces = N_STATIONS * N_COMPONENTS
    dtype = cp.complex64 if FFT_COMPLEX64 else cp.complex128
    Gss_f_list = [None] * N_SUBFAULTS
    Gds_f_list = [None] * N_SUBFAULTS
    for k in range(N_SUBFAULTS):
        G_ss_k = G_matrix_gpu[:, 2*k].reshape((n_traces, N_POINTS))
        G_ds_k = G_matrix_gpu[:, 2*k + 1].reshape((n_traces, N_POINTS))
        Gss_f = cp.fft.rfft(G_ss_k, n=N_PAD, axis=1).astype(dtype, copy=False)
        Gds_f = cp.fft.rfft(G_ds_k, n=N_PAD, axis=1).astype(dtype, copy=False)
        Gss_f_list[k] = Gss_f
        Gds_f_list[k] = Gds_f
    return Gss_f_list, Gds_f_list


def _design_filter():
    """Butterworth second-order sections: band-pass HIGHPASS..LOWPASS when HIGHPASS_CUTOFF_HZ is set,
    else low-pass. SOS (not b, a) because a 0.05 Hz corner at 66.7 sps is numerically unstable in
    transfer-function form. Apply with sosfiltfilt (zero phase)."""
    nyq = 0.5 / DT
    if HIGHPASS_CUTOFF_HZ:
        return butter(FILTER_ORDER, [HIGHPASS_CUTOFF_HZ / nyq, LOWPASS_CUTOFF_HZ / nyq], btype='bandpass', output='sos')
    return butter(FILTER_ORDER, LOWPASS_CUTOFF_HZ / nyq, btype='lowpass', output='sos')


def apply_filter_if_needed(arr_flat):
    if not USE_FILTER:
        return arr_flat.copy()
    sos = _design_filter()
    n_traces = N_STATIONS * N_COMPONENTS
    out = np.zeros_like(arr_flat)
    for i in range(n_traces):
        s = i * N_POINTS
        e = (i + 1) * N_POINTS
        out[s:e] = sosfiltfilt(sos, arr_flat[s:e])
    return out


def prefilter_green_functions(G_matrix):
    """Apply lowpass filter to all Green's function traces.
    G_matrix shape: (n_traces*N_POINTS, 2*N_SUBFAULTS)
    Returns filtered copy of G_matrix.
    """
    print(f"Pre-filtering Green's functions ({HIGHPASS_CUTOFF_HZ or 0}-{LOWPASS_CUTOFF_HZ} Hz, order {FILTER_ORDER}, zero-phase)...")
    sos = _design_filter()
    n_traces = N_STATIONS * N_COMPONENTS
    G_filt = np.empty_like(G_matrix)
    def _filter_column(col_idx):
        col = np.ascontiguousarray(G_matrix[:, col_idx]).reshape(n_traces, N_POINTS)
        G_filt[:, col_idx] = sosfiltfilt(sos, col, axis=1).reshape(-1)
    if PREFILTER_THREADS > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(int(PREFILTER_THREADS)) as pool:
            list(pool.map(_filter_column, range(G_matrix.shape[1])))
    else:
        for col_idx in range(G_matrix.shape[1]):
            _filter_column(col_idx)
    print("Green's functions filtered.")
    return G_filt

# CPU-side cache for Fortran-mode precomputed rwt tables
_fortran_cache = {}

def _compute_band_inclusion_mask(fs_hz, level, period_min_s, period_max_s):
    """Return a list[bool] of length level+1 for bands 0..level to include.
    If either period bound is None or USE_WAVELET_BAND_RANGE is False, include all.
    Approximate MYW bands as in the regularized script.
    """
    if not USE_WAVELET_BAND_RANGE:
        return [True] * (level + 1)
    if period_min_s is None and period_max_s is None:
        return [True] * (level + 1)
    f_min = 0.0 if period_max_s in (None, 0) else max(0.0, 1.0 / float(period_max_s))
    f_max = float('inf') if period_min_s in (None, 0) else max(0.0, 1.0 / float(period_min_s))
    mask = [False] * (level + 1)
    sL = 1 << (max(level, 1) - 1)
    a_hi = fs_hz / (3.0 * sL)
    if f_min <= a_hi and f_max >= 0.0:
        mask[0] = True
    for band_idx in range(1, level + 1):
        j = level - (band_idx - 1)
        s = 1 << (j - 1)
        flo = fs_hz / (3.0 * s)
        fhi = 4.0 * fs_hz / (3.0 * s)
        if (flo <= f_max) and (fhi >= f_min):
            mask[band_idx] = True
    return mask

def _myw_response(omega, ic=2):
    """Complex Meyer–Yamada wavelet frequency response at angular freq omega (CPU)."""
    import numpy as _np
    pi = _np.pi
    p43 = 4.0 * pi / 3.0
    p23 = 2.0 * pi / 3.0
    w = _np.asarray(omega, dtype=_np.float64)
    hw = 0.5 * w
    a = _np.exp(-1j * hw)
    ww = _np.abs(w)
    out = _np.zeros_like(w, dtype=_np.complex128)
    mask = (ww >= p23) & (ww <= 2.0 * p43)
    if not _np.any(mask):
        return out
    wm = w[mask]
    hwm = 0.5 * wm
    p_vals = _np.empty((2, wm.shape[0]), dtype=_np.float64)
    for i in range(1, 3):
        wp = hwm * i
        fw = _np.ones_like(wp)
        for j in (1, 2):
            wf = -wp if j == 1 else wp
            wd1 = p43 - wf
            wd2 = wf - p23
            g1 = _np.where(wd1 <= 0.0, 0.0, _np.exp(-1.0 / (wd1 * wd1)))
            g2 = _np.where(wd2 <= 0.0, 0.0, _np.exp(-1.0 / (wd2 * wd2)))
            wg = g1 / (g1 + g2 + 1e-300)
            fw = fw * wg
        p_vals[i - 1, :] = fw
    cct = p_vals[0, :] - p_vals[1, :]
    pp = _np.exp(-1j * hwm) * _np.sqrt(_np.clip(cct, 0.0, None))
    val = pp if ic == 1 else _np.conj(pp)
    out[mask] = val
    return out

def _next_pow2(n):
    import numpy as _np
    return 1 if n <= 1 else 1 << (int(_np.ceil(_np.log2(n))))

def _effective_myw_level(nfft, level):
    import math as _math
    if nfft <= 0:
        return 1
    max_level = max(1, int(_math.floor(_math.log2(nfft)) - 2))
    return int(min(level, max_level))

def _myw_fortran_wave_np(omega, ic=2):
    return _myw_response(omega, ic=ic)

def _myw_fortran_precompute_np(nfft, level):
    import numpy as _np
    eff_level = _effective_myw_level(nfft, level)
    key = (nfft, eff_level)
    if key in _fortran_cache:
        return _fortran_cache[key]
    tables = []
    for j in range(1, eff_level + 3):
        kmax = 1 << (j - 1)
        is_idx = _np.arange(1, kmax + 1, dtype=_np.float64)
        omega1 = 2.0 * _np.pi * (is_idx - 1.0) / kmax
        omega2 = omega1 + 2.0 * _np.pi
        rwt1 = _myw_fortran_wave_np(omega1, ic=2).astype(_np.complex128)
        rwt2 = _myw_fortran_wave_np(omega2, ic=2).astype(_np.complex128)
        tables.append((rwt1, rwt2))
    _fortran_cache[key] = tables
    return tables

def _myw_fortran_decompose_np(x, level):
    import numpy as _np
    x = _np.asarray(x, dtype=_np.float64)
    n0 = x.shape[-1]
    n = _next_pow2(n0)
    if n != n0:
        pad = _np.zeros(n, dtype=_np.float64)
        pad[:n0] = x
        xw = pad
    else:
        xw = x
    X = _np.fft.fft(xw) / float(n)
    eff_level = _effective_myw_level(n, level)
    tables = _myw_fortran_precompute_np(n, eff_level)
    c1 = _myw_fortran_wave_np(2.0 * _np.pi, ic=2)
    c2 = _myw_fortran_wave_np(1.0 * _np.pi, ic=2)
    b0 = _np.zeros(3, dtype=_np.float64)
    b0[0] = 2.0 * _np.real(X[1] * c1)
    b0[1] = 2.0 * _np.real(X[1] * c2 + X[2] * c1)
    b0[2] = 2.0 * _np.real(-X[1] * c2 + X[2] * c1)
    bands = [b0]
    for j in range(3, 3 + eff_level):
        kmax = 1 << (j - 1)
        if 2 * kmax > X.shape[0]:
            break
        rwt1, rwt2 = tables[j - 1]
        low = X[:kmax]
        high = X[kmax:2 * kmax]
        cc = low * rwt1 + high * rwt2
        cr = _np.real(_np.fft.ifft(cc)) * (2.0 * kmax)
        bands.append(cr.astype(_np.float64))
    return bands

def _myw_decompose_undecimated(x, level):
    import numpy as _np
    def _myw_windows(n, level):
        k = _np.arange(n, dtype=_np.float64)
        omega = 2.0 * _np.pi * k / n
        H_list = []
        for j in range(1, level + 1):
            s = float(1 << (j - 1))
            w1 = s * omega
            Hj = _myw_response(w1, ic=2) + _myw_response(w1 - 2.0 * _np.pi, ic=2)
            H_list.append(Hj.astype(_np.complex128))
        return H_list
    x = _np.asarray(x, dtype=_np.float64)
    n0 = x.shape[-1]
    n = _next_pow2(n0)
    if n != n0:
        pad = _np.zeros(n, dtype=_np.float64)
        pad[:n0] = x
        xw = pad
    else:
        xw = x
    X = _np.fft.fft(xw)
    H_list = _myw_windows(n, level)
    bands = []
    power_sum = _np.zeros(n, dtype=_np.float64)
    for Hj in H_list:
        Yj = _np.fft.ifft(X * Hj)
        bands.append(_np.real(Yj[:n0]))
        power_sum += _np.abs(Hj) ** 2
    Aresp = _np.sqrt(_np.clip(1.0 - power_sum, 0.0, 1.0))
    Ya = _np.fft.ifft(X * Aresp)
    A = _np.real(Ya[:n0])
    return [A] + list(reversed(bands))

def compute_wavelet_misfit(obs, syn, n_traces, n_points, wavelet='db4', level=4,
                           l1_weight=0.5, l2_weight=0.5, highfreq_start=2,
                           return_details=False):
    """CPU wavelet misfit from regularized script (MYW or pywt)."""
    from scipy.stats import pearsonr
    import numpy as _np
    total_misfit = 0.0
    low_sum_total = 0.0
    high_sum_total = 0.0
    details = {'bands': []}
    band_include = _compute_band_inclusion_mask(FS, level, WAVELET_PERIOD_MIN_S, WAVELET_PERIOD_MAX_S)
    for i in range(n_traces):
        obs_tr = obs[i * n_points:(i + 1) * n_points]
        syn_tr = syn[i * n_points:(i + 1) * n_points]
        if isinstance(wavelet, str) and wavelet.lower() in ("myw", "meyer-yamada", "meyer_yamada"):
            if MYW_IMPLEMENTATION_MODE == 'fortran':
                obs_coeffs = _myw_fortran_decompose_np(obs_tr, level)
                syn_coeffs = _myw_fortran_decompose_np(syn_tr, level)
            else:
                obs_coeffs = [*_myw_decompose_undecimated(obs_tr, level)]
                syn_coeffs = [*_myw_decompose_undecimated(syn_tr, level)]
        else:
            import pywt
            obs_coeffs = pywt.wavedec(obs_tr, wavelet, level=level)
            syn_coeffs = pywt.wavedec(syn_tr, wavelet, level=level)
        for band, (obs_band, syn_band) in enumerate(zip(obs_coeffs, syn_coeffs)):
            if band < 0 or band >= len(band_include) or not band_include[band]:
                continue
            n_coeff = float(len(obs_band))
            if band < highfreq_start:
                diff = obs_band - syn_band
                if WAVELET_BAND_NORMALIZE_LOW:
                    denom_l1 = np.sum(np.abs(obs_band)) + 1e-12
                    denom_l2 = np.sum(obs_band * obs_band) + 1e-12
                    l1n = np.sum(np.abs(diff)) / denom_l1
                    l2n = np.sum(diff * diff) / denom_l2
                    band_misfit = l1_weight * l1n + l2_weight * l2n
                else:
                    l1 = np.sum(np.abs(diff))
                    l2 = np.sum(diff * diff)
                    band_misfit = (l1_weight * l1 + l2_weight * l2) / n_coeff
                low_sum_total += band_misfit
            else:
                if np.std(obs_band) < 1e-8 or np.std(syn_band) < 1e-8:
                    band_misfit = 1.0
                else:
                    corr, _ = pearsonr(obs_band, syn_band)
                    band_misfit = 1.0 - corr
                high_sum_total += band_misfit
            total_misfit += band_misfit
            if return_details:
                details['bands'].append({'trace': i, 'band': band, 'misfit': band_misfit})
    total_weighted = WAVELET_LOW_GROUP_WEIGHT * low_sum_total + WAVELET_HIGH_GROUP_WEIGHT * high_sum_total
    if return_details:
        details['low_sum'] = low_sum_total
        details['high_sum'] = high_sum_total
        details['l1l2_sum'] = low_sum_total
        details['corr_sum'] = high_sum_total
        details['W_low'] = WAVELET_LOW_GROUP_WEIGHT
        details['W_high'] = WAVELET_HIGH_GROUP_WEIGHT
        return total_weighted, details
    return total_weighted

# GPU-accelerated MYW (optional)
_myw_fortran_window_cache_gpu = {}

def _next_pow2_int(n):
    import math
    return 1 if n <= 1 else 1 << int(math.ceil(math.log2(n)))

def _myw_response_gpu(omega, ic=2):
    import cupy as cp
    pi = cp.pi
    p43 = 4.0 * pi / 3.0
    p23 = 2.0 * pi / 3.0
    w = omega.astype(cp.float64)
    hw = 0.5 * w
    ww = cp.abs(w)
    out = cp.zeros_like(w, dtype=cp.complex128)
    mask = (ww >= p23) & (ww <= 2.0 * p43)
    if not bool(cp.any(mask)):
        return out
    wm = w[mask]
    hwm = 0.5 * wm
    p_vals = cp.empty((2, wm.shape[0]), dtype=cp.float64)
    for i in (1, 2):
        wp = hwm * i
        fw = cp.ones_like(wp)
        for j in (1, 2):
            wf = -wp if j == 1 else wp
            wd1 = p43 - wf
            wd2 = wf - p23
            g1 = cp.where(wd1 <= 0.0, 0.0, cp.exp(-1.0 / (wd1 * wd1)))
            g2 = cp.where(wd2 <= 0.0, 0.0, cp.exp(-1.0 / (wd2 * wd2)))
            wg = g1 / (g1 + g2 + 1e-300)
            fw = fw * wg
        p_vals[i - 1, :] = fw
    cct = p_vals[0, :] - p_vals[1, :]
    cct = cp.clip(cct, 0.0, None)
    pp = cp.exp(-1j * hwm) * cp.sqrt(cct)
    val = pp if ic == 1 else cp.conj(pp)
    out[mask] = val
    return out

def compute_myw_wavelet_misfit_gpu(obs_flat_gpu, syn_flat_gpu, n_traces, n_points, level,
                                   l1_weight, l2_weight, highfreq_start, return_breakdown=False):
    import cupy as cp
    obs_gpu = obs_flat_gpu.reshape((n_traces, n_points))
    syn_gpu = syn_flat_gpu.reshape((n_traces, n_points))
    nfft = _next_pow2_int(n_points)
    if nfft != n_points:
        pad_obs = cp.zeros((n_traces, nfft), dtype=cp.float64)
        pad_syn = cp.zeros((n_traces, nfft), dtype=cp.float64)
        pad_obs[:, :n_points] = obs_gpu
        pad_syn[:, :n_points] = syn_gpu
        obs_use = pad_obs
        syn_use = pad_syn
    else:
        obs_use = obs_gpu
        syn_use = syn_gpu
    # Fortran-faithful path only (to match your main script default)
    X_obs = cp.fft.fft(obs_use, axis=1) / float(nfft)
    X_syn = cp.fft.fft(syn_use, axis=1) / float(nfft)
    import math as _math
    max_level = max(1, int(_math.floor(_math.log2(nfft)) - 2))
    eff_level = int(min(level, max_level))
    key = (nfft, eff_level)
    tables = _myw_fortran_window_cache_gpu.get(key)
    if tables is None:
        tables = []
        for j in range(1, eff_level + 3):
            kmax = 1 << (j - 1)
            is_idx = cp.arange(1, kmax + 1, dtype=cp.float64)
            omega1 = 2.0 * cp.pi * (is_idx - 1.0) / kmax
            omega2 = omega1 + 2.0 * cp.pi
            rwt1 = _myw_response_gpu(omega1, ic=2).astype(cp.complex128)
            rwt2 = _myw_response_gpu(omega2, ic=2).astype(cp.complex128)
            tables.append((rwt1, rwt2))
        _myw_fortran_window_cache_gpu[key] = tables
    c1 = _myw_response_gpu(cp.asarray(2.0 * cp.pi), ic=2)[()]
    c2 = _myw_response_gpu(cp.asarray(1.0 * cp.pi), ic=2)[()]
    n_tr = obs_use.shape[0]
    b0_obs = cp.zeros((n_tr, 3), dtype=cp.float64)
    b0_syn = cp.zeros((n_tr, 3), dtype=cp.float64)
    b0_obs[:, 0] = 2.0 * cp.real(X_obs[:, 1] * c1)
    b0_obs[:, 1] = 2.0 * cp.real(X_obs[:, 1] * c2 + X_obs[:, 2] * c1)
    b0_obs[:, 2] = 2.0 * cp.real(-X_obs[:, 1] * c2 + X_obs[:, 2] * c1)
    b0_syn[:, 0] = 2.0 * cp.real(X_syn[:, 1] * c1)
    b0_syn[:, 1] = 2.0 * cp.real(X_syn[:, 1] * c2 + X_syn[:, 2] * c1)
    b0_syn[:, 2] = 2.0 * cp.real(-X_syn[:, 1] * c2 + X_syn[:, 2] * c1)
    bands_obs = [b0_obs]
    bands_syn = [b0_syn]
    for j in range(3, 3 + eff_level):
        kmax = 1 << (j - 1)
        rwt1, rwt2 = tables[j - 1]
        low_obs = X_obs[:, :kmax]
        high_obs = X_obs[:, kmax:2 * kmax]
        low_syn = X_syn[:, :kmax]
        high_syn = X_syn[:, kmax:2 * kmax]
        cc_obs = low_obs * rwt1 + high_obs * rwt2
        cc_syn = low_syn * rwt1 + high_syn * rwt2
        cr_obs = cp.fft.ifft(cc_obs, axis=1).real * (2.0 * kmax)
        cr_syn = cp.fft.ifft(cc_syn, axis=1).real * (2.0 * kmax)
        bands_obs.append(cr_obs)
        bands_syn.append(cr_syn)
    total = cp.float64(0.0)
    low_sum = cp.float64(0.0)
    high_sum = cp.float64(0.0)
    band_include = _compute_band_inclusion_mask(FS, eff_level, WAVELET_PERIOD_MIN_S, WAVELET_PERIOD_MAX_S)
    for band_idx, (b_obs, b_syn) in enumerate(zip(bands_obs, bands_syn)):
        if band_idx < 0 or band_idx >= len(band_include) or not band_include[band_idx]:
            continue
        n_coeff = float(b_obs.shape[1])
        if band_idx < highfreq_start:
            diff = b_obs - b_syn
            if WAVELET_BAND_NORMALIZE_LOW:
                denom_l1 = cp.sum(cp.abs(b_obs), axis=1) + 1e-12
                denom_l2 = cp.sum(b_obs * b_obs, axis=1) + 1e-12
                l1n = cp.sum(cp.abs(diff), axis=1) / denom_l1
                l2n = cp.sum(diff * diff, axis=1) / denom_l2
                band_per_trace = l1_weight * l1n + l2_weight * l2n
                band_misfit = cp.sum(band_per_trace)
            else:
                l1 = cp.sum(cp.abs(diff))
                l2 = cp.sum(diff * diff)
                band_misfit = (l1_weight * l1 + l2_weight * l2) / n_coeff
            low_sum += band_misfit
        else:
            mean_obs = cp.mean(b_obs, axis=1)
            mean_syn = cp.mean(b_syn, axis=1)
            var_obs = cp.var(b_obs, axis=1)
            var_syn = cp.var(b_syn, axis=1)
            std_obs = cp.sqrt(var_obs)
            std_syn = cp.sqrt(var_syn)
            mask_valid = (std_obs > 1e-8) & (std_syn > 1e-8)
            cov = cp.mean((b_obs - mean_obs[:, None]) * (b_syn - mean_syn[:, None]), axis=1)
            corr = cp.zeros_like(cov)
            corr[mask_valid] = cov[mask_valid] / (std_obs[mask_valid] * std_syn[mask_valid] + 1e-300)
            band_misfit = cp.sum(1.0 - corr) + cp.sum(~mask_valid) * 1.0
            high_sum += band_misfit
        total += band_misfit
    total_weighted = WAVELET_LOW_GROUP_WEIGHT * low_sum + WAVELET_HIGH_GROUP_WEIGHT * high_sum
    if return_breakdown:
        return total_weighted, float(low_sum.get()), float(high_sum.get())
    return total_weighted

def compute_waveform_misfit(obs_full, syn_full, trace_rms, return_details=False):
    """Return total waveform misfit according to configuration (wavelet or SSR).
    obs_full, syn_full: flattened full-length arrays of shape n_traces*N_POINTS.
    Uses the first N_POINTS_USED samples per trace and optional per-trace RMS normalization.
    If return_details=True, also returns a dict with low/high group sums and weights
    when applicable to the selected misfit mode.
    """
    n_traces = N_STATIONS * N_COMPONENTS
    # Build per-trace segments and normalize
    obs_flat = np.zeros(n_traces * N_POINTS_USED, dtype=np.float64)
    syn_flat = np.zeros(n_traces * N_POINTS_USED, dtype=np.float64)
    for i in range(n_traces):
        s_full = i * N_POINTS
        s_tr = i * N_POINTS_USED
        e_tr = (i + 1) * N_POINTS_USED
        o = obs_full[s_full:s_full + N_POINTS_USED]
        s = syn_full[s_full:s_full + N_POINTS_USED]
        if NORMALIZE_TRACES:
            obs_flat[s_tr:e_tr] = o / trace_rms[i]
            syn_flat[s_tr:e_tr] = s / trace_rms[i]
        else:
            obs_flat[s_tr:e_tr] = o
            syn_flat[s_tr:e_tr] = s

    if USE_WAVELET_MISFIT and isinstance(WAVELET_TYPE, str) and WAVELET_TYPE.lower() in ("myw", "meyer-yamada", "meyer_yamada"):
        if USE_GPU_MYW_ACCEL:
            try:
                import cupy as cp
                obs_gpu = cp.asarray(obs_flat)
                syn_gpu = cp.asarray(syn_flat)
                total, low_sum, high_sum = compute_myw_wavelet_misfit_gpu(
                    obs_gpu, syn_gpu, n_traces, N_POINTS_USED,
                    WAVELET_LEVEL, WAVELET_L1_WEIGHT, WAVELET_L2_WEIGHT,
                    WAVELET_HIGHFREQ_START, return_breakdown=True
                )
                if return_details:
                    return float(total), {
                        'low_sum': float(low_sum),
                        'high_sum': float(high_sum),
                        'l1l2_sum': float(low_sum),
                        'corr_sum': float(high_sum),
                        'W_low': WAVELET_LOW_GROUP_WEIGHT,
                        'W_high': WAVELET_HIGH_GROUP_WEIGHT,
                    }
                return float(total)
            except Exception:
                # Fallback to CPU
                pass
        total, det = compute_wavelet_misfit(
            obs_flat, syn_flat, n_traces, N_POINTS_USED,
            wavelet=WAVELET_TYPE, level=WAVELET_LEVEL,
            l1_weight=WAVELET_L1_WEIGHT, l2_weight=WAVELET_L2_WEIGHT,
            highfreq_start=WAVELET_HIGHFREQ_START, return_details=True
        )
        if return_details:
            return float(total), det
        return float(total)
    elif (not USE_WAVELET_MISFIT) and USE_SPECTRAL_GROUP_MISFIT:
        total_or, det_or = compute_spectral_group_misfit(
            obs_flat, syn_flat, n_traces, N_POINTS_USED,
            l1_weight=WAVELET_L1_WEIGHT, l2_weight=WAVELET_L2_WEIGHT,
            band_normalize_low=WAVELET_BAND_NORMALIZE_LOW,
            low_weight=WAVELET_LOW_GROUP_WEIGHT, high_weight=WAVELET_HIGH_GROUP_WEIGHT,
            return_details=True
        )
        if return_details:
            total, det = total_or, det_or
            return float(total), det
        else:
            total, _ = total_or, det_or
            return float(total)
    elif (not USE_WAVELET_MISFIT) and USE_L1L2_CORR_TIME_MISFIT:
        total_or, det_or = compute_time_combined_misfit(
            obs_flat, syn_flat, n_traces, N_POINTS_USED,
            l1_weight=WAVELET_L1_WEIGHT, l2_weight=WAVELET_L2_WEIGHT,
            low_weight=WAVELET_LOW_GROUP_WEIGHT, high_weight=WAVELET_HIGH_GROUP_WEIGHT,
            return_details=True
        )
        if return_details:
            total, det = total_or, det_or
            return float(total), det
        else:
            total, _ = total_or, det_or
            return float(total)
    else:
        # SSR fallback
        diff = obs_flat - syn_flat
        total = float(np.dot(diff, diff))
        if return_details:
            return total, {'low_sum': 0.0, 'high_sum': 0.0, 'W_low': 0.0, 'W_high': 0.0}
        return total


def _freq_band_edges(fs_hz, n_points, period_min_s, period_max_s, num_bands):
    """Compute logarithmically spaced band edges within [f_min, f_max].
    Avoid 0 Hz by starting at at least fs/n_points.
    Returns np.ndarray of length num_bands+1.
    """
    import numpy as _np
    nyq = 0.5 * fs_hz
    f_bin = fs_hz / float(n_points)
    f_min = 0.0 if period_max_s in (None, 0) else max(0.0, 1.0 / float(period_max_s))
    f_max = float(nyq) if period_min_s in (None, 0) else min(nyq, 1.0 / float(period_min_s))
    if f_max <= 0.0:
        f_max = nyq
    if f_min < f_bin:
        f_min = f_bin
    if f_min >= f_max:
        f_min = max(f_bin, min(f_max * 0.5, f_max - f_bin))
    edges = _np.geomspace(f_min, f_max, num_bands + 1)
    return edges


def compute_spectral_group_misfit(obs_flat, syn_flat, n_traces, n_points,
                                  l1_weight=0.5, l2_weight=0.5,
                                  band_normalize_low=False,
                                  low_weight=1.0, high_weight=0.01,
                                  return_details=False):
    """Banded spectral misfit with low-group amplitude L1/L2 and high-group correlation.
    Uses rectangular FFT band windows and inverse transforms to time domain per band.
    """
    import numpy as _np
    from numpy.fft import rfft, irfft, rfftfreq
    from scipy.signal import hilbert

    fs = FS
    n = n_points
    freqs = rfftfreq(n, d=1.0 / fs)
    edges = _freq_band_edges(fs, n, WAVELET_PERIOD_MIN_S, WAVELET_PERIOD_MAX_S, FREQ_GROUP_NUM_BANDS)

    # Determine split frequency
    if CRITICAL_SCALE_SECONDS and CRITICAL_SCALE_SECONDS > 0:
        f_crit = 1.0 / float(CRITICAL_SCALE_SECONDS)
    else:
        f_crit = float(_np.sqrt(edges[0] * edges[-1]))  # geometric midpoint as fallback

    global _spectral_summary_printed
    if SPECTRAL_BAND_SUMMARY and not _spectral_summary_printed:
        parts = []
        for i in range(len(edges) - 1):
            f_lo, f_hi = edges[i], edges[i + 1]
            f_c = _np.sqrt(f_lo * f_hi)
            grp = 'LOW ' if f_c <= f_crit else 'HIGH'
            parts.append(f"[{f_lo:.3f}-{f_hi:.3f}]Hz->{grp}")
        print("Spectral bands:", ", ".join(parts[:SPECTRAL_BAND_DIAG_MAX]))
        _spectral_summary_printed = True

    low_sum = 0.0
    high_sum = 0.0

    for ti in range(n_traces):
        s0 = ti * n_points
        s1 = (ti + 1) * n_points
        x = obs_flat[s0:s1]
        y = syn_flat[s0:s1]
        X = rfft(x)
        Y = rfft(y)

        for bi in range(len(edges) - 1):
            f_lo, f_hi = edges[bi], edges[bi + 1]
            mask = (freqs >= f_lo) & (freqs < f_hi if bi < len(edges) - 2 else freqs <= f_hi)
            if not _np.any(mask):
                continue
            # Band-limited time series via masked spectra
            Xb = _np.zeros_like(X)
            Yb = _np.zeros_like(Y)
            Xb[mask] = X[mask]
            Yb[mask] = Y[mask]
            xb = irfft(Xb, n=n)
            yb = irfft(Yb, n=n)

            f_c = _np.sqrt(f_lo * f_hi)
            if f_c <= f_crit:
                diff = xb - yb
                if band_normalize_low:
                    denom_l1 = _np.sum(_np.abs(xb)) + 1e-12
                    denom_l2 = _np.sum(xb * xb) + 1e-12
                    l1n = _np.sum(_np.abs(diff)) / denom_l1
                    l2n = _np.sum(diff * diff) / denom_l2
                    band_mis = l1_weight * l1n + l2_weight * l2n
                else:
                    l1 = _np.sum(_np.abs(diff))
                    l2 = _np.sum(diff * diff)
                    band_mis = (l1_weight * l1 + l2_weight * l2) / float(n)
                low_sum += float(band_mis)
            else:
                # Correlation-based misfit (optionally envelope correlation)
                if USE_ENVELOPE_CORRELATION_SPECTRAL:
                    ex = _np.abs(hilbert(xb))
                    ey = _np.abs(hilbert(yb))
                    sx = _np.std(ex)
                    sy = _np.std(ey)
                    if sx < FREQ_GROUP_MIN_STD or sy < FREQ_GROUP_MIN_STD:
                        band_mis = 1.0
                    else:
                        corr = _np.corrcoef(ex, ey)[0, 1]
                        band_mis = 1.0 - float(corr)
                else:
                    sx = _np.std(xb)
                    sy = _np.std(yb)
                    if sx < FREQ_GROUP_MIN_STD or sy < FREQ_GROUP_MIN_STD:
                        band_mis = 1.0
                    else:
                        corr = _np.corrcoef(xb, yb)[0, 1]
                        band_mis = 1.0 - float(corr)
                high_sum += float(band_mis)

    total = low_weight * low_sum + high_weight * high_sum
    if return_details:
        return total, {
            'low_sum': low_sum,
            'high_sum': high_sum,
            'W_low': low_weight,
            'W_high': high_weight,
            'l1l2_sum': low_sum,
            'corr_sum': high_sum,
        }
    return total

def _gpu_hilbert(x_gpu, cp):
    """Return analytic signal of real x using GPU rFFT (simple Hilbert)."""
    n = x_gpu.shape[-1]
    X = cp.fft.rfft(x_gpu, n=n)
    h = cp.zeros_like(X)
    n_rfft = X.shape[-1]
    # DC and Nyquist (if even) stay 1, positive freqs multiplied by 2
    h[0] = 1.0
    if n % 2 == 0:  # even length includes Nyquist bin
        h[-1] = 1.0
        h[1:-1] = 2.0
    else:
        h[1:] = 2.0
    Xh = X * h
    return cp.fft.irfft(Xh, n=n)

def compute_spectral_group_misfit_gpu(obs_flat_gpu, syn_flat_gpu, n_traces, n_points,
                                      l1_weight=0.5, l2_weight=0.5,
                                      band_normalize_low=False,
                                      low_weight=1.0, high_weight=0.01,
                                      return_details=False, cp=None):
    """GPU version of banded spectral misfit (low-group amplitude L1/L2, high-group correlation)."""
    if cp is None:
        import cupy as cp  # fallback
    freqs = cp.fft.rfftfreq(n_points, d=1.0 / FS)
    # Build edges on CPU then send to GPU (logspace not in cupy older versions)
    edges_cpu = _freq_band_edges(FS, n_points, WAVELET_PERIOD_MIN_S, WAVELET_PERIOD_MAX_S, FREQ_GROUP_NUM_BANDS)
    edges = cp.asarray(edges_cpu)
    if CRITICAL_SCALE_SECONDS and CRITICAL_SCALE_SECONDS > 0:
        f_crit = 1.0 / float(CRITICAL_SCALE_SECONDS)
    else:
        f_crit = float((edges[0] * edges[-1])**0.5)
    low_sum = cp.float64(0.0)
    high_sum = cp.float64(0.0)
    for ti in range(n_traces):
        s0 = ti * n_points
        s1 = (ti + 1) * n_points
        x = obs_flat_gpu[s0:s1]
        y = syn_flat_gpu[s0:s1]
        X = cp.fft.rfft(x)
        Y = cp.fft.rfft(y)
        for bi in range(edges.shape[0] - 1):
            f_lo = edges[bi]
            f_hi = edges[bi + 1]
            if bi < edges.shape[0] - 2:
                mask = (freqs >= f_lo) & (freqs < f_hi)
            else:
                mask = (freqs >= f_lo) & (freqs <= f_hi)
            if not bool(mask.any()):
                continue
            Xb = cp.zeros_like(X)
            Yb = cp.zeros_like(Y)
            Xb[mask] = X[mask]
            Yb[mask] = Y[mask]
            xb = cp.fft.irfft(Xb, n=n_points)
            yb = cp.fft.irfft(Yb, n=n_points)
            f_c = cp.sqrt(f_lo * f_hi)
            if f_c <= f_crit:
                diff = xb - yb
                if band_normalize_low:
                    denom_l1 = cp.sum(cp.abs(xb)) + 1e-12
                    denom_l2 = cp.sum(xb * xb) + 1e-12
                    l1n = cp.sum(cp.abs(diff)) / denom_l1
                    l2n = cp.sum(diff * diff) / denom_l2
                    band_mis = l1_weight * l1n + l2_weight * l2n
                else:
                    l1 = cp.sum(cp.abs(diff))
                    l2 = cp.sum(diff * diff)
                    band_mis = (l1_weight * l1 + l2_weight * l2) / float(n_points)
                low_sum += band_mis
            else:
                if USE_ENVELOPE_CORRELATION_SPECTRAL:
                    ex = cp.abs(_gpu_hilbert(xb, cp))
                    ey = cp.abs(_gpu_hilbert(yb, cp))
                    sx = cp.std(ex)
                    sy = cp.std(ey)
                    if sx < FREQ_GROUP_MIN_STD or sy < FREQ_GROUP_MIN_STD:
                        band_mis = 1.0
                    else:
                        cov = cp.mean((ex - cp.mean(ex)) * (ey - cp.mean(ey)))
                        corr = cov / (sx * sy + 1e-300)
                        band_mis = 1.0 - float(corr)
                else:
                    sx = cp.std(xb)
                    sy = cp.std(yb)
                    if sx < FREQ_GROUP_MIN_STD or sy < FREQ_GROUP_MIN_STD:
                        band_mis = 1.0
                    else:
                        cov = cp.mean((xb - cp.mean(xb)) * (yb - cp.mean(yb)))
                        corr = cov / (sx * sy + 1e-300)
                        band_mis = 1.0 - float(corr)
                high_sum += band_mis
    total = low_weight * low_sum + high_weight * high_sum
    if return_details:
        return float(total), {
            'low_sum': float(low_sum),
            'high_sum': float(high_sum),
            'W_low': low_weight,
            'W_high': high_weight,
            'l1l2_sum': float(low_sum),
            'corr_sum': float(high_sum),
        }
    return float(total)

_AMP_BAND_MASKS = {}


def _amp_band_masks(n_points, xp):
    key = (n_points, xp.__name__)
    if key not in _AMP_BAND_MASKS:
        f = np.fft.rfftfreq(n_points, DT)
        edges = [float(e) for e in AMP_MISFIT_BANDS_HZ]
        _AMP_BAND_MASKS[key] = [xp.asarray((f >= lo) & (f < hi)) for lo, hi in zip(edges[:-1], edges[1:])]
    return _AMP_BAND_MASKS[key]


def compute_amp_misfit(obs, syn, n_traces, n_points, xp=np):
    """Sum over stations [and AMP_MISFIT_BANDS_HZ bands] of log(RMS_syn / RMS_obs)^2 for (n_traces, n_points) arrays
    (numpy or cupy). A station is N_COMPONENTS consecutive traces; the per-trace normalisation cancels within it."""
    if AMP_MISFIT_WEIGHT <= 0.0:
        return 0.0
    n_sta = n_traces // N_COMPONENTS
    o = obs.reshape(n_sta, N_COMPONENTS, n_points)
    s = syn.reshape(n_sta, N_COMPONENTS, n_points)
    lo_clip, hi_clip = float(AMP_MISFIT_CLIP), 1.0 / float(AMP_MISFIT_CLIP)
    if not AMP_MISFIT_BANDS_HZ:
        r = xp.sqrt(xp.sum(s * s, axis=(1, 2)) / xp.maximum(xp.sum(o * o, axis=(1, 2)), 1e-300))
        lr = xp.log(xp.clip(r, lo_clip, hi_clip))
        return float(xp.sum(lr * lr))
    po = xp.abs(xp.fft.rfft(o, axis=-1)) ** 2
    ps = xp.abs(xp.fft.rfft(s, axis=-1)) ** 2
    total = 0.0
    for m in _amp_band_masks(n_points, xp):
        r = xp.sqrt(xp.sum(ps[..., m], axis=(1, 2)) / xp.maximum(xp.sum(po[..., m], axis=(1, 2)), 1e-300))
        lr = xp.log(xp.clip(r, lo_clip, hi_clip))
        total += float(xp.sum(lr * lr))
    return total


def compute_time_combined_misfit_gpu(obs_flat_gpu, syn_flat_gpu, n_traces, n_points,
                                     l1_weight=0.5, l2_weight=0.5,
                                     low_weight=1.0, high_weight=0.01,
                                     return_details=False, cp=None):
    """GPU time combined misfit (L1/L2 + correlation per trace), fully vectorized."""
    if cp is None:
        import cupy as cp

    # Reshape to (n_traces, n_points) for vectorized operations
    obs = obs_flat_gpu.reshape(n_traces, n_points)
    syn = syn_flat_gpu.reshape(n_traces, n_points)
    diff = obs - syn

    # L1/L2 low-group misfit: vectorized across all traces
    l1_per_trace = cp.sum(cp.abs(diff), axis=1)
    l2_per_trace = cp.sum(diff * diff, axis=1)
    low_per_trace = (l1_weight * l1_per_trace + l2_weight * l2_per_trace) / float(n_points)
    low_sum = cp.sum(low_per_trace)

    # Correlation high-group misfit: vectorized
    if USE_ENVELOPE_CORRELATION_TIME:
        # Hilbert transform per trace
        obs_env = cp.abs(_gpu_hilbert_batch(obs, cp))
        syn_env = cp.abs(_gpu_hilbert_batch(syn, cp))
        x_data = obs_env
        y_data = syn_env
    else:
        x_data = obs
        y_data = syn

    # Compute correlation per trace in parallel
    x_mean = cp.mean(x_data, axis=1, keepdims=True)
    y_mean = cp.mean(y_data, axis=1, keepdims=True)
    x_std = cp.std(x_data, axis=1)
    y_std = cp.std(y_data, axis=1)

    # Covariance
    cov = cp.mean((x_data - x_mean) * (y_data - y_mean), axis=1)

    # Correlation coefficient with safety checks
    valid_mask = (x_std >= FREQ_GROUP_MIN_STD) & (y_std >= FREQ_GROUP_MIN_STD)
    corr = cp.zeros(n_traces, dtype=cp.float64)
    corr[valid_mask] = cov[valid_mask] / (x_std[valid_mask] * y_std[valid_mask] + 1e-300)

    # Misfit per trace: 1-corr if valid, else 1.0
    high_per_trace = cp.where(valid_mask, 1.0 - corr, 1.0)
    high_sum = cp.sum(high_per_trace)

    amp_sum = compute_amp_misfit(obs, syn, n_traces, n_points, cp)
    total = low_weight * low_sum + high_weight * high_sum + AMP_MISFIT_WEIGHT * amp_sum
    if return_details:
        return float(total), {
            'low_sum': float(low_sum),
            'high_sum': float(high_sum),
            'W_low': low_weight,
            'W_high': high_weight,
            'l1l2_sum': float(low_sum),
            'corr_sum': float(high_sum),
            'amp_sum': float(amp_sum),
            'W_amp': AMP_MISFIT_WEIGHT,
        }
    return float(total)


def _gpu_hilbert_batch(x_gpu, cp):
    """Batched Hilbert transform for (n_traces, n_points) array on GPU."""
    n = x_gpu.shape[-1]
    X = cp.fft.rfft(x_gpu, n=n, axis=-1)
    h = cp.zeros((x_gpu.shape[0], X.shape[-1]), dtype=X.dtype)
    # DC and Nyquist stay 1, positive freqs multiplied by 2
    h[:, 0] = 1.0
    if n % 2 == 0:
        h[:, -1] = 1.0
        h[:, 1:-1] = 2.0
    else:
        h[:, 1:] = 2.0
    return cp.fft.irfft(X * h, n=n, axis=-1)


def compute_time_combined_misfit(obs_flat, syn_flat, n_traces, n_points,
                                 l1_weight=0.5, l2_weight=0.5,
                                 low_weight=1.0, high_weight=0.01,
                                 return_details=False):
    """Combined time-domain misfit: low group L1/L2 amplitude, high group correlation, full-band.
    Misfit is accumulated per trace to keep correlation stable.
    """
    import numpy as _np
    from scipy.signal import hilbert

    low_sum = 0.0
    high_sum = 0.0
    for ti in range(n_traces):
        s0 = ti * n_points
        s1 = (ti + 1) * n_points
        x = obs_flat[s0:s1]
        y = syn_flat[s0:s1]
        diff = x - y
        l1 = _np.sum(_np.abs(diff))
        l2 = _np.sum(diff * diff)
        low_sum += (l1_weight * l1 + l2_weight * l2) / float(n_points)

        if USE_ENVELOPE_CORRELATION_TIME:
            ex = _np.abs(hilbert(x))
            ey = _np.abs(hilbert(y))
            sx = _np.std(ex)
            sy = _np.std(ey)
            if sx < FREQ_GROUP_MIN_STD or sy < FREQ_GROUP_MIN_STD:
                mis = 1.0
            else:
                corr = _np.corrcoef(ex, ey)[0, 1]
                mis = 1.0 - float(corr)
        else:
            sx = _np.std(x)
            sy = _np.std(y)
            if sx < FREQ_GROUP_MIN_STD or sy < FREQ_GROUP_MIN_STD:
                mis = 1.0
            else:
                corr = _np.corrcoef(x, y)[0, 1]
                mis = 1.0 - float(corr)
        high_sum += mis

    amp_sum = compute_amp_misfit(obs_flat.reshape(n_traces, n_points), syn_flat.reshape(n_traces, n_points), n_traces, n_points, _np)
    total = low_weight * low_sum + high_weight * high_sum + AMP_MISFIT_WEIGHT * amp_sum
    if return_details:
        return total, {
            'low_sum': low_sum,
            'high_sum': high_sum,
            'W_low': low_weight,
            'W_high': high_weight,
            'l1l2_sum': low_sum,
            'corr_sum': high_sum,
            'amp_sum': amp_sum,
            'W_amp': AMP_MISFIT_WEIGHT,
        }
    return total


def _print_wavelet_group_summary(fs_hz, level):
    """One-shot summary of wavelet bands: frequency ranges and LOW/HIGH classification.
    Uses the same inclusion mask and grouping threshold as compute_wavelet_misfit.
    """
    import numpy as _np
    global _wavelet_summary_printed
    if _wavelet_summary_printed or not SPECTRAL_BAND_SUMMARY:
        return
    band_include = _compute_band_inclusion_mask(fs_hz, level, WAVELET_PERIOD_MIN_S, WAVELET_PERIOD_MAX_S)
    parts = []
    # Band 0 (Approximation): [0, a_hi]
    sL = 1 << (max(level, 1) - 1)
    a_hi = fs_hz / (3.0 * sL)
    if 0 < len(band_include) and band_include[0]:
        grp = 'LOW ' if 0 < WAVELET_HIGHFREQ_START else 'HIGH'
        parts.append(f"A:[0.000-{a_hi:.3f}]Hz->{grp}")
    # Detail bands 1..level
    for band_idx in range(1, level + 1):
        if band_idx >= len(band_include) or not band_include[band_idx]:
            continue
        j = level - (band_idx - 1)
        s = 1 << (j - 1)
        flo = fs_hz / (3.0 * s)
        fhi = 4.0 * fs_hz / (3.0 * s)
        grp = 'LOW ' if band_idx < WAVELET_HIGHFREQ_START else 'HIGH'
        parts.append(f"B{band_idx}:[{flo:.3f}-{fhi:.3f}]Hz->{grp}")
    if parts:
        # Respect the same cap used for spectral summary
        to_show = parts if SPECTRAL_BAND_DIAG_MAX <= 0 else parts[:SPECTRAL_BAND_DIAG_MAX]
    # Use the same label as spectral summary for consistency with main script
    print("Spectral bands:", ", ".join(to_show))
    _wavelet_summary_printed = True


def calibrate_initial_temperature(x, bounds, G_matrix, contribs, d_syn, f_curr,
                                  d_obs_f, trace_rms, rng, subfault_distances,
                                  warmup_moves=800,
                                  step_slip=0.10, step_rake=10.0,
                                  step_t1=0.20, step_t2=0.20, step_rup_vel=0.10,
                                  target_uphill_accept=0.25,
                                  Gss_f_list=None, Gds_f_list=None, static_gnss=None, fast_eval=None):
    """Estimate a good T0 by sampling positive ΔE from random single-parameter proposals.
    We set T0 so that the uphill acceptance probability at ΔE_median equals target_uphill_accept.
    For Metropolis:   p = exp(-ΔE/T)         => T = ΔE / (-ln p)
    For Heat-bath:    p = 1/(1+exp(ΔE/T))    => T = ΔE / ln((1-p)/p)
    fast_eval(sf, params_eval) -> waveform misfit of the current model with subfault sf replaced (a fast move path):
    when given, the waveform part of ΔE is fast_eval(proposed) - fast_eval(current parameters of sf), and
    contribs / d_syn are not used (pass None).
    """
    n_traces = N_STATIONS * N_COMPONENTS
    pos_dEs = []

    # Local copies to avoid changing caller state
    d_syn_curr = d_syn.copy() if fast_eval is None else None
    contribs_local = list(contribs) if fast_eval is None else None
    wave_base_fast = {}  # fast path: waveform misfit with the current parameters of subfault sf, through fast_eval
    d_static_curr = static_gnss_forward(x, static_gnss) if static_gnss is not None else None
    # Recompute the base misfit on the same (CPU) code path used for the proposals below.
    # The caller's f_curr may come from the GPU reduction, which differs from the CPU value
    # by round-off (~1e-13); with that offset every no-op proposal registers a spurious
    # positive dE of one ULP and the median collapses to ~1e-14 (observed 2026-11-06,
    # seen in one run: T0 = 5e-14 < T_MIN, so the annealing loop never ran).
    # Fast path: the waveform part of dE is a difference of two fast_eval values, so the base holds no waveform term.
    f_base_wave = (compute_waveform_misfit(d_obs_f, apply_filter_if_needed(d_syn_curr), trace_rms)
                   if fast_eval is None else 0.0)
    f_base_static = compute_static_gnss_misfit(d_static_curr, static_gnss) if static_gnss is not None else 0.0
    f_base_reg = compute_regularization_terms(x)['total'] if REGULARIZE else 0.0
    f_base = f_base_wave + f_base_static + f_base_reg
    if fast_eval is None and abs(f_base - f_curr) > 1e-6 * max(1.0, abs(f_curr)):
        print(f"[T0 calibrate] WARNING: CPU base misfit {f_base:.6e} differs from caller's {f_curr:.6e}")
    # Ignore round-off level differences (no-op proposals, e.g. rake/timing changes at zero slip).
    dE_tol = 1e-9 * max(1.0, abs(f_base if fast_eval is None else f_curr))

    for _ in range(int(max(1, warmup_moves))):
        sf = rng.integers(0, N_SUBFAULTS)
        _whichs = list(_ALLOWED_WHICH) if MOVE_ALL_PARAMS else [_ALLOWED_WHICH[rng.integers(0, len(_ALLOWED_WHICH))]]
        base = 4 * sf
        dist = float(subfault_distances[sf])
        params_k = [x[base+0], x[base+1], x[base+2], x[base+3], x[4*N_SUBFAULTS + sf]]  # rupture velocity stored
        for which in _whichs:
            if which == 0:
                params_k[0] = propose_param(rng, params_k[0], bounds[base], step_slip)  # per-patch bounds: (0, 0) on fixed-zero planes/subfaults
            elif which == 1:
                params_k[1] = propose_param(rng, params_k[1], _rake_bounds(sf), step_rake, wrap=(_rake_bounds(sf)[1] - _rake_bounds(sf)[0] >= 360.0))
            elif which == 2:
                params_k[2] = propose_param(rng, params_k[2], T1_BOUNDS, step_t1)
            elif which == 3:
                params_k[3] = propose_param(rng, params_k[3], T2_BOUNDS, step_t2)
            else:
                # Propose directly in rupture velocity space (m/s)
                vmin = V_RUP_MIN * 1000.0
                vmax = V_RUP_MAX * 1000.0
                v_curr = max(float(params_k[4]), 1e-6)
                v_prop = propose_param(rng, v_curr, (vmin, vmax), step_rup_vel)
                params_k[4] = v_prop  # store velocity
        which = min(_whichs)  # 0 when slip changed (static GNSS update)

        # Compute delta contribution for this subfault
        # Convert stored velocity to rupture time for forward model
        t_eval = dist / max(params_k[4], 1e-6)
        params_eval = (
            params_k[0], params_k[1], *_rise_pair(params_k[0], params_k[2], params_k[3]), t_eval, params_k[4]
        )
        if fast_eval is not None:
            if sf not in wave_base_fast:
                params_c = [x[base+0], x[base+1], x[base+2], x[base+3], x[4*N_SUBFAULTS + sf]]
                params_eval_c = (
                    params_c[0], params_c[1], *_rise_pair(params_c[0], params_c[2], params_c[3]), dist / max(params_c[4], 1e-6), params_c[4]
                )
                wave_base_fast[sf] = fast_eval(sf, params_eval_c)
            f_prop_wave = fast_eval(sf, params_eval) - wave_base_fast[sf]
        else:
            if Gss_f_list is not None and Gds_f_list is not None and Gss_f_list[sf] is not None:
                contrib_new = subfault_forward_contrib_from_fft(params_eval, Gss_f_list[sf], Gds_f_list[sf])
            else:
                G_ss_k = G_matrix[:, 2*sf].reshape((n_traces, N_POINTS))
                G_ds_k = G_matrix[:, 2*sf + 1].reshape((n_traces, N_POINTS))
                contrib_new = subfault_forward_contrib(sf, params_eval, G_ss_k, G_ds_k)
            delta = contrib_new - contribs_local[sf]

            d_syn_prop = d_syn_curr + delta
            d_syn_prop_f = apply_filter_if_needed(d_syn_prop)
            f_prop_wave = compute_waveform_misfit(d_obs_f, d_syn_prop_f, trace_rms)
        if static_gnss is not None:
            d_static_prop = d_static_curr + static_gnss_delta(sf, x[base+0], x[base+1], params_k[0], params_k[1], static_gnss)
            f_prop_static = compute_static_gnss_misfit(d_static_prop, static_gnss)
        else:
            f_prop_static = 0.0
        if REGULARIZE:
            x_prop = x.copy()
            x_prop[base+0] = params_k[0]
            x_prop[base+1] = params_k[1]
            x_prop[base+2] = params_k[2]
            x_prop[base+3] = params_k[3]
            x_prop[4*N_SUBFAULTS + sf] = params_k[4]  # store velocity
            reg_prop = compute_regularization_terms(x_prop)
            f_prop = f_prop_wave + f_prop_static + reg_prop['total']
        else:
            f_prop = f_prop_wave + f_prop_static
        dE = f_prop - f_base
        if dE > dE_tol:
            pos_dEs.append(dE)

    if len(pos_dEs) < 5:
        # Fallback: use |ΔE| median if few uphill moves sampled
        all_dEs = np.array(pos_dEs if pos_dEs else [1.0], dtype=np.float64)
        dE_med = float(np.median(np.abs(all_dEs)))
        print(f"[T0 calibrate] Insufficient uphill samples (n={len(pos_dEs)}). Using fallback dE_med={dE_med:.3e}")
    else:
        dE_med = float(np.median(pos_dEs))
        print(f"[T0 calibrate] Positive ΔE samples: n={len(pos_dEs)}, median={dE_med:.3e}")

    p = float(target_uphill_accept)
    p = min(max(p, 1e-3), 0.49)  # ensure < 0.5 for uphill-only acceptance
    if ACCEPTANCE_MODE == 'metropolis':
        T0 = dE_med / (-math.log(p)) if p > 0 else max(dE_med, 1e-6)
    else:  # heatbath
        denom = math.log((1.0 - p) / p)
        T0 = dE_med / denom if denom > 1e-12 else max(dE_med, 1e-6)
    print(f"[T0 calibrate] Target uphill accept={target_uphill_accept:.2f} => T0≈{T0:.3e}")
    if T0 <= 10.0 * T_MIN:
        # The outer loop runs while T > T_MIN; a T0 at or below T_MIN would skip the annealing entirely.
        T0_floor = 1000.0 * T_MIN
        print(f"[T0 calibrate] WARNING: calibrated T0={T0:.3e} is within 10x of T_MIN={T_MIN:.1e}; "
              f"using T0={T0_floor:.3e} instead (check the proposal steps / misfit scale)")
        T0 = T0_floor
    return T0



class _FastGPUMove:
    """Fast GPU evaluation of one SA proposal (FAST_GPU_MOVE): the same forward model and misfit as
    subfault_forward_contrib_from_fft_gpu + compute_time_combined_misfit_gpu (L1/L2 + correlation + amplitude term,
    per-station RMS normalisation), in about ten kernel launches per move instead of about seventy:
      * the slip-rate function sampled on the GPU (create_sinusoidal_stf formula) instead of the CPU + upload,
      * rake, slip and patch smear folded into one spectrum -> one inverse FFT,
      * the shortest FFT length that still holds the linear convolution over the N_POINTS samples used (N_POINTS + the
        longest slip-rate function + the patch-smear boxcar), so nothing wraps into the window (the engine uses
        N_PAD = 2 N_POINTS),
      * one kernel for the rupture shift, d_syn + new - old, normalisation and the L1/L2 / correlation sums,
      * one kernel for the amplitude-band powers and one for the final misfit; observed-side terms computed once,
      * the misfit returned as a device scalar: the engine reads it after its CPU work (GNSS, regularisation).
    FAST_GPU_DTYPE 'float64' = the engine's arithmetic; 'float32' = single-precision spectra and traces, sums in double."""

    _SRC = r"""
#include <cupy/complex.cuh>
extern "C" __global__ void move_stats(const T* x, const T* dsyn, const T* vm, const int ns, const T* cold,
                                      const T* inv_rms, const int n, const int npad,
                                      T* cnew, T* prop, T* y, double* out) {
  const int tr = blockIdx.x; const size_t off = (size_t)tr * n; const size_t offv = (size_t)tr * npad;
  const double w = inv_rms[tr];
  double a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const int j = i - (ns > 0 ? ns : 0);
    const T c = (j >= 0) ? vm[offv + j] : (T)0; cnew[off + i] = c;
    double p = (double)dsyn[off + i] + ((double)c - (double)cold[off + i]); prop[off + i] = (T)p;
    double yy = p * w; y[off + i] = (T)yy; double xx = x[off + i]; double d = xx - yy;
    a0 += fabs(d); a1 += d * d; a2 += yy; a3 += yy * yy; a4 += xx * yy; }
  __shared__ double s[5][256];
  s[0][threadIdx.x] = a0; s[1][threadIdx.x] = a1; s[2][threadIdx.x] = a2; s[3][threadIdx.x] = a3; s[4][threadIdx.x] = a4;
  __syncthreads();
  for (int st = blockDim.x / 2; st > 0; st >>= 1) {
    if (threadIdx.x < st) for (int k = 0; k < 5; k++) s[k][threadIdx.x] += s[k][threadIdx.x + st];
    __syncthreads(); }
  if (threadIdx.x == 0) for (int k = 0; k < 5; k++) out[tr * 5 + k] = s[k][0];
}
extern "C" __global__ void band_power(const complex<T>* Y, const int nf, const int* lo, const int* hi, const int nbands,
                                      double* bp) {
  const int tr = blockIdx.x; __shared__ double s[128];
  for (int b = 0; b < nbands; b++) {
    double a = 0;
    for (int k = lo[b] + threadIdx.x; k < hi[b]; k += blockDim.x) { complex<T> z = Y[(size_t)tr * nf + k];
      double re = (double)z.real(), im = (double)z.imag(); a += re * re + im * im; }
    s[threadIdx.x] = a; __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) { if (threadIdx.x < st) s[threadIdx.x] += s[threadIdx.x + st]; __syncthreads(); }
    if (threadIdx.x == 0) bp[tr * nbands + b] = s[0];
    __syncthreads(); }
}
extern "C" __global__ void finalize(const double* sm, const double* mx, const double* sx, const double* sxx,
                                    const double* bp, const double* Po, const int ntr, const int ncomp, const int nbands,
                                    const int n, const double l1w, const double l2w, const double lw, const double hw,
                                    const double aw, const double minstd, const double clo, const double chi, double* total) {
  __shared__ double s[256]; double acc = 0;
  for (int tr = threadIdx.x; tr < ntr; tr += blockDim.x) {
    const double* q = sm + tr * 5;
    const double my = q[2] / n; const double vy = q[3] / n - my * my; const double sy = sqrt(vy > 0 ? vy : 0.0);
    const double cov = q[4] / n - mx[tr] * my;
    const bool valid = (sx[tr] >= minstd) && (sy >= minstd);
    acc += lw * (l1w * q[0] + l2w * q[1]) / (double)n + hw * (valid ? 1.0 - cov / (sx[tr] * sy + 1e-300) : 1.0); }
  if (aw > 0) {
    const int nsta = ntr / ncomp;
    if (nbands > 0) {
      for (int t = threadIdx.x; t < nsta * nbands; t += blockDim.x) {
        const int st = t / nbands, b = t % nbands; double ps = 0;
        for (int c = 0; c < ncomp; c++) ps += bp[(st * ncomp + c) * nbands + b];
        double r = sqrt(ps / fmax(Po[b * nsta + st], 1e-300)); r = fmin(fmax(r, clo), chi);
        const double lr = log(r); acc += aw * lr * lr; }
    } else {
      for (int st = threadIdx.x; st < nsta; st += blockDim.x) {
        double ps = 0, po = 0;
        for (int c = 0; c < ncomp; c++) { ps += sm[(st * ncomp + c) * 5 + 3]; po += sxx[st * ncomp + c]; }
        double r = sqrt(ps / fmax(po, 1e-300)); r = fmin(fmax(r, clo), chi);
        const double lr = log(r); acc += aw * lr * lr; } } }
  s[threadIdx.x] = acc; __syncthreads();
  for (int st = blockDim.x / 2; st > 0; st >>= 1) { if (threadIdx.x < st) s[threadIdx.x] += s[threadIdx.x + st]; __syncthreads(); }
  if (threadIdx.x == 0) total[0] = s[0];
}"""

    @staticmethod
    def _fast_size(n):
        while True:
            m = n
            for f in (2, 3, 5, 7):
                while m % f == 0:
                    m //= f
            if m == 1:
                return n
            n += 1

    def __init__(self, G_matrix_gpu, d_obs_gpu, trace_rms, cp):
        self.cp = cp
        self.f32 = (str(FAST_GPU_DTYPE) == 'float32')
        self.rt, self.ct = (cp.float32, cp.complex64) if self.f32 else (cp.float64, cp.complex128)
        T = 'float' if self.f32 else 'double'
        self.ntr = ntr = N_STATIONS * N_COMPONENTS
        g = globals()
        rise_max = float(T1_BOUNDS[1]) + float(T2_BOUNDS[1])
        if g.get('RISE_TIME_MODE', None) == 'slip_scaled':
            rise_max = max(rise_max, float(g.get('RISE_MAX_S', 0.0)))
        smear_s = PATCH_SMEAR_KM * 1000.0 / (V_RUP_MIN * 1000.0) if PATCH_SMEAR_KM > 0.0 else 0.0
        self.npad = min(N_PAD, self._fast_size(N_POINTS + int(math.ceil((rise_max + smear_s) / DT)) + 8))
        G3 = G_matrix_gpu.reshape(ntr, N_POINTS, 2 * N_SUBFAULTS)
        self.Gss, self.Gds = [], []
        for k in range(N_SUBFAULTS):
            self.Gss.append(cp.fft.rfft(cp.ascontiguousarray(G3[:, :, 2 * k]), n=self.npad, axis=1).astype(self.ct))
            self.Gds.append(cp.fft.rfft(cp.ascontiguousarray(G3[:, :, 2 * k + 1]), n=self.npad, axis=1).astype(self.ct))
        rms = cp.asarray(np.asarray(trace_rms, dtype=np.float64))
        x = d_obs_gpu.reshape(ntr, N_POINTS).astype(cp.float64) / rms[:, None]
        self.x = x.astype(self.rt)
        self.mx, self.sx = x.mean(axis=1), cp.sqrt(x.var(axis=1))
        self.sxx = cp.sum(x * x, axis=1)
        self.inv = (1.0 / rms).astype(self.rt)
        self.fk = cp.asarray(np.fft.rfftfreq(self.npad, DT))
        lo, hi, Po = [], [], []
        if AMP_MISFIT_WEIGHT > 0.0 and AMP_MISFIT_BANDS_HZ:
            f_n = np.fft.rfftfreq(N_POINTS, DT)
            e = [float(v) for v in AMP_MISFIT_BANDS_HZ]
            X = cp.fft.rfft(x, axis=-1)
            for a, b in zip(e[:-1], e[1:]):
                idx = np.flatnonzero((f_n >= a) & (f_n < b))
                if idx.size == 0 or np.any(np.diff(idx) != 1):
                    raise ValueError(f'amplitude band {a}-{b} Hz: no contiguous bins')
                lo.append(int(idx[0])); hi.append(int(idx[-1]) + 1)
                Po.append(cp.sum(cp.abs(X[:, lo[-1]:hi[-1]]) ** 2, axis=1).reshape(-1, N_COMPONENTS).sum(axis=1))
        self.nbands = len(lo)
        self.lo = cp.asarray(np.array(lo or [0], np.int32)); self.hi = cp.asarray(np.array(hi or [0], np.int32))
        self.Po = cp.stack(Po).ravel() if Po else cp.zeros(1)
        self.stf_k = cp.ElementwiseKernel(
            'int32 n1, int32 n2, float64 T1, float64 T2, float64 dt', 'float64 out',
            '''double t = i * dt; double tt = T1 + T2;
               if (i < n1) out = (1.0 - cos(M_PI * t / T1)) / tt;
               else if (i < n1 + n2) out = (1.0 + cos(M_PI * (T1 - t) / T2)) / tt; else out = 0.0;''',
            'fast_stf')
        cs, fs = ('complex64', 'float32') if self.f32 else ('complex128', 'float64')
        self.comb = cp.ElementwiseKernel(
            f'{cs} gss, {cs} gds, complex128 c, float64 fk, float64 S, float64 Tsm, float64 cr, float64 sr', f'{cs} o',
            f'''double xx = fk * Tsm; double sc = (xx == 0.0) ? 1.0 : sin(M_PI * xx) / (M_PI * xx);
                complex<double> cc = c * (S * sc);
                o = (gss * ({'float' if self.f32 else 'double'})cr + gds * ({'float' if self.f32 else 'double'})sr)
                    * {cs.replace('complex64', 'complex<float>').replace('complex128', 'complex<double>')}(cc);''',
            f'fast_comb_{fs}')
        mod = cp.RawModule(code=self._SRC.replace('T*', f'{T}*').replace('(T)', f'({T})').replace('complex<T>', f'complex<{T}>')
                           .replace('const T c', f'const {T} c'))
        self.k_stats, self.k_bp, self.k_fin = (mod.get_function(n) for n in ('move_stats', 'band_power', 'finalize'))
        self.stf = cp.empty(N_POINTS, cp.float64)
        self.y = cp.empty((ntr, N_POINTS), self.rt)
        self.sums = cp.empty((ntr, 5), cp.float64)
        self.bp = cp.empty((ntr, max(self.nbands, 1)), cp.float64)
        self.total = cp.empty(1, cp.float64)
        self.clip = (float(AMP_MISFIT_CLIP), 1.0 / float(AMP_MISFIT_CLIP))
        self.nf = N_POINTS // 2 + 1

    def move(self, sf, params, old, d_syn):
        """Return (waveform misfit as a device scalar, new contribution (flat), proposed synthetic (flat))."""
        cp, ntr, N = self.cp, self.ntr, N_POINTS
        S, rake_deg, T1, T2, t_rup = params[:5]
        v_rup = params[5] if len(params) > 5 else None
        T1 = max(float(T1), DT); T2 = max(float(T2), DT)
        n1, n2 = int(round(T1 / DT)), int(round(T2 / DT))
        if n1 + n2 <= 0 or n1 + n2 > N:
            self.stf.fill(0.0)
        else:
            self.stf_k(np.int32(n1), np.int32(n2), T1, T2, DT, self.stf)
        c = cp.fft.rfft(self.stf, n=self.npad)
        Tsm = PATCH_SMEAR_KM * 1000.0 / max(float(v_rup), 1e-6) if (PATCH_SMEAR_KM > 0.0 and v_rup is not None) else 0.0
        r = math.radians(float(rake_deg))
        spec = self.comb(self.Gss[sf], self.Gds[sf], c, self.fk, float(S), Tsm, math.cos(r), math.sin(r))
        vm = cp.fft.irfft(spec, n=self.npad, axis=1)
        if vm.dtype != self.rt:
            vm = vm.astype(self.rt)
        ns = int(round(float(t_rup) / DT))
        new = cp.empty((ntr, N), self.rt); prop = cp.empty(ntr * N, self.rt)
        self.k_stats((ntr,), (256,), (self.x, d_syn, vm, np.int32(ns), old, self.inv, np.int32(N), np.int32(self.npad),
                                      new, prop, self.y, self.sums))
        if self.nbands:
            Y = cp.fft.rfft(self.y, axis=-1)
            self.k_bp((ntr,), (128,), (Y, np.int32(self.nf), self.lo, self.hi, np.int32(self.nbands), self.bp))
        self.k_fin((1,), (256,), (self.sums, self.mx, self.sx, self.sxx, self.bp, self.Po, np.int32(ntr), np.int32(N_COMPONENTS),
                                  np.int32(self.nbands), np.int32(N), float(WAVELET_L1_WEIGHT), float(WAVELET_L2_WEIGHT),
                                  float(WAVELET_LOW_GROUP_WEIGHT), float(WAVELET_HIGH_GROUP_WEIGHT),
                                  float(AMP_MISFIT_WEIGHT), float(FREQ_GROUP_MIN_STD), self.clip[0], self.clip[1], self.total))
        return self.total[0], new.reshape(-1), prop




class _FastCPUMove:
    """CPU counterpart of _FastGPUMove (FAST_CPU_MOVE): same forward model and misfit, shortest safe FFT length, the
    observed-side terms computed once; the traces are split over FAST_CPU_THREADS Python threads (numpy and scipy.fft
    release the GIL on large arrays). Double precision; the synthetics are NOT re-filtered (unlike the engine's CPU
    path, whose per-move apply_filter_if_needed band-passes them a second time)."""

    def __init__(self, G_matrix, d_obs, trace_rms, threads):
        import scipy.fft as sfft
        from concurrent.futures import ThreadPoolExecutor
        self.sfft = sfft
        self.ntr = ntr = N_STATIONS * N_COMPONENTS
        g = globals()
        rise_max = float(T1_BOUNDS[1]) + float(T2_BOUNDS[1])
        if g.get('RISE_TIME_MODE', None) == 'slip_scaled':
            rise_max = max(rise_max, float(g.get('RISE_MAX_S', 0.0)))
        smear_s = PATCH_SMEAR_KM * 1000.0 / (V_RUP_MIN * 1000.0) if PATCH_SMEAR_KM > 0.0 else 0.0
        self.npad = min(N_PAD, _FastGPUMove._fast_size(N_POINTS + int(math.ceil((rise_max + smear_s) / DT)) + 8))
        G3 = np.asarray(G_matrix).reshape(ntr, N_POINTS, 2 * N_SUBFAULTS)
        self.Gss = [sfft.rfft(G3[:, :, 2 * k], n=self.npad, axis=1, workers=threads) for k in range(N_SUBFAULTS)]
        self.Gds = [sfft.rfft(G3[:, :, 2 * k + 1], n=self.npad, axis=1, workers=threads) for k in range(N_SUBFAULTS)]
        rms = np.asarray(trace_rms, dtype=np.float64)
        self.x = np.asarray(d_obs, dtype=np.float64).reshape(ntr, N_POINTS) / rms[:, None]
        self.mx, self.sx = self.x.mean(axis=1), np.sqrt(self.x.var(axis=1))
        self.sxx = np.sum(self.x * self.x, axis=1)
        self.inv = 1.0 / rms
        self.fk = np.fft.rfftfreq(self.npad, DT)
        self.bands, self.Po = [], []
        if AMP_MISFIT_WEIGHT > 0.0 and AMP_MISFIT_BANDS_HZ:
            f_n = np.fft.rfftfreq(N_POINTS, DT)
            e = [float(v) for v in AMP_MISFIT_BANDS_HZ]
            X = sfft.rfft(self.x, axis=-1, workers=threads)
            for a, b in zip(e[:-1], e[1:]):
                idx = np.flatnonzero((f_n >= a) & (f_n < b))
                self.bands.append((int(idx[0]), int(idx[-1]) + 1))
                self.Po.append(np.sum(np.abs(X[:, self.bands[-1][0]:self.bands[-1][1]]) ** 2, axis=1).reshape(-1, N_COMPONENTS).sum(axis=1))
        self.parts = np.array_split(np.arange(ntr), max(int(threads), 1))
        self.pool = ThreadPoolExecutor(int(threads)) if int(threads) > 1 else None

    def _part(self, rows, sf, c, cr, sr, ns, old, d_syn, new, prop, sums, bp):
        sl = slice(int(rows[0]), int(rows[-1]) + 1)
        N = N_POINTS
        vm = self.sfft.irfft((self.Gss[sf][sl] * cr + self.Gds[sf][sl] * sr) * c, n=self.npad, axis=1)
        nw = new[sl]
        if ns <= 0:
            nw[:] = vm[:, :N]
        else:
            nw[:, :min(ns, N)] = 0.0
            if ns < N:
                nw[:, ns:] = vm[:, :N - ns]
        p = prop[sl]
        np.subtract(nw, old[sl], out=p); p += d_syn[sl]
        y = p * self.inv[sl, None]
        d = self.x[sl] - y
        sums[sl, 0] = np.abs(d).sum(axis=1); sums[sl, 1] = np.einsum('ij,ij->i', d, d)
        sums[sl, 2] = y.sum(axis=1); sums[sl, 3] = np.einsum('ij,ij->i', y, y); sums[sl, 4] = np.einsum('ij,ij->i', self.x[sl], y)
        if self.bands:
            Y = self.sfft.rfft(y, axis=1)
            for b, (lo, hi) in enumerate(self.bands):
                z = Y[:, lo:hi]; bp[sl, b] = np.einsum('ij,ij->i', z.real, z.real) + np.einsum('ij,ij->i', z.imag, z.imag)

    def move(self, sf, params, old, d_syn):
        ntr, N = self.ntr, N_POINTS
        S, rake_deg, T1, T2, t_rup = params[:5]
        v_rup = params[5] if len(params) > 5 else None
        c = np.fft.rfft(create_sinusoidal_stf(1.0, T1, T2, DT, N), n=self.npad) * float(S)
        if PATCH_SMEAR_KM > 0.0 and v_rup is not None:
            c = c * np.sinc(self.fk * (PATCH_SMEAR_KM * 1000.0 / max(float(v_rup), 1e-6)))
        r = math.radians(float(rake_deg))
        ns = int(round(float(t_rup) / DT))
        new = np.empty((ntr, N)); prop = np.empty((ntr, N)); sums = np.empty((ntr, 5)); bp = np.empty((ntr, max(len(self.bands), 1)))
        o2, d2 = old.reshape(ntr, N), d_syn.reshape(ntr, N)
        args = (sf, c, math.cos(r), math.sin(r), ns, o2, d2, new, prop, sums, bp)
        if self.pool is None:
            self._part(self.parts[0], *args)
        else:
            list(self.pool.map(lambda rows: self._part(rows, *args), self.parts))
        my = sums[:, 2] / N; sy = np.sqrt(np.maximum(sums[:, 3] / N - my * my, 0.0)); cov = sums[:, 4] / N - self.mx * my
        valid = (self.sx >= FREQ_GROUP_MIN_STD) & (sy >= FREQ_GROUP_MIN_STD)
        high = np.sum(np.where(valid, 1.0 - cov / (self.sx * sy + 1e-300), 1.0))
        low = np.sum(WAVELET_L1_WEIGHT * sums[:, 0] + WAVELET_L2_WEIGHT * sums[:, 1]) / float(N)
        amp = 0.0
        if AMP_MISFIT_WEIGHT > 0.0:
            lo_c, hi_c = float(AMP_MISFIT_CLIP), 1.0 / float(AMP_MISFIT_CLIP)
            if self.bands:
                for b, Po in enumerate(self.Po):
                    Ps = bp[:, b].reshape(-1, N_COMPONENTS).sum(axis=1)
                    lr = np.log(np.clip(np.sqrt(Ps / np.maximum(Po, 1e-300)), lo_c, hi_c)); amp += float(np.sum(lr * lr))
            else:
                ss = sums[:, 3].reshape(-1, N_COMPONENTS).sum(axis=1); so = self.sxx.reshape(-1, N_COMPONENTS).sum(axis=1)
                lr = np.log(np.clip(np.sqrt(ss / np.maximum(so, 1e-300)), lo_c, hi_c)); amp = float(np.sum(lr * lr))
        total = WAVELET_LOW_GROUP_WEIGHT * low + WAVELET_HIGH_GROUP_WEIGHT * high + AMP_MISFIT_WEIGHT * amp
        return float(total), new.reshape(-1), prop.reshape(-1)




class _FastGPUMove2(_FastGPUMove):
    """FAST_GPU_MOVE with FAST_GPU_LAZY: the same forward model and misfit as _FastGPUMove with less work per proposal.
      * the spectrum of the slip-rate function in closed form (sums of geometric series) times slip and patch-smear
        sinc, once per frequency bin, instead of sampling the function, a forward FFT, and a double-precision sinc and
        product for every trace and bin,
      * the inverse FFT through a stored cuFFT plan into a fixed buffer: no copy of the input, and the 1/n scaling
        applied where the trace is read instead of in a separate pass,
      * nothing written for a proposal except the normalised synthetic that the amplitude bands need; the new
        contribution and the new synthetic are written only when the engine accepts the move (commit), in place.
    The proposal's misfit equals _FastGPUMove's to rounding (the closed-form spectrum differs from the FFT of the
    sampled function by rounding errors)."""

    _SRC2 = r"""
extern "C" __global__ void move_stats2(const T* x, const T* dsyn, const T* vm, const int ns, const T* cold,
                                       const T* inv_rms, const int n, const int npad, T* y, double* out) {
  const int tr = blockIdx.x; const size_t off = (size_t)tr * n; const size_t offv = (size_t)tr * npad;
  const double w = inv_rms[tr]; const T fn = (T)npad;
  double a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const int j = i - (ns > 0 ? ns : 0);
    const T c = (j >= 0) ? vm[offv + j] / fn : (T)0;
    double p = (double)dsyn[off + i] + ((double)c - (double)cold[off + i]);
    double yy = p * w; y[off + i] = (T)yy; double xx = x[off + i]; double d = xx - yy;
    a0 += fabs(d); a1 += d * d; a2 += yy; a3 += yy * yy; a4 += xx * yy; }
  __shared__ double s[5][512];
  s[0][threadIdx.x] = a0; s[1][threadIdx.x] = a1; s[2][threadIdx.x] = a2; s[3][threadIdx.x] = a3; s[4][threadIdx.x] = a4;
  __syncthreads();
  for (int st = blockDim.x / 2; st > 0; st >>= 1) {
    if (threadIdx.x < st) for (int k = 0; k < 5; k++) s[k][threadIdx.x] += s[k][threadIdx.x + st];
    __syncthreads(); }
  if (threadIdx.x == 0) for (int k = 0; k < 5; k++) out[tr * 5 + k] = s[k][0];
}
extern "C" __global__ void commit_move(const T* vm, const int ns, const int n, const int npad, T* cold, T* dsyn) {
  const int tr = blockIdx.x; const size_t off = (size_t)tr * n; const size_t offv = (size_t)tr * npad;
  const T fn = (T)npad;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const int j = i - (ns > 0 ? ns : 0);
    const T c = (j >= 0) ? vm[offv + j] / fn : (T)0;
    double p = (double)dsyn[off + i] + ((double)c - (double)cold[off + i]);
    dsyn[off + i] = (T)p; cold[off + i] = c; }
}"""

    def __init__(self, G_matrix_gpu, d_obs_gpu, trace_rms, cp):
        super().__init__(G_matrix_gpu, d_obs_gpu, trace_rms, cp)
        from cupy.cuda import cufft
        T = 'float' if self.f32 else 'double'
        cs, fs = ('complex64', 'float32') if self.f32 else ('complex128', 'float64')
        ntr = self.ntr
        self.cc_k = cp.ElementwiseKernel(
            'int32 n1, int32 n2, float64 T1, float64 T2, float64 dt, int32 npad, float64 S, float64 Tsm', f'{cs} o',
            '''const double th = 2.0 * M_PI * (double)i / (double)npad; const double tt = T1 + T2;
               const double a1 = M_PI * dt / T1, a2 = M_PI * dt / T2, b2 = M_PI * (n1 * dt - T1) / T2;
               double sb, cb, sp, cph; sincos(b2, &sb, &cb); sincos(th * n1, &sp, &cph);
               complex<double> s1 = dsum(th, n1) - 0.5 * (dsum(th - a1, n1) + dsum(th + a1, n1));
               complex<double> s2 = dsum(th, n2) + 0.5 * (complex<double>(cb, sb) * dsum(th - a2, n2)
                                                         + complex<double>(cb, -sb) * dsum(th + a2, n2));
               complex<double> c = (s1 + complex<double>(cph, -sp) * s2) / tt;
               const double xx = (double)i / ((double)npad * dt) * Tsm;
               const double sc = (xx == 0.0) ? 1.0 : sin(M_PI * xx) / (M_PI * xx);
               c = c * (S * sc);
               o = ''' + cs.replace('complex64', 'complex<float>').replace('complex128', 'complex<double>') + '''(c);''',
            f'fast_cc_{fs}',
            preamble='''
               // sum_{m=0}^{n-1} exp(-i phi m) = exp(-i phi (n-1)/2) sin(n phi/2) / sin(phi/2)
               __device__ complex<double> dsum(double phi, int n) {
                 if (n <= 0) return complex<double>(0.0, 0.0);
                 phi -= 2.0 * M_PI * rint(phi / (2.0 * M_PI));
                 const double h = 0.5 * phi; double sh, ch, sa, ca;
                 sincos(h, &sh, &ch); sincos(h * (n - 1), &sa, &ca);
                 const double r = (fabs(sh) < 1e-12) ? (double)n : (sa * ch + ca * sh) / sh;
                 return complex<double>(r * ca, -r * sa); }''')
        self.comb2 = cp.ElementwiseKernel(
            f'{cs} gss, {cs} gds, {cs} cc, {fs} cr, {fs} sr', f'{cs} o', 'o = (gss * cr + gds * sr) * cc;',
            f'fast_comb2_{fs}')
        mod = cp.RawModule(code=self._SRC2.replace('T*', f'{T}*').replace('(T)', f'({T})').replace('const T ', f'const {T} '))
        self.k_stats2, self.k_commit = mod.get_function('move_stats2'), mod.get_function('commit_move')
        nfp = self.npad // 2 + 1
        self.ccb = cp.empty(nfp, self.ct)
        self.spec = cp.empty((ntr, nfp), self.ct)
        self.vm = cp.empty((ntr, self.npad), self.rt)
        self.Y = cp.empty((ntr, self.nf), self.ct)
        self.plan_inv = cufft.Plan1d(self.npad, cufft.CUFFT_C2R if self.f32 else cufft.CUFFT_Z2D, ntr)
        self.plan_fwd = cufft.Plan1d(N_POINTS, cufft.CUFFT_R2C if self.f32 else cufft.CUFFT_D2Z, ntr)
        self._inv_dir, self._fwd_dir = cufft.CUFFT_INVERSE, cufft.CUFFT_FORWARD
        self._ns = None

    def move(self, sf, params, old, d_syn):
        """Return (waveform misfit as a device scalar, None, None); commit() applies the proposal in place."""
        ntr, N = self.ntr, N_POINTS
        S, rake_deg, T1, T2, t_rup = params[:5]
        v_rup = params[5] if len(params) > 5 else None
        T1 = max(float(T1), DT); T2 = max(float(T2), DT)
        n1, n2 = int(round(T1 / DT)), int(round(T2 / DT))
        Tsm = PATCH_SMEAR_KM * 1000.0 / max(float(v_rup), 1e-6) if (PATCH_SMEAR_KM > 0.0 and v_rup is not None) else 0.0
        if n1 + n2 <= 0 or n1 + n2 > N:
            self.ccb.fill(0.0)
        else:
            self.cc_k(np.int32(n1), np.int32(n2), T1, T2, DT, np.int32(self.npad), float(S), Tsm, self.ccb)
        r = math.radians(float(rake_deg))
        self.comb2(self.Gss[sf], self.Gds[sf], self.ccb, self.rt(math.cos(r)), self.rt(math.sin(r)), self.spec)
        self.plan_inv.fft(self.spec, self.vm, self._inv_dir)
        ns = int(round(float(t_rup) / DT)); self._ns = ns
        self.k_stats2((ntr,), (512,), (self.x, d_syn, self.vm, np.int32(ns), old, self.inv, np.int32(N), np.int32(self.npad),
                                       self.y, self.sums))
        if self.nbands:
            self.plan_fwd.fft(self.y, self.Y, self._fwd_dir)
            self.k_bp((ntr,), (128,), (self.Y, np.int32(self.nf), self.lo, self.hi, np.int32(self.nbands), self.bp))
        self.k_fin((1,), (256,), (self.sums, self.mx, self.sx, self.sxx, self.bp, self.Po, np.int32(ntr), np.int32(N_COMPONENTS),
                                  np.int32(self.nbands), np.int32(N), float(WAVELET_L1_WEIGHT), float(WAVELET_L2_WEIGHT),
                                  float(WAVELET_LOW_GROUP_WEIGHT), float(WAVELET_HIGH_GROUP_WEIGHT),
                                  float(AMP_MISFIT_WEIGHT), float(FREQ_GROUP_MIN_STD), self.clip[0], self.clip[1], self.total))
        return self.total[0], None, None

    def commit(self, old, d_syn):
        """Apply the last proposal: old <- new contribution, d_syn <- d_syn + new - old (both in place)."""
        self.k_commit((self.ntr,), (512,), (self.vm, np.int32(self._ns), np.int32(N_POINTS), np.int32(self.npad), old, d_syn))

    def contrib(self, sf, params):
        """Contribution of subfault sf with these parameters, as a new array (start-up and replica exchange)."""
        c = self.cp.zeros(self.ntr * N_POINTS, self.rt); z = self.cp.zeros(self.ntr * N_POINTS, self.rt)
        self.move(sf, params, c, z); self.commit(c, z)
        return c


class _FastGPUBatch:
    """FAST_GPU_BATCH: the misfits of K proposals against the same current state in one set of kernel launches and
    one read (the forward model and misfit of _FastGPUMove2, K times). The engine goes through the K proposals in
    order and stops at the first accepted one; commit(j, ...) applies proposal j in place, as _FastGPUMove2.commit
    does for a single proposal. The proposals after an accepted one were computed for a state that no longer
    exists and are discarded. Each misfit equals the one _FastGPUMove2.move returns for the same proposal, bit for
    bit: the kernels do the same arithmetic in the same order per trace.
    The kernels of all subfaults and the contributions of all subfaults are kept as one array each, so that one
    launch can address the subfault of every proposal."""

    NP = 10                                              # per proposal: n1 n2 ns subfault T1 T2 slip Tsmear cos sin
    _SRC = r"""
#include <cupy/complex.cuh>
typedef REAL real_t;
extern "C" __global__ void comb_b(const complex<real_t>* gss, const complex<real_t>* gds, const complex<real_t>* cc,
                                  const double* fp, const int ntr, const int nfp, const long long total,
                                  complex<real_t>* spec) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (idx >= total) return;
  const long long r = idx / nfp; const int f = (int)(idx - r * nfp); const int k = (int)(r / ntr);
  const int tr = (int)(r - (long long)k * ntr);
  const double* q = fp + 10 * k; const long long go = ((long long)q[3] * ntr + tr) * nfp + f;
  spec[idx] = (gss[go] * (real_t)q[8] + gds[go] * (real_t)q[9]) * cc[(long long)k * nfp + f];
}
extern "C" __global__ void stats_b(const real_t* x, const real_t* dsyn, const real_t* vm, const double* fp,
                                   const real_t* call, const real_t* inv_rms, const int n, const int npad, const int ntr,
                                   real_t* y, double* out) {
  const int b = blockIdx.x; const int k = b / ntr; const int tr = b - k * ntr; const int ns = (int)fp[10 * k + 2];
  const size_t off = (size_t)tr * n; const size_t offv = (size_t)b * npad; const size_t offy = (size_t)b * n;
  const real_t* cold = call + (size_t)fp[10 * k + 3] * ntr * n;          // the contribution of this proposal's subfault
  const double w = inv_rms[tr]; const real_t fn = (real_t)npad;
  double a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const int j = i - (ns > 0 ? ns : 0);
    const real_t c = (j >= 0) ? vm[offv + j] / fn : (real_t)0;
    double p = (double)dsyn[off + i] + ((double)c - (double)cold[off + i]);
    double yy = p * w; y[offy + i] = (real_t)yy; double xx = x[off + i]; double d = xx - yy;
    a0 += fabs(d); a1 += d * d; a2 += yy; a3 += yy * yy; a4 += xx * yy; }
  __shared__ double s[5][512];
  s[0][threadIdx.x] = a0; s[1][threadIdx.x] = a1; s[2][threadIdx.x] = a2; s[3][threadIdx.x] = a3; s[4][threadIdx.x] = a4;
  __syncthreads();
  for (int st = blockDim.x / 2; st > 0; st >>= 1) {
    if (threadIdx.x < st) for (int q = 0; q < 5; q++) s[q][threadIdx.x] += s[q][threadIdx.x + st];
    __syncthreads(); }
  if (threadIdx.x == 0) for (int q = 0; q < 5; q++) out[(size_t)b * 5 + q] = s[q][0];
}
extern "C" __global__ void fin_b(const double* sm0, const double* mx, const double* sx, const double* sxx,
                                 const double* bp0, const double* Po, const int ntr, const int ncomp, const int nbands,
                                 const int n, const double l1w, const double l2w, const double lw, const double hw,
                                 const double aw, const double minstd, const double clo, const double chi, double* total) {
  const int kb = blockIdx.x; const double* sm = sm0 + (size_t)kb * ntr * 5; const double* bp = bp0 + (size_t)kb * ntr * nbands;
  __shared__ double s[256]; double acc = 0;
  for (int tr = threadIdx.x; tr < ntr; tr += blockDim.x) {
    const double* q = sm + tr * 5;
    const double my = q[2] / n; const double vy = q[3] / n - my * my; const double sy = sqrt(vy > 0 ? vy : 0.0);
    const double cov = q[4] / n - mx[tr] * my;
    const bool valid = (sx[tr] >= minstd) && (sy >= minstd);
    acc += lw * (l1w * q[0] + l2w * q[1]) / (double)n + hw * (valid ? 1.0 - cov / (sx[tr] * sy + 1e-300) : 1.0); }
  if (aw > 0) {
    const int nsta = ntr / ncomp;
    if (nbands > 0) {
      for (int t = threadIdx.x; t < nsta * nbands; t += blockDim.x) {
        const int st = t / nbands, b = t % nbands; double ps = 0;
        for (int c = 0; c < ncomp; c++) ps += bp[(st * ncomp + c) * nbands + b];
        double r = sqrt(ps / fmax(Po[b * nsta + st], 1e-300)); r = fmin(fmax(r, clo), chi);
        const double lr = log(r); acc += aw * lr * lr; }
    } else {
      for (int st = threadIdx.x; st < nsta; st += blockDim.x) {
        double ps = 0, po = 0;
        for (int c = 0; c < ncomp; c++) { ps += sm[(st * ncomp + c) * 5 + 3]; po += sxx[st * ncomp + c]; }
        double r = sqrt(ps / fmax(po, 1e-300)); r = fmin(fmax(r, clo), chi);
        const double lr = log(r); acc += aw * lr * lr; } } }
  s[threadIdx.x] = acc; __syncthreads();
  for (int st = blockDim.x / 2; st > 0; st >>= 1) { if (threadIdx.x < st) s[threadIdx.x] += s[threadIdx.x + st]; __syncthreads(); }
  if (threadIdx.x == 0) total[kb] = s[0];
}"""

    def __init__(self, fm, K, cp):
        from cupy.cuda import cufft
        self.fm, self.cp, self.K = fm, cp, int(K)
        K, ntr, npad, N = self.K, fm.ntr, fm.npad, N_POINTS
        nfp, B, nb = npad // 2 + 1, K * fm.ntr, fm.nbands
        cs, CX = ('complex64', 'complex<float>') if fm.f32 else ('complex128', 'complex<double>')
        mod = cp.RawModule(code=self._SRC.replace('REAL', 'float' if fm.f32 else 'double'))
        self.k_comb, self.k_stats, self.k_fin = (mod.get_function(n) for n in ('comb_b', 'stats_b', 'fin_b'))
        self.k_cc = cp.ElementwiseKernel(
            'raw float64 fp, int32 npad, int32 nfp, int32 npts, float64 dt', f'{cs} o',
            '''const int k = i / nfp; const int ib = i - k * nfp; const int q = 10 * k;
               const int n1 = (int)fp[q], n2 = (int)fp[q + 1];
               if (n1 + n2 <= 0 || n1 + n2 > npts) { o = ''' + CX + '''(0); }
               else {
                 const double T1 = fp[q + 4], T2 = fp[q + 5], S = fp[q + 6], Tsm = fp[q + 7];
                 const double th = 2.0 * M_PI * (double)ib / (double)npad; const double tt = T1 + T2;
                 const double a1 = M_PI * dt / T1, a2 = M_PI * dt / T2, b2 = M_PI * (n1 * dt - T1) / T2;
                 double sb, cb, sp, cph; sincos(b2, &sb, &cb); sincos(th * n1, &sp, &cph);
                 complex<double> s1 = dsum(th, n1) - 0.5 * (dsum(th - a1, n1) + dsum(th + a1, n1));
                 complex<double> s2 = dsum(th, n2) + 0.5 * (complex<double>(cb, sb) * dsum(th - a2, n2)
                                                           + complex<double>(cb, -sb) * dsum(th + a2, n2));
                 complex<double> c = (s1 + complex<double>(cph, -sp) * s2) / tt;
                 const double xx = (double)ib / ((double)npad * dt) * Tsm;
                 const double sc = (xx == 0.0) ? 1.0 : sin(M_PI * xx) / (M_PI * xx);
                 c = c * (S * sc);
                 o = ''' + CX + '''(c); }''',
            'fast_batch_cc_' + cs,
            preamble='''
               __device__ complex<double> dsum(double phi, int n) {
                 if (n <= 0) return complex<double>(0.0, 0.0);
                 phi -= 2.0 * M_PI * rint(phi / (2.0 * M_PI));
                 const double h = 0.5 * phi; double sh, ch, sa, ca;
                 sincos(h, &sh, &ch); sincos(h * (n - 1), &sa, &ca);
                 const double r = (fabs(sh) < 1e-12) ? (double)n : (sa * ch + ca * sh) / sh;
                 return complex<double>(r * ca, -r * sa); }''')
        # the kernels of all subfaults as one array; the single-move path keeps working on views of it
        self.Gss3 = cp.stack(fm.Gss); fm.Gss = [self.Gss3[k] for k in range(len(fm.Gss))]
        self.Gds3 = cp.stack(fm.Gds); fm.Gds = [self.Gds3[k] for k in range(len(fm.Gds))]
        self.C = None                                    # contributions of all subfaults, set by adopt()
        self.host = np.zeros((K, self.NP)); self.fp = cp.zeros((K, self.NP))
        self.ccb = cp.empty((K, nfp), fm.ct); self.spec = cp.empty((B, nfp), fm.ct)
        self.vm = cp.empty((B, npad), fm.rt); self.y = cp.empty((B, N), fm.rt); self.Y = cp.empty((B, fm.nf), fm.ct)
        self.sums = cp.empty((B, 5)); self.bp = cp.empty((B, max(nb, 1))); self.total = cp.empty(K)
        self.vmv = [self.vm[j * ntr:(j + 1) * ntr] for j in range(K)]
        self.plan_inv = cufft.Plan1d(npad, cufft.CUFFT_C2R if fm.f32 else cufft.CUFFT_Z2D, B)
        self.plan_fwd = cufft.Plan1d(N, cufft.CUFFT_R2C if fm.f32 else cufft.CUFFT_D2Z, B)
        self._inv_dir, self._fwd_dir = cufft.CUFFT_INVERSE, cufft.CUFFT_FORWARD
        self._i_ntr, self._i_n, self._i_npad, self._i_nfp = np.int32(ntr), np.int32(N), np.int32(npad), np.int32(nfp)
        self._i_nf, self._i_nb = np.int32(fm.nf), np.int32(nb)
        self._tot = np.int64(B * nfp); self._grid = (int((B * nfp + 255) // 256),)
        self._fin = (np.int32(ntr), np.int32(N_COMPONENTS), np.int32(nb), np.int32(N), float(WAVELET_L1_WEIGHT),
                     float(WAVELET_L2_WEIGHT), float(WAVELET_LOW_GROUP_WEIGHT), float(WAVELET_HIGH_GROUP_WEIGHT),
                     float(AMP_MISFIT_WEIGHT), float(FREQ_GROUP_MIN_STD), fm.clip[0], fm.clip[1])
        self._psm = float(PATCH_SMEAR_KM) * 1000.0

    def adopt(self, contribs):
        """Keep the contributions of all subfaults as one array; returns the list of its rows (views), which the
        engine uses as before (commit writes into them in place)."""
        self.C = self.cp.ascontiguousarray(self.cp.stack(contribs))
        return [self.C[k] for k in range(self.C.shape[0])]

    def run(self, cands, d_syn):
        """Launch the misfits of the proposals cands[j] = (subfault, ..., params at index 2) against the current
        state; returns the device array of K misfits (read it once with .get()). Fewer than K proposals: the last
        one fills the batch."""
        self.fill(cands)
        return self.launch(d_syn)

    def fill(self, cands):
        """The rows of kernel parameters of the proposals, in self.host."""
        a = self.host; k = -1
        for k, cd in enumerate(cands):
            p = cd[2]
            T1 = max(float(p[2]), DT); T2 = max(float(p[3]), DT); v = p[5] if len(p) > 5 else None
            r = math.radians(float(p[1]))
            a[k] = (int(round(T1 / DT)), int(round(T2 / DT)), int(round(float(p[4]) / DT)), cd[0], T1, T2, float(p[0]),
                    self._psm / max(float(v), 1e-6) if (self._psm > 0.0 and v is not None) else 0.0, math.cos(r), math.sin(r))
        if k + 1 < self.K:
            a[k + 1:] = a[k]

    def launch(self, d_syn):
        """Launch the misfits of the proposals whose rows are in self.host."""
        fm = self.fm
        self.fp.set(self.host)
        self.k_cc(self.fp, self._i_npad, self._i_nfp, self._i_n, DT, self.ccb)
        self.k_comb(self._grid, (256,), (self.Gss3, self.Gds3, self.ccb, self.fp, self._i_ntr, self._i_nfp, self._tot, self.spec))
        self.plan_inv.fft(self.spec, self.vm, self._inv_dir)
        self.k_stats((self.K * fm.ntr,), (512,), (fm.x, d_syn, self.vm, self.fp, self.C, fm.inv, self._i_n, self._i_npad,
                                                   self._i_ntr, self.y, self.sums))
        if fm.nbands:
            self.plan_fwd.fft(self.y, self.Y, self._fwd_dir)
            fm.k_bp((self.K * fm.ntr,), (128,), (self.Y, self._i_nf, fm.lo, fm.hi, self._i_nb, self.bp))
        self.k_fin((self.K,), (256,), (self.sums, fm.mx, fm.sx, fm.sxx, self.bp, fm.Po, *self._fin, self.total))
        return self.total

    def commit(self, j, old, d_syn):
        """Apply proposal j of the last batch: old <- its contribution, d_syn <- d_syn + new - old (in place)."""
        fm = self.fm
        fm.k_commit((fm.ntr,), (512,), (self.vmv[j], np.int32(int(self.host[j, 2])), self._i_n, self._i_npad, old, d_syn))


class _FastNative:
    """FAST_CPU_NATIVE: the per-move work of the processor in compiled code instead of Python, for the batched fast
    GPU move (_FastGPUBatch, any K >= 1). Three calls per batch of proposals:
      gen(kb)     the next kb proposals of the chain from the current state (subfault draw, 'asa' steps, rise pair,
                  the acceptance draw of each), the row of kernel parameters of each, and the state of the
                  random-number generator after each;
      terms(kb)   the static GNSS misfit and the regularisation terms of each proposal (called between the kernel
                  launches and the read, so it runs while the device works);
      decide(kb)  the heat-bath decisions in order, up to the first accepted proposal, which is applied to the
                  model, the GNSS prediction, the regularisation terms and the best model.
    Python keeps the kernel launches, the read and the commit kernel.
    The compiled code repeats the arithmetic of the Python lines operation for operation: numpy's PCG64 generator and
    its bounded integers, the same libm calls (pow, cos, sin, exp), numpy's pairwise summation, and the dot products
    through the BLAS routine numpy itself calls. Floating-point contraction is off. A self-test at start compares
    proposals, kernel rows, GNSS and regularisation terms and decisions with the engine's Python functions bit for
    bit; if the library cannot be built or any value differs, the engine says so and keeps the Python path.
    The C source is compiled once into the run directory with the first C compiler that builds it: CC, then gcc,
    then cc."""

    _FIELDS = [
        ('long', 'N'), ('long', 'K'), ('long', 'NP'),
        ('double*', 'x'), ('double*', 'xbest'), ('double*', 'host'), ('double*', 'vals'),
        ('long', 'move_all'), ('long', 'nallowed'), ('long*', 'allowed'),
        ('double*', 'slip_lo'), ('double*', 'slip_hi'), ('double*', 'rake_lo'), ('double*', 'rake_hi'),
        ('double', 't1lo'), ('double', 't1hi'), ('double', 't2lo'), ('double', 't2hi'), ('double', 'vlo'), ('double', 'vhi'),
        ('double*', 'dist'),
        ('long', 'rise_scaled'), ('double', 'rise_scale'), ('double', 'rise_min'), ('double', 'rise_max'),
        ('double', 'DT'), ('double', 'psm'),
        ('long', 'have_gnss'), ('long', 'nobs'), ('double*', 'Gss'), ('double*', 'Gds'), ('double*', 'dobs'), ('double*', 'w'),
        ('double', 'gnorm'), ('double', 'gweight'), ('double*', 'dstat'), ('double*', 'dstat_c'), ('double', 'f_static'),
        ('long', 'regularize'), ('long', 'reg_mode'), ('long', 'normalize'),
        ('long', 'npair'), ('long*', 'gi'), ('long*', 'gj'), ('double*', 'gmiss'), ('long', 'gmiss_num'),
        ('long', 'ntrip'), ('long*', 'ta'), ('long*', 'tb'), ('long*', 'tc'), ('long', 'second_order'),
        ('long', 'nrows'), ('long', 'ncols'),
        ('double', 'slip_ref'), ('double', 'rup_ref'), ('double', 'lam_slip'), ('double', 'lam_rup'),
        ('long', 'use_moment'), ('long', 'moment_mode'), ('long', 'mom_copy'), ('double*', 'mu_area'), ('double', 'rig_area'),
        ('double', 'moment_target'), ('double', 'lam_moment'),
        ('void*', 'ddot'), ('long', 'ddot_mode'),
        ('double', 'f_curr'), ('double', 'f_best'), ('double', 'T'), ('double', 'tau'),
        ('double', 'reg_slip'), ('double', 'reg_rup'), ('double', 'reg_moment'), ('double', 'reg_total'),
        ('long', 'accepted'), ('long', 'up_prop'), ('long', 'up_acc'), ('long', 'down_prop'), ('long', 'down_acc'),
        ('long', 'best_changed'),
        ('uint64_t', 's_hi'), ('uint64_t', 's_lo'), ('uint64_t', 'i_hi'), ('uint64_t', 'i_lo'), ('long', 'has32'), ('uint64_t', 'u32'),
        ('long*', 'c_sf'), ('long*', 'c_which'), ('double*', 'c_par'), ('double*', 'c_u'), ('uint64_t*', 'c_rng'),
        ('double*', 'c_fstat'), ('long*', 'c_gn'), ('double*', 'c_reg'),
        ('double*', 'wx'), ('double*', 'wr'), ('double*', 'wt'), ('double*', 'wp'),
    ]

    _CSRC = r"""
#include <math.h>
#include <stdint.h>
#include <string.h>
typedef unsigned __int128 u128;
typedef struct {
@FIELDS@
} ctx_t;
typedef double (*ddot64_t)(long, const double*, long, const double*, long);
typedef double (*ddot32_t)(int, const double*, int, const double*, int);

/* ---- numpy.random.PCG64 (128-bit LCG, XSL-RR output), Generator.random and Generator.integers ---- */
#define PCG_MULT ((((u128)2549297995355413924ULL) << 64) | (u128)4865540595714422341ULL)
static inline uint64_t next64(ctx_t *c) {
  u128 s = (((u128)c->s_hi) << 64) | (u128)c->s_lo; const u128 inc = (((u128)c->i_hi) << 64) | (u128)c->i_lo;
  s = s * PCG_MULT + inc;
  c->s_hi = (uint64_t)(s >> 64); c->s_lo = (uint64_t)s;
  const uint64_t v = c->s_hi ^ c->s_lo; const unsigned rot = (unsigned)(c->s_hi >> 58);
  return (v >> rot) | (v << ((-rot) & 63));
}
static inline uint32_t next32(ctx_t *c) {
  if (c->has32) { c->has32 = 0; return (uint32_t)c->u32; }
  const uint64_t n = next64(c);
  c->has32 = 1; c->u32 = (uint64_t)(uint32_t)(n >> 32);
  return (uint32_t)(n & 0xffffffffULL);
}
static inline double nextd(ctx_t *c) { return (double)(next64(c) >> 11) * (1.0 / 9007199254740992.0); }
static inline long bounded(ctx_t *c, long n) {            /* Generator.integers(0, n), 1 <= n < 2^32 (Lemire) */
  const uint32_t rng = (uint32_t)(n - 1);
  if (rng == 0) return 0;
  const uint32_t rng_excl = rng + 1u;
  uint64_t m = (uint64_t)next32(c) * rng_excl; uint32_t left = (uint32_t)(m & 0xffffffffULL);
  if (left < rng_excl) {
    const uint32_t thr = (UINT32_MAX - rng) % rng_excl;
    while (left < thr) { m = (uint64_t)next32(c) * rng_excl; left = (uint32_t)(m & 0xffffffffULL); }
  }
  return (long)(m >> 32);
}
static inline double pymax(double a, double b) { return (b > a) ? b : a; }      /* Python max(a, b) */
static inline double pymin(double a, double b) { return (b < a) ? b : a; }      /* Python min(a, b) */

/* _propose_asa */
static double asa(ctx_t *c, double val, double lo, double hi) {
  const double span = hi - lo;
  if (span <= 0.0) return pymin(pymax(val, lo), hi);
  const double tau = c->tau; double cand = val;
  for (int it = 0; it < 1000; it++) {
    const double u = nextd(c);
    const double y = copysign(tau * (pow(1.0 + 1.0 / tau, fabs(2.0 * u - 1.0)) - 1.0), u - 0.5);
    cand = val + y * span;
    if (lo <= cand && cand <= hi) return cand;
  }
  return pymin(pymax(cand, lo), hi);
}

/* the next kb proposals of the chain from the current state, and their kernel rows */
long fn_gen(ctx_t *c, long kb) {
  const long N = c->N, NP = c->NP; const double *x = c->x; const double DT = c->DT;
  for (long j = 0; j < kb; j++) {
    const long sf = bounded(c, N);
    long wl[5], nw;
    if (c->move_all) { nw = c->nallowed; for (long i = 0; i < nw; i++) wl[i] = c->allowed[i]; }
    else { nw = 1; wl[0] = c->allowed[bounded(c, c->nallowed)]; }
    double p[5] = { x[4 * sf], x[4 * sf + 1], x[4 * sf + 2], x[4 * sf + 3], x[4 * N + sf] };
    long wmin = wl[0];
    for (long i = 0; i < nw; i++) {
      const long w = wl[i]; if (w < wmin) wmin = w;
      if (w == 0) p[0] = asa(c, p[0], c->slip_lo[sf], c->slip_hi[sf]);
      else if (w == 1) p[1] = asa(c, p[1], c->rake_lo[sf], c->rake_hi[sf]);
      else if (w == 2) p[2] = asa(c, p[2], c->t1lo, c->t1hi);
      else if (w == 3) p[3] = asa(c, p[3], c->t2lo, c->t2hi);
      else if (w == 4) { const double vc = pymax(p[4], 1e-6); p[4] = asa(c, vc, c->vlo, c->vhi); }
    }
    const double te = c->dist[sf] / pymax(p[4], 1e-6);
    double r1 = p[2], r2 = p[3];
    if (c->rise_scaled) {                                                      /* _rise_pair */
      const double T = pymin(pymax(c->rise_scale * pow(pymax(p[0], 0.0), 0.5), c->rise_min), c->rise_max);
      r1 = 0.5 * T; r2 = 0.5 * T;
    }
    const double u = nextd(c);
    c->c_sf[j] = sf; c->c_which[j] = wmin; c->c_u[j] = u;
    for (int i = 0; i < 5; i++) c->c_par[5 * j + i] = p[i];
    c->c_rng[4 * j] = c->s_hi; c->c_rng[4 * j + 1] = c->s_lo; c->c_rng[4 * j + 2] = (uint64_t)c->has32; c->c_rng[4 * j + 3] = c->u32;
    double *a = c->host + j * NP;                                              /* _FastGPUBatch.fill */
    const double T1 = pymax(r1, DT), T2 = pymax(r2, DT), rr = p[1] * (M_PI / 180.0);
    a[0] = rint(T1 / DT); a[1] = rint(T2 / DT); a[2] = rint(te / DT); a[3] = (double)sf; a[4] = T1; a[5] = T2; a[6] = p[0];
    a[7] = (c->psm > 0.0) ? c->psm / pymax(p[4], 1e-6) : 0.0; a[8] = cos(rr); a[9] = sin(rr);
  }
  for (long j = kb; j < c->K; j++) memcpy(c->host + j * NP, c->host + (kb - 1) * NP, (size_t)NP * sizeof(double));
  return kb;
}

/* numpy's pairwise summation (np.sum of a 1-D array or of a contiguous array of any shape) */
static double psum(const double *a, long n, long st) {
  if (n < 8) { double r = 0.0; for (long i = 0; i < n; i++) r += a[i * st]; return r; }
  if (n <= 128) {
    double r[8], res; long i;
    for (i = 0; i < 8; i++) r[i] = a[i * st];
    for (i = 8; i < n - (n % 8); i += 8) {
      r[0] += a[(i + 0) * st]; r[1] += a[(i + 1) * st]; r[2] += a[(i + 2) * st]; r[3] += a[(i + 3) * st];
      r[4] += a[(i + 4) * st]; r[5] += a[(i + 5) * st]; r[6] += a[(i + 6) * st]; r[7] += a[(i + 7) * st]; }
    res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; i++) res += a[i * st];
    return res;
  }
  long n2 = n / 2; n2 -= n2 % 8;
  return psum(a, n2, st) + psum(a + n2 * st, n - n2, st);
}
static double dotp(ctx_t *c, long n, const double *a, long ia, const double *b, long ib) {      /* np.dot */
  if (c->ddot_mode == 1) return ((ddot64_t)c->ddot)(n, a, ia, b, ib);
  if (c->ddot_mode == 2) return ((ddot32_t)c->ddot)((int)n, a, (int)ia, b, (int)ib);
  double s = 0.0; for (long i = 0; i < n; i++) s += a[i * ia] * b[i * ib]; return s;
}

/* _smoothness_penalty(_graph): v with stride st; slip = zero-slip boundary, else rupture velocity */
static void smooth(ctx_t *c, const double *v, long st, int slip, double *sum_sq, long *num) {
  double *t = c->wt; double s = 0.0; long n = 0;
  if (c->reg_mode == 1) {
    const long np_ = c->npair;
    for (long k = 0; k < np_; k++) t[k] = v[c->gi[k] * st] - v[c->gj[k] * st];
    s = dotp(c, np_, t, 1, t, 1); n = np_;
    if (slip) {
      for (long k = 0; k < c->N; k++) t[k] = (c->gmiss[k] * v[k * st]) * v[k * st];
      s += psum(t, c->N, 1); n += c->gmiss_num;
    } else if (c->second_order && c->ntrip) {
      const long nt = c->ntrip;
      for (long k = 0; k < nt; k++) t[k] = (v[c->ta[k] * st] - 2.0 * v[c->tb[k] * st]) + v[c->tc[k] * st];
      s += dotp(c, nt, t, 1, t, 1); n += nt;
    }
  } else {
    const long nr = c->nrows, nc = c->ncols; long m;
    if (slip) {
      const long pr = nr + 2, pc = nc + 2; double *pd = c->wp;
      memset(pd, 0, (size_t)(pr * pc) * sizeof(double));
      for (long r = 0; r < nr; r++) for (long q = 0; q < nc; q++) pd[(r + 1) * pc + q + 1] = v[(r * nc + q) * st];
      m = 0;
      for (long r = 0; r < pr; r++) for (long q = 0; q < pc - 1; q++) { const double d = pd[r * pc + q + 1] - pd[r * pc + q]; t[m++] = d * d; }
      s += psum(t, m, 1); n += m;
      m = 0;
      for (long r = 0; r < pr - 1; r++) for (long q = 0; q < pc; q++) { const double d = pd[(r + 1) * pc + q] - pd[r * pc + q]; t[m++] = d * d; }
      s += psum(t, m, 1); n += m;
    } else {
#define V(r, q) v[((r) * nc + (q)) * st]
      if (nc > 1) { m = 0;
        for (long r = 0; r < nr; r++) for (long q = 0; q < nc - 1; q++) { const double d = V(r, q + 1) - V(r, q); t[m++] = d * d; }
        s += psum(t, m, 1); n += m; }
      if (nr > 1) { m = 0;
        for (long r = 0; r < nr - 1; r++) for (long q = 0; q < nc; q++) { const double d = V(r + 1, q) - V(r, q); t[m++] = d * d; }
        s += psum(t, m, 1); n += m; }
      if (c->second_order) {
        if (nc > 2) { m = 0;
          for (long r = 0; r < nr; r++) for (long q = 0; q < nc - 2; q++) { const double d = (V(r, q) - 2.0 * V(r, q + 1)) + V(r, q + 2); t[m++] = d * d; }
          s += psum(t, m, 1); n += m; }
        if (nr > 2) { m = 0;
          for (long r = 0; r < nr - 2; r++) for (long q = 0; q < nc; q++) { const double d = (V(r, q) - 2.0 * V(r + 1, q)) + V(r + 2, q); t[m++] = d * d; }
          s += psum(t, m, 1); n += m; }
      }
#undef V
    }
  }
  *sum_sq = s; *num = n;
}

/* compute_regularization_terms of the state with subfault sf set to slip p0 and rupture velocity p4 */
static void regterms(ctx_t *c, long sf, double p0, double p4, double *out) {
  const long N = c->N; double *xs = c->wx, *ru = c->wr;
  memcpy(xs, c->x, (size_t)(4 * N) * sizeof(double)); xs[4 * sf] = p0;       /* slips = xs[0:4N:4] */
  memcpy(ru, c->x + 4 * N, (size_t)N * sizeof(double)); ru[sf] = p4;
  double slip_term, rup_term;
  if (c->normalize) {
    double ss, rs; long sn, rn;
    smooth(c, xs, 4, 1, &ss, &sn); smooth(c, ru, 1, 0, &rs, &rn);
    const double slip_mean = (sn > 0) ? ss / (double)(sn > 1 ? sn : 1) : 0.0;
    const double rup_mean = (rn > 0) ? rs / (double)(rn > 1 ? rn : 1) : 0.0;
    slip_term = slip_mean / c->slip_ref; rup_term = rup_mean / c->rup_ref;
  } else {
    double *t = c->wt;
    for (long k = 0; k < N; k++) t[k] = xs[4 * k] * xs[4 * k];
    slip_term = psum(t, N, 1);
    for (long k = 0; k < N; k++) t[k] = ru[k] * ru[k];
    rup_term = psum(t, N, 1);
  }
  const double slip_pen = c->lam_slip * slip_term, rup_pen = c->lam_rup * rup_term;
  double moment_pen = 0.0;
  if (c->use_moment) {
    double M0;
    if (c->moment_mode == 1) {
      if (c->mom_copy) { double *t = c->wt; for (long k = 0; k < N; k++) t[k] = xs[4 * k]; M0 = dotp(c, N, c->mu_area, 1, t, 1); }
      else M0 = dotp(c, N, c->mu_area, 1, xs, 4);
    } else M0 = c->rig_area * psum(xs, N, 4);
    const double rel = (M0 - c->moment_target) / c->moment_target;
    moment_pen = c->lam_moment * (rel * rel);
  }
  out[0] = slip_pen; out[1] = rup_pen; out[2] = moment_pen; out[3] = slip_pen + rup_pen + moment_pen;
}

/* static GNSS misfit and regularisation terms of the kb proposals */
long fn_terms(ctx_t *c, long kb) {
  const long N = c->N, no = c->nobs; const double *x = c->x;
  for (long j = 0; j < kb; j++) {
    const long sf = c->c_sf[j]; const double *p = c->c_par + 5 * j;
    if (c->have_gnss && c->c_which[j] <= 1) {
      const double r_old = x[4 * sf + 1] * (M_PI / 180.0), r_new = p[1] * (M_PI / 180.0);
      const double d_ss = p[0] * cos(r_new) - x[4 * sf] * cos(r_old);
      const double d_ds = p[0] * sin(r_new) - x[4 * sf] * sin(r_old);
      double *dp = c->dstat_c + j * no, *t = c->wt;
      for (long i = 0; i < no; i++) dp[i] = c->dstat[i] + (d_ss * c->Gss[i * N + sf] + d_ds * c->Gds[i * N + sf]);
      for (long i = 0; i < no; i++) { const double r = c->dobs[i] - dp[i]; t[i] = (c->w[i] * r) * r; }
      const double vr = 1.0 - psum(t, no, 1) / c->gnorm;
      c->c_fstat[j] = c->gweight * (1.0 - vr); c->c_gn[j] = 1;
    } else { c->c_fstat[j] = c->f_static; c->c_gn[j] = 0; }
    if (c->regularize) regterms(c, sf, p[0], p[4], c->c_reg + 4 * j);
  }
  return kb;
}

/* heat-bath decisions in order; returns -(j+1) when proposal j was accepted (and applied), else kb */
long fn_decide(ctx_t *c, long kb) {
  const long N = c->N;
  for (long j = 0; j < kb; j++) {
    const double f_prop = c->regularize ? (c->vals[j] + c->c_fstat[j]) + c->c_reg[4 * j + 3] : c->vals[j] + c->c_fstat[j];
    const double dE = f_prop - c->f_curr;
    const double z = dE / pymax(c->T, 1e-300);
    double p;
    if (!isfinite(z)) p = (z > 0) ? 0.0 : 1.0;
    else if (z >= 0.0) { const double ez = exp(-z); p = ez / (1.0 + ez); }
    else p = 1.0 / (1.0 + exp(z));
    const int accept = c->c_u[j] < p;
    if (dE > 0) c->up_prop++; else c->down_prop++;
    if (accept) {
      const long sf = c->c_sf[j]; const double *q = c->c_par + 5 * j;
      c->x[4 * sf] = q[0]; c->x[4 * sf + 1] = q[1]; c->x[4 * sf + 2] = q[2]; c->x[4 * sf + 3] = q[3]; c->x[4 * N + sf] = q[4];
      if (c->c_gn[j]) memcpy(c->dstat, c->dstat_c + j * c->nobs, (size_t)c->nobs * sizeof(double));
      c->f_static = c->c_fstat[j];
      if (c->regularize) { c->reg_slip = c->c_reg[4 * j]; c->reg_rup = c->c_reg[4 * j + 1]; c->reg_moment = c->c_reg[4 * j + 2];
                           c->reg_total = c->c_reg[4 * j + 3]; }
      c->f_curr = f_prop;
      if (c->f_curr < c->f_best) { c->f_best = c->f_curr; memcpy(c->xbest, c->x, (size_t)(5 * N) * sizeof(double)); c->best_changed = 1; }
      c->accepted++;
      if (dE > 0) c->up_acc++; else c->down_acc++;
      if (j + 1 < kb) { c->s_hi = c->c_rng[4 * j]; c->s_lo = c->c_rng[4 * j + 1]; c->has32 = (long)c->c_rng[4 * j + 2]; c->u32 = c->c_rng[4 * j + 3]; }
      return -(j + 1);
    }
  }
  return kb;
}
"""

    @classmethod
    def _build(cls):
        """Compile the C source into the run directory (once per source) and load it."""
        import ctypes, hashlib, subprocess
        cdecl = {'long': 'long', 'double': 'double', 'double*': 'double *', 'long*': 'long *', 'void*': 'void *',
                 'uint64_t': 'uint64_t', 'uint64_t*': 'uint64_t *'}
        src = cls._CSRC.replace('@FIELDS@', '\n'.join(f'  {cdecl[t]} {n};' for t, n in cls._FIELDS))
        flags = ['-O2', '-shared', '-fPIC', '-ffp-contract=off', '-fno-builtin', '-fno-fast-math']
        failed = []
        for cc in dict.fromkeys(c for c in (os.environ.get('CC'), 'gcc', 'cc') if c):   # CC may be a compiler without these flags
            tag = hashlib.sha1((src + cc + ' '.join(flags)).encode()).hexdigest()[:12]
            so = os.path.abspath(f'fast_native_{tag}.so')
            if os.path.exists(so):
                break
            csrc = os.path.abspath(f'fast_native_{tag}_{os.getpid()}.c'); tmp = so + f'.{os.getpid()}.tmp'
            with open(csrc, 'w') as fh:
                fh.write(src)
            try:
                subprocess.run([cc, *flags, '-o', tmp, csrc, '-lm'], check=True, capture_output=True, text=True)
                os.replace(tmp, so)
                break
            except (OSError, subprocess.CalledProcessError) as e:
                failed.append(f"{cc}: {' '.join(str(getattr(e, 'stderr', None) or e).split())[:120]}")
            finally:
                for f in (csrc, tmp):
                    if os.path.exists(f):
                        os.remove(f)
        else:
            raise RuntimeError('no C compiler built the source (' + '; '.join(failed) + ')')
        lib = ctypes.CDLL(so)
        for nm in ('fn_gen', 'fn_terms', 'fn_decide'):
            f = getattr(lib, nm); f.argtypes = (ctypes.c_void_p, ctypes.c_long); f.restype = ctypes.c_long
        cmap = {'long': ctypes.c_long, 'double': ctypes.c_double, 'uint64_t': ctypes.c_uint64}
        Ctx = type('_FastNativeCtx', (ctypes.Structure,), {'_fields_': [(n, cmap.get(t, ctypes.c_void_p)) for t, n in cls._FIELDS]})
        return lib, Ctx, f'{os.path.basename(so)}, built with {cc}'

    @staticmethod
    def _find_ddot():
        """The dot-product routines of the BLAS libraries loaded in this process (numpy's own among them)."""
        import ctypes
        libs = []
        try:
            with open('/proc/self/maps') as fh:
                for ln in fh:
                    f = ln.split(None, 5)
                    if len(f) == 6:
                        pth = f[5].strip(); b = os.path.basename(pth).lower()
                        if pth.startswith('/') and '.so' in b and pth not in libs and any(
                                t in b for t in ('blas', 'mkl', 'flexi', 'atlas', 'armpl', 'nvpl', 'blis')):
                            libs.append(pth)
        except OSError:
            pass
        libs.sort(key=lambda q: 0 if 'numpy' in q.lower() else 1)      # numpy's own library first
        out = []
        for pth in libs:
            try:
                lib = ctypes.CDLL(pth)
            except OSError:
                continue
            for sym, mode in (('scipy_cblas_ddot64_', 1), ('cblas_ddot64_', 1), ('scipy_cblas_ddot', 2), ('cblas_ddot', 2)):
                try:
                    f = getattr(lib, sym)
                except AttributeError:
                    continue
                out.append((ctypes.cast(f, ctypes.c_void_p).value, mode, f'{sym} of {os.path.basename(pth)}', lib))
        return out

    @classmethod
    def create(cls, batch, x, rng, slip_b, rake_b, subfault_distances, static_gnss):
        """The native object, or None (with the reason printed) when the engine has to keep the Python path."""
        try:
            if MOVE_STEP_MODE != 'asa':
                raise RuntimeError("needs MOVE_STEP_MODE = 'asa'")
            if ACCEPTANCE_MODE == 'metropolis':
                raise RuntimeError('needs the heat-bath acceptance')
            if rng.bit_generator.state.get('bit_generator') != 'PCG64':
                raise RuntimeError('needs the PCG64 generator')
            self = cls(batch, x, slip_b, rake_b, subfault_distances, static_gnss)
            self._selftest(x, static_gnss)
            print(f"[CPU] FAST_CPU_NATIVE: proposals, GNSS and regularisation terms and decisions in compiled code "
                  f"({self.so}; dot products: {self.ddot_name}); self-test against the Python functions passed "
                  f"({self.ntest} proposals, bit for bit)")
            return self
        except Exception as e:
            msg = getattr(e, 'stderr', None) or str(e)
            print(f"[CPU] FAST_CPU_NATIVE not used, the Python path stays: {type(e).__name__}: {str(msg).strip()[:300]}")
            return None

    def __init__(self, batch, x, slip_b, rake_b, subfault_distances, static_gnss):
        import ctypes
        N = int(N_SUBFAULTS); K = int(batch.K); self.batch = batch; self.K = K
        lib, Ctx, self.so = self._build()
        self.lib = lib; self.c = c = Ctx(); self._p = ctypes.addressof(c); self._keep = {}
        f64 = lambda a: np.ascontiguousarray(a, dtype=np.float64)
        i64 = lambda a: np.ascontiguousarray(a, dtype=np.int64)
        def arr(name, a):
            self._keep[name] = a; setattr(c, name, a.ctypes.data); return a
        c.N, c.K, c.NP = N, K, int(batch.NP)
        if batch.host.dtype != np.float64 or not batch.host.flags.c_contiguous or batch.host.shape != (K, batch.NP):
            raise RuntimeError('unexpected kernel-row buffer')
        arr('host', batch.host)
        self.vals = arr('vals', np.zeros(K)); self.xbest = arr('xbest', np.zeros(5 * N))
        self._xptr = None; self._setx(x)
        self._allowed = [int(v) for v in globals().get('_ALLOWED_WHICH', [0, 1, 2, 3, 4])]
        self._rise = globals().get('_rise_pair') or (lambda slip, t1, t2: (t1, t2))
        c.move_all = int(bool(MOVE_ALL_PARAMS)); c.nallowed = len(self._allowed); arr('allowed', i64(self._allowed))
        self._slip_b = [tuple(float(v) for v in slip_b(k)) for k in range(N)]
        self._rake_b = [tuple(float(v) for v in rake_b(k)) for k in range(N)]
        arr('slip_lo', f64([b[0] for b in self._slip_b])); arr('slip_hi', f64([b[1] for b in self._slip_b]))
        arr('rake_lo', f64([b[0] for b in self._rake_b])); arr('rake_hi', f64([b[1] for b in self._rake_b]))
        c.t1lo, c.t1hi = (float(v) for v in T1_BOUNDS); c.t2lo, c.t2hi = (float(v) for v in T2_BOUNDS)
        c.vlo, c.vhi = V_RUP_MIN * 1000.0, V_RUP_MAX * 1000.0
        self._dist = arr('dist', f64(np.asarray(subfault_distances).reshape(-1)))
        if self._dist.size != N:
            raise RuntimeError('unexpected distance array')
        c.rise_scaled = int(globals().get('RISE_TIME_MODE') == 'slip_scaled' and '_rise_pair' in globals())
        if c.rise_scaled:
            c.rise_scale, c.rise_min, c.rise_max = float(RISE_SCALE_S), float(RISE_MIN_S), float(RISE_MAX_S)
        c.DT = float(DT); c.psm = float(batch._psm)
        # static GNSS
        sg = static_gnss; self.have_gnss = sg is not None; c.have_gnss = int(self.have_gnss); no = 0
        if sg is not None:
            for a in (sg.G_ss, sg.G_ds, sg.d_obs, sg.w):
                if a.dtype != np.float64:
                    raise RuntimeError('static GNSS arrays are not float64')
            no = int(sg.d_obs.size)
            if sg.G_ss.shape != (no, N) or sg.G_ds.shape != (no, N):
                raise RuntimeError('unexpected static GNSS kernel shape')
            arr('Gss', f64(sg.G_ss)); arr('Gds', f64(sg.G_ds)); arr('dobs', f64(sg.d_obs)); arr('w', f64(sg.w))
            c.gnorm = float(sg.norm); c.gweight = float(STATIC_GNSS_WEIGHT)
        c.nobs = no
        self.dstat = arr('dstat', np.zeros(max(no, 1))); self.dstat_c = arr('dstat_c', np.zeros((K, max(no, 1))))
        # regularisation
        c.regularize = int(bool(REGULARIZE)); c.normalize = int(bool(NORMALIZE_PENALTIES)); nt = N
        c.second_order = int(bool(globals().get('SECOND_ORDER_RUPTURE_SMOOTHING', False)))
        g = globals().get('_GRAPH'); c.reg_mode = 0; npad = 1
        if REGULARIZE and NORMALIZE_PENALTIES:
            if g is not None:
                c.reg_mode = 1
                gi, gj = arr('gi', i64(g['i'])), arr('gj', i64(g['j']))
                gm = arr('gmiss', f64(g['missing'])); c.npair = int(gi.size); c.gmiss_num = int(g['missing'].sum())
                ta, tb, tc = arr('ta', i64(g['ta'])), arr('tb', i64(g['tb'])), arr('tc', i64(g['tc']))
                c.ntrip = int(ta.size)
                if gm.size != N or gj.size != gi.size or tb.size != ta.size or tc.size != ta.size:
                    raise RuntimeError('unexpected neighbour graph')
                for a in (gi, gj, ta, tb, tc):
                    if a.size and (a.min() < 0 or a.max() >= N):
                        raise RuntimeError('neighbour index out of range')
                nt = max(nt, int(gi.size), int(ta.size))
            elif _reg_grid_shape is not None and int(_reg_grid_shape[0]) * int(_reg_grid_shape[1]) == N \
                    and _reg_grid_shape[0] > 0 and _reg_grid_shape[1] > 0:
                c.reg_mode = 2; c.nrows, c.ncols = int(_reg_grid_shape[0]), int(_reg_grid_shape[1])
                npad = (c.nrows + 2) * (c.ncols + 2); nt = max(nt, npad)
            else:
                raise RuntimeError('smoothing on a 1-D chain is not covered')
            c.slip_ref = float(max(SMOOTH_BASELINE_EPS, _slip_smooth0 if _slip_smooth0 is not None else 1.0))
            c.rup_ref = float(max(SMOOTH_BASELINE_EPS, _rup_smooth0 if _rup_smooth0 is not None else 1.0))
        c.lam_slip, c.lam_rup = float(LAMBDA_SLIP), float(LAMBDA_RUP)
        c.use_moment = 0
        if (REGULARIZE and USE_MOMENT_CONSTRAINT and MOMENT_TARGET is not None and MOMENT_TARGET not in (0, 0.0)
                and SUBFAULT_LENGTH_KM is not None and SUBFAULT_WIDTH_KM is not None):
            c.use_moment = 1; mu = globals().get('_MU_AREA')
            c.moment_target, c.lam_moment = float(MOMENT_TARGET), float(LAMBDA_MOMENT)
            if mu is not None:
                c.moment_mode = 1; arr('mu_area', f64(mu))
                if self._keep['mu_area'].size != N:
                    raise RuntimeError('unexpected mu*area array')
            else:
                c.moment_mode = 2
                c.rig_area = float(RIGIDITY_PA) * (float(SUBFAULT_LENGTH_KM) * 1e3 * float(SUBFAULT_WIDTH_KM) * 1e3)
        # proposals of a batch and scratch
        self.c_sf = arr('c_sf', np.zeros(K, np.int64)); arr('c_which', np.zeros(K, np.int64))
        self.c_par = arr('c_par', np.zeros((K, 5))); self.c_u = arr('c_u', np.zeros(K)); arr('c_rng', np.zeros((K, 4), np.uint64))
        self.c_fstat = arr('c_fstat', np.zeros(K)); arr('c_gn', np.zeros(K, np.int64)); self.c_reg = arr('c_reg', np.zeros((K, 4)))
        arr('wx', np.zeros(4 * N)); arr('wr', np.zeros(N)); arr('wt', np.zeros(max(nt, no, 8) + 8)); arr('wp', np.zeros(npad))
        self._ddots = self._find_ddot() + [(None, 0, 'plain loop', None)]
        self.ddot_name = 'none needed'; self.ntest = 0
        p = self._p
        self.gen = lambda kb, f=lib.fn_gen: f(p, kb)
        self.terms = lambda kb, f=lib.fn_terms: f(p, kb)
        self.decide = lambda kb, f=lib.fn_decide: f(p, kb)

    def _setx(self, x):
        if x.dtype != np.float64 or not x.flags.c_contiguous or x.size != 5 * N_SUBFAULTS or not x.flags.writeable:
            raise RuntimeError('unexpected model vector')
        self._keep['x'] = x; self.c.x = x.ctypes.data; self._xptr = x.ctypes.data

    def _set_rng(self, st):
        c = self.c; s = st['state']; m = (1 << 64) - 1
        c.s_hi, c.s_lo = s['state'] >> 64, s['state'] & m; c.i_hi, c.i_lo = s['inc'] >> 64, s['inc'] & m
        c.has32, c.u32 = int(st['has_uint32']), int(st['uinteger'])
        self._st = {'bit_generator': st['bit_generator'], 'state': dict(s), 'has_uint32': st['has_uint32'], 'uinteger': st['uinteger']}

    def _get_rng(self):
        c = self.c; st = self._st
        st['state']['state'] = (int(c.s_hi) << 64) | int(c.s_lo); st['has_uint32'] = int(c.has32); st['uinteger'] = int(c.u32)
        return st

    def begin(self, x, d_static, f_static, reg, f_curr, f_best, T, tau, rng):
        """Take over the chain's state at the start of a temperature step."""
        c = self.c
        if x.ctypes.data != self._xptr:
            self._setx(x)
        self._set_rng(rng.bit_generator.state)
        if self.have_gnss:
            self.dstat[:] = d_static
        self._dpy = d_static
        c.f_static = f_static
        if reg is not None:
            c.reg_slip, c.reg_rup, c.reg_moment, c.reg_total = reg['slip'], reg['rup'], reg['moment'], reg['total']
        c.f_curr, c.f_best, c.T, c.tau = f_curr, f_best, T, tau
        c.accepted = c.up_prop = c.up_acc = c.down_prop = c.down_acc = c.best_changed = 0

    def end(self, rng):
        """Hand the chain's state back: (d_static, f_static, reg, f_curr, f_best, new best model or None, accepted,
        uphill proposed, uphill accepted, downhill proposed, downhill accepted)."""
        c = self.c
        rng.bit_generator.state = self._get_rng()
        return (self.dstat.copy() if self.have_gnss else self._dpy, float(c.f_static),
                {'slip': float(c.reg_slip), 'rup': float(c.reg_rup), 'moment': float(c.reg_moment), 'total': float(c.reg_total)},
                float(c.f_curr), float(c.f_best), self.xbest.copy() if c.best_changed else None,
                int(c.accepted), int(c.up_prop), int(c.up_acc), int(c.down_prop), int(c.down_acc))

    # ---- self-test: the engine's own Python lines as the reference ----
    def _ref_gen(self, rng, x, kb):
        N = N_SUBFAULTS; out = []
        for _j in range(kb):
            sf = rng.integers(0, N)
            whichs = list(self._allowed) if MOVE_ALL_PARAMS else [self._allowed[rng.integers(0, len(self._allowed))]]
            base = 4 * sf
            pk = [x[base + 0], x[base + 1], x[base + 2], x[base + 3], x[4 * N + sf]]
            for which in whichs:
                if which == 0:
                    pk[0] = propose_param(rng, pk[0], self._slip_b[sf], 0.0)
                elif which == 1:
                    pk[1] = propose_param(rng, pk[1], self._rake_b[sf], 0.0)
                elif which == 2:
                    pk[2] = propose_param(rng, pk[2], T1_BOUNDS, 0.0)
                elif which == 3:
                    pk[3] = propose_param(rng, pk[3], T2_BOUNDS, 0.0)
                elif which == 4:
                    v_curr = max(float(pk[4]), 1e-6)
                    pk[4] = propose_param(rng, v_curr, (V_RUP_MIN * 1000.0, V_RUP_MAX * 1000.0), 0.0)
            which = min(whichs)
            t_eval = float(self._dist[sf]) / max(pk[4], 1e-6)
            pe = (pk[0], pk[1], *self._rise(pk[0], pk[2], pk[3]), t_eval, pk[4])
            u = rng.random()
            out.append((sf, base, pe, pk, which, u, rng.bit_generator.state))
        return out

    def _ref_terms(self, x, cd, d_static, f_static, sg):
        sf, base, pe, pk, which, u, rst = cd
        if sg is not None and which <= 1:
            dsp = d_static + static_gnss_delta(sf, x[base + 0], x[base + 1], pk[0], pk[1], sg)
            fs = compute_static_gnss_misfit(dsp, sg)
        else:
            dsp = d_static; fs = f_static
        rp = None
        if REGULARIZE:
            xp = x.copy()
            xp[base + 0] = pk[0]; xp[base + 1] = pk[1]; xp[base + 2] = pk[2]; xp[base + 3] = pk[3]; xp[4 * N_SUBFAULTS + sf] = pk[4]
            rp = compute_regularization_terms(xp)
        return dsp, fs, rp

    def _selftest(self, x0, sg):
        """Proposals, kernel rows, GNSS and regularisation terms and decisions of the compiled code against the
        engine's Python functions on test states, bit for bit; chooses the dot-product routine that reproduces
        np.dot. Raises when anything differs. Leaves the model, the generator and the step scale as they were."""
        c = self.c; N = N_SUBFAULTS; K = self.K; batch = self.batch
        bits = lambda a: np.asarray(a, dtype=np.float64).tobytes()
        tr = np.random.Generator(np.random.PCG64(20240403))            # test states (not the chain's generator)
        rng = np.random.Generator(np.random.PCG64(7))                  # reference generator for the proposals
        lo = np.array([b[0] for b in self._slip_b]); hi = np.array([b[1] for b in self._slip_b])
        rlo = np.array([b[0] for b in self._rake_b]); rhi = np.array([b[1] for b in self._rake_b])
        tau_keep = globals().get('_ASA_TAU'); host_keep = batch.host.copy(); xkeep = self._keep['x']
        ntrial = max(12, -(-192 // K)); cases = []
        try:
            for it in range(ntrial):
                xt = np.array(x0, dtype=np.float64, copy=True)
                if it % 4:                                              # every 4th state is the start model
                    f = tr.random(N) * (0.02 if it % 4 == 1 else 1.0)
                    xt[0:4 * N:4] = lo + f * (hi - lo)
                    xt[1:4 * N:4] = rlo + tr.random(N) * (rhi - rlo)
                    xt[2:4 * N:4] = T1_BOUNDS[0] + tr.random(N) * (T1_BOUNDS[1] - T1_BOUNDS[0])
                    xt[3:4 * N:4] = T2_BOUNDS[0] + tr.random(N) * (T2_BOUNDS[1] - T2_BOUNDS[0])
                    xt[4 * N:] = 1000.0 * (V_RUP_MIN + tr.random(N) * (V_RUP_MAX - V_RUP_MIN))
                tau = float(ASA_TAU0 * 10.0 ** (-3.0 * tr.random()))
                globals()['_ASA_TAU'] = tau
                kb = K if it % 5 else max(1, K - 1)
                st0 = rng.bit_generator.state
                cands = self._ref_gen(rng, xt, kb)
                batch.fill(cands); rows = batch.host.copy()
                d_static = static_gnss_forward(xt, sg) if sg is not None else None
                f_static = compute_static_gnss_misfit(d_static, sg) if sg is not None else 0.0
                reg = compute_regularization_terms(xt)
                T = float(10.0 ** (-2.0 - 3.0 * tr.random()))
                f_curr = 100.0 + f_static + reg['total']
                terms = [self._ref_terms(xt, cd, d_static, f_static, sg) for cd in cands]
                vals = np.array([100.0 + T * (4.0 * tr.random() - 2.0) + (f_static - t[1]) + (reg['total'] - (t[2]['total'] if t[2] else 0.0))
                                 for t in terms] + [0.0] * (K - kb))
                cases.append((xt, tau, kb, st0, cands, rows, d_static, f_static, reg, T, f_curr, terms, vals))
        finally:
            globals()['_ASA_TAU'] = tau_keep; batch.host[:] = host_keep

        def run(ddot, mode, mom_copy):
            c.ddot = ddot; c.ddot_mode = mode; c.mom_copy = mom_copy
            for (xt, tau, kb, st0, cands, rows, d_static, f_static, reg, T, f_curr, terms, vals) in cases:
                xw = xt.copy(); self._setx(xw); self._set_rng(st0)
                if self.have_gnss:
                    self.dstat[:] = d_static
                c.f_static = f_static; c.reg_slip, c.reg_rup, c.reg_moment, c.reg_total = (reg[k] for k in ('slip', 'rup', 'moment', 'total'))
                c.f_curr = f_curr; c.f_best = f_curr; c.T = T; c.tau = tau
                c.accepted = c.up_prop = c.up_acc = c.down_prop = c.down_acc = c.best_changed = 0
                self.gen(kb)
                if bits(batch.host) != bits(rows):
                    return 'kernel rows'
                for j, cd in enumerate(cands):
                    if int(self.c_sf[j]) != int(cd[0]) or bits(self.c_par[j]) != bits(cd[3]) or bits(self.c_u[j]) != bits(cd[5]):
                        return 'proposals'
                if self._get_rng() != cands[-1][6]:
                    return 'generator state'
                self.terms(kb)
                for j, (cd, (dsp, fs, rp)) in enumerate(zip(cands, terms)):
                    if bits(self.c_fstat[j]) != bits(fs) or (self.have_gnss and cd[4] <= 1 and bits(self.dstat_c[j]) != bits(dsp)):
                        return 'static GNSS term'
                    if rp is not None and bits(self.c_reg[j]) != bits([rp['slip'], rp['rup'], rp['moment'], rp['total']]):
                        return 'regularisation terms'
                # decisions: the engine's lines
                self.vals[:] = vals; m = self.decide(kb)
                xr = xt.copy(); f_c = f_curr; acc = None; up = dn = 0
                for j, (cd, (dsp, fs, rp)) in enumerate(zip(cands, terms)):
                    f_prop = float(vals[j]) + fs + rp['total'] if rp is not None else float(vals[j]) + fs
                    dE = f_prop - f_c; z = dE / max(T, 1e-300)
                    if not math.isfinite(z):
                        pr = 0.0 if z > 0 else 1.0
                    elif z >= 0.0:
                        ez = math.exp(-z); pr = ez / (1.0 + ez)
                    else:
                        pr = 1.0 / (1.0 + math.exp(z))
                    if dE > 0:
                        up += 1
                    else:
                        dn += 1
                    if cd[5] < pr:
                        sf, base, pk = cd[0], cd[1], cd[3]
                        xr[base + 0] = pk[0]; xr[base + 1] = pk[1]; xr[base + 2] = pk[2]; xr[base + 3] = pk[3]; xr[4 * N + sf] = pk[4]
                        f_c = f_prop; acc = j
                        break
                if m != (kb if acc is None else -(acc + 1)) or bits(xw) != bits(xr) or bits(c.f_curr) != bits(f_c) \
                        or (int(c.up_prop), int(c.down_prop)) != (up, dn):
                    return 'decisions'
                if acc is not None:
                    dsp, fs, rp = terms[acc]
                    if bits(c.f_static) != bits(fs) or (self.have_gnss and bits(self.dstat) != bits(dsp)) \
                            or (rp is not None and bits(c.reg_total) != bits(rp['total'])) \
                            or self._get_rng() != (cands[acc][6] if acc + 1 < kb else cands[-1][6]):
                        return 'state after an accepted proposal'
            return None

        try:
            why = []
            for ddot, mode, name, _lib in self._ddots:
                for mom_copy in (0, 1):
                    bad = run(ddot, mode, mom_copy)
                    if bad is None:
                        self.ddot_name = name; self.ntest = sum(cs[2] for cs in cases)
                        return
                    why.append(f'{name}: {bad}')
                    if bad in ('kernel rows', 'proposals', 'generator state', 'static GNSS term', 'decisions'):
                        break                                           # does not depend on the dot product
            raise RuntimeError('self-test differs from the Python functions (' + '; '.join(dict.fromkeys(why)) + ')')
        finally:
            self._setx(xkeep); batch.host[:] = host_keep


def run_sa(G_matrix, d_obs, subfault_distances, fault_geom=None, strike=0.0, dip=0.0, static_gnss=None):
    """
    Run Simulated Annealing with optional Replica Exchange Parallel Tempering.
    static_gnss: optional StaticGNSS; its misfit is added to the waveform misfit.

    When USE_REPLICA_EXCHANGE=True:
    - Each MPI rank runs at a different temperature
    - Periodically attempts swaps between adjacent temperature replicas
    - Returns rank-specific final model and globally best model (rank 0)
    """

    # ========================================
    # MPI Initialization (if enabled)
    # ========================================
    comm = None
    rank = 0
    size = 1

    if USE_REPLICA_EXCHANGE and HAS_MPI:
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        size = comm.Get_size()

        if rank == 0:
            print(f"[MPI] Replica Exchange enabled: {size} replicas")
    elif USE_REPLICA_EXCHANGE and not HAS_MPI:
        print("WARNING: USE_REPLICA_EXCHANGE=True but mpi4py not available. Running single-process.")

    # Make RNG seed rank-specific for independent sampling
    seed = (RNG_SEED if RNG_SEED is not None else 42) + rank

    def _logistic01(z):
        """Numerically stable 1/(1+exp(z)).
        Avoids overflow when z >> 0 and loss of precision when z << 0.
        """
        # Handle special cases (nan/inf) defensively
        if not math.isfinite(z):
            return 0.0 if z > 0 else 1.0
        if z >= 0.0:
            ez = math.exp(-z)
            return ez / (1.0 + ez)  # when z is large, ez->0, result->0
        else:
            # z < 0: exp(z) is small, safe to compute directly
            return 1.0 / (1.0 + math.exp(z))

    rng = np.random.default_rng(seed)
    bounds = build_bounds(subfault_distances)
    n_params = len(bounds)
    assert n_params == 5 * N_SUBFAULTS

    # Initialize grid shape for smoothness regularization if enabled
    global _reg_grid_shape
    _reg_grid_shape = _infer_grid_shape_from_geom(fault_geom)

    # Initial model
    x = compute_initial_model(rng, bounds)

    # Initialize baseline smoothness from initial model (for normalized regularization)
    _init_smoothness_baseline(x)

    # Decide GPU forward usage (requires cupy)
    gpu_enabled = False
    cp = None
    if USE_GPU_FORWARD:
        try:
            import cupy as _cp
            cp = _cp
            gpu_enabled = True
        except Exception:
            gpu_enabled = False

    # Observed data already filtered in main() if USE_FILTER=True, no need to filter again
    d_obs_f = d_obs
    n_traces = N_STATIONS * N_COMPONENTS
    trace_rms = np.zeros(n_traces)

    # Compute normalization factors: use max RMS across components per station
    # This preserves relative amplitudes between components at the same station
    for station_idx in range(N_STATIONS):
        # Compute RMS for each component at this station
        component_rms = []
        for comp_idx in range(N_COMPONENTS):
            trace_idx = station_idx * N_COMPONENTS + comp_idx
            s = trace_idx * N_POINTS
            e = (trace_idx + 1) * N_POINTS
            val = float(np.sqrt(np.mean(d_obs_f[s:e]**2)))
            component_rms.append(val if val > 1e-10 else 1.0)

        # Use max RMS across components for this station
        station_norm = max(component_rms)

        # Apply same normalization factor to all components at this station
        for comp_idx in range(N_COMPONENTS):
            trace_idx = station_idx * N_COMPONENTS + comp_idx
            trace_rms[trace_idx] = station_norm

    # Build initial synthetic by summing per-subfault contribs
    # Optional: precompute frequency-domain G per subfault (CPU or GPU)
    Gss_f_list = Gds_f_list = None
    Gss_f_list_gpu = Gds_f_list_gpu = None
    if gpu_enabled:
        try:
            d_obs_gpu = cp.asarray(d_obs_f)
            G_matrix_gpu = cp.asarray(G_matrix)
            if (FAST_GPU_MOVE and FAST_GPU_LAZY and USE_L1L2_CORR_TIME_MISFIT and not USE_WAVELET_MISFIT
                    and not USE_SPECTRAL_GROUP_MISFIT and not USE_ENVELOPE_CORRELATION_TIME and NORMALIZE_TRACES
                    and N_POINTS_USED == N_POINTS):
                print("[GPU] fast move: the full-length G FFTs of the standard path are not needed, skipped")
            else:
                Gss_f_list_gpu, Gds_f_list_gpu = precompute_g_ffts_gpu(G_matrix_gpu, cp)
                print("[GPU] Precomputed G FFTs for all subfaults")
        except Exception as _e:
            print(f"WARNING: GPU FFT precompute failed, disabling GPU forward: {_e}")
            gpu_enabled = False
            Gss_f_list_gpu = Gds_f_list_gpu = None
    if not gpu_enabled:
        if PRECOMPUTE_G_FFT:
            try:
                Gss_f_list, Gds_f_list = precompute_g_ffts(G_matrix)
                print("Precomputed G FFTs for all subfaults")
            except Exception as _e:
                print(f"WARNING: failed to precompute G FFTs, falling back to on-the-fly FFTs: {_e}")
                Gss_f_list = Gds_f_list = None

    _fast = None
    _fastc = None
    _batch = None
    _native = None
    if gpu_enabled:
        n_tr = N_STATIONS * N_COMPONENTS
        if Gss_f_list_gpu is None:      # lean fast path: it also builds the contributions
            _fast = _FastGPUMove2(G_matrix_gpu, d_obs_gpu, trace_rms, cp)
        contribs_gpu = []
        for k in range(N_SUBFAULTS):
            v_k = max(x[4*N_SUBFAULTS + k], 1e-6)
            dist_k = float(subfault_distances[k])
            t_k = dist_k / v_k
            params_k = (
                x[4*k + 0], x[4*k + 1], *_rise_pair(x[4*k + 0], x[4*k + 2], x[4*k + 3]), t_k, x[4*N_SUBFAULTS + k]
            )
            ck = (_fast.contrib(k, params_k) if Gss_f_list_gpu is None else
                                  subfault_forward_contrib_from_fft_gpu(params_k, Gss_f_list_gpu[k], Gds_f_list_gpu[k], cp))
            contribs_gpu.append(ck)
        d_syn_gpu = cp.sum(cp.stack(contribs_gpu, axis=0), axis=0, dtype=cp.float64)
        d_syn_f = d_syn_gpu
        # Persistent GPU buffers for misfit evaluation (avoid per-iteration allocs)
        obs_flat_gpu = cp.empty(n_tr * N_POINTS_USED, dtype=cp.float64)
        syn_flat_gpu = cp.empty_like(obs_flat_gpu)
        tr_rms_gpu = cp.asarray(trace_rms)
        if (FAST_GPU_MOVE and USE_L1L2_CORR_TIME_MISFIT and not USE_WAVELET_MISFIT and not USE_SPECTRAL_GROUP_MISFIT
                and not USE_ENVELOPE_CORRELATION_TIME and NORMALIZE_TRACES and N_POINTS_USED == N_POINTS):
            if _fast is None:
                _fast = (_FastGPUMove2 if FAST_GPU_LAZY else _FastGPUMove)(G_matrix_gpu, d_obs_gpu, trace_rms, cp)
            # own, contiguous arrays in the fast path's precision (commit() writes into them)
            contribs_gpu = [cp.ascontiguousarray(c, dtype=_fast.rt).reshape(-1) for c in contribs_gpu]
            d_syn_gpu = cp.array(d_syn_gpu, dtype=_fast.rt, order='C').reshape(-1)
            d_syn_f = d_syn_gpu
            if int(FAST_GPU_BATCH) > 1 or FAST_CPU_NATIVE:
                if isinstance(_fast, _FastGPUMove2) and ACCEPTANCE_MODE != 'metropolis':
                    _batch = _FastGPUBatch(_fast, max(1, int(FAST_GPU_BATCH)), cp)
                    contribs_gpu = _batch.adopt(contribs_gpu)
                    _batch_ncpu = max(0, min(int(FAST_GPU_BATCH_CPU), _batch.K))
                    print(f"[GPU] {_batch.K} proposals per kernel launch (FAST_GPU_BATCH), CPU terms of {_batch_ncpu} ahead of the read")
                else:
                    print("[GPU] FAST_GPU_BATCH and FAST_CPU_NATIVE need FAST_GPU_LAZY and the heat-bath acceptance; one proposal per launch")
            print(f"[GPU] fast move enabled ({FAST_GPU_DTYPE}, FFT length {_fast.npad} instead of {N_PAD})")
        elif FAST_GPU_MOVE:
            print("[GPU] FAST_GPU_MOVE requested but the misfit settings are not supported; using the standard path")
    else:
        contribs = compute_per_subfault_contribs(x, G_matrix, Gss_f_list, Gds_f_list, subfault_distances)
        d_syn = np.sum(contribs, axis=0)
        d_syn_f = apply_filter_if_needed(d_syn)
        _fastc = None
        if (FAST_CPU_MOVE and USE_L1L2_CORR_TIME_MISFIT and not USE_WAVELET_MISFIT and not USE_SPECTRAL_GROUP_MISFIT
                and not USE_ENVELOPE_CORRELATION_TIME and NORMALIZE_TRACES and N_POINTS_USED == N_POINTS):
            _fastc = _FastCPUMove(G_matrix, d_obs_f, trace_rms, FAST_CPU_THREADS)
            d_syn_f = d_syn.copy()
            print(f"[CPU] fast move enabled ({FAST_CPU_THREADS} threads, FFT length {_fastc.npad} instead of {N_PAD})")
    # Initial misfit (waveform) and regularization
    if gpu_enabled and USE_WAVELET_MISFIT and isinstance(WAVELET_TYPE, str) and WAVELET_TYPE.lower() in ("myw", "meyer-yamada", "meyer_yamada") and USE_GPU_MYW_ACCEL:
        # Vectorized packing & normalization
        obs_block = d_obs_gpu.reshape(n_tr, N_POINTS)[:, :N_POINTS_USED]
        syn_block = d_syn_gpu.reshape(n_tr, N_POINTS)[:, :N_POINTS_USED]
        if NORMALIZE_TRACES:
            obs_block = obs_block / tr_rms_gpu[:, None]
            syn_block = syn_block / tr_rms_gpu[:, None]
        obs_flat_gpu[:] = obs_block.ravel()
        syn_flat_gpu[:] = syn_block.ravel()
        total, _low, _high = compute_myw_wavelet_misfit_gpu(
            obs_flat_gpu, syn_flat_gpu, n_tr, N_POINTS_USED,
            WAVELET_LEVEL, WAVELET_L1_WEIGHT, WAVELET_L2_WEIGHT,
            WAVELET_HIGHFREQ_START, return_breakdown=True
        )
        f_wave = float(total)
    elif gpu_enabled and USE_SPECTRAL_GROUP_MISFIT:
        obs_block = d_obs_gpu.reshape(n_tr, N_POINTS)[:, :N_POINTS_USED]
        syn_block = d_syn_gpu.reshape(n_tr, N_POINTS)[:, :N_POINTS_USED]
        if NORMALIZE_TRACES:
            obs_block = obs_block / tr_rms_gpu[:, None]
            syn_block = syn_block / tr_rms_gpu[:, None]
        obs_flat_gpu[:] = obs_block.ravel()
        syn_flat_gpu[:] = syn_block.ravel()
        f_wave, _det = compute_spectral_group_misfit_gpu(
            obs_flat_gpu, syn_flat_gpu, n_tr, N_POINTS_USED,
            l1_weight=WAVELET_L1_WEIGHT, l2_weight=WAVELET_L2_WEIGHT,
            band_normalize_low=WAVELET_BAND_NORMALIZE_LOW,
            low_weight=WAVELET_LOW_GROUP_WEIGHT, high_weight=WAVELET_HIGH_GROUP_WEIGHT,
            return_details=True, cp=cp
        )
    elif gpu_enabled and USE_L1L2_CORR_TIME_MISFIT:
        obs_block = d_obs_gpu.reshape(n_tr, N_POINTS)[:, :N_POINTS_USED]
        syn_block = d_syn_gpu.reshape(n_tr, N_POINTS)[:, :N_POINTS_USED]
        if NORMALIZE_TRACES:
            obs_block = obs_block / tr_rms_gpu[:, None]
            syn_block = syn_block / tr_rms_gpu[:, None]
        obs_flat_gpu[:] = obs_block.ravel()
        syn_flat_gpu[:] = syn_block.ravel()
        f_wave, _det = compute_time_combined_misfit_gpu(
            obs_flat_gpu, syn_flat_gpu, n_tr, N_POINTS_USED,
            l1_weight=WAVELET_L1_WEIGHT, l2_weight=WAVELET_L2_WEIGHT,
            low_weight=WAVELET_LOW_GROUP_WEIGHT, high_weight=WAVELET_HIGH_GROUP_WEIGHT,
            return_details=True, cp=cp
        )
    elif gpu_enabled and (not USE_WAVELET_MISFIT) and (not USE_SPECTRAL_GROUP_MISFIT) and (not USE_L1L2_CORR_TIME_MISFIT):
        # SSR fallback vectorized
        obs_block = d_obs_gpu.reshape(n_tr, N_POINTS)[:, :N_POINTS_USED]
        syn_block = d_syn_gpu.reshape(n_tr, N_POINTS)[:, :N_POINTS_USED]
        if NORMALIZE_TRACES:
            obs_block = obs_block / tr_rms_gpu[:, None]
            syn_block = syn_block / tr_rms_gpu[:, None]
        obs_flat_gpu[:] = obs_block.ravel()
        syn_flat_gpu[:] = syn_block.ravel()
        diff = obs_flat_gpu - syn_flat_gpu
        f_wave = float(cp.dot(diff, diff).get())
    else:
        f_wave = compute_waveform_misfit(d_obs_f, d_syn_f, trace_rms)
    reg = compute_regularization_terms(x)
    # Static GNSS prediction is tracked incrementally like d_syn
    d_static = None
    f_static = 0.0
    if static_gnss is not None:
        d_static = static_gnss_forward(x, static_gnss)
        f_static = compute_static_gnss_misfit(d_static, static_gnss)
        print(f"Static GNSS: {len(static_gnss.d_obs)} offsets, weight={STATIC_GNSS_WEIGHT} | "
              f"initial static={f_static:.6e} wave={f_wave:.6e}")
    f_curr = f_wave + f_static + reg['total']

    x_best = x.copy()
    f_best = f_curr
    history = [(0, 0, f_curr)]

    # Proposal step sizes (internal defaults; removed user-facing STEP_* settings)
    step_slip = 0.10       # fraction of slip span
    # Rake step: use a fraction of its span (hi-lo), not fixed degrees
    step_rake_frac = 10.0 / float(RAKE_BOUNDS[1] - RAKE_BOUNDS[0])  # ~0.02778 for 10° over 360° span
    step_rake = step_rake_frac * float(RAKE_BOUNDS[1] - RAKE_BOUNDS[0])  # absolute degrees used internally
    step_t1 = 0.20         # fraction of T1 span
    step_t2 = 0.20         # fraction of T2 span
    step_rup_vel = 0.10    # fraction of velocity span [V_RUP_MIN,V_RUP_MAX]

    # Optionally auto-calibrate initial T0 from a short warm-up (rank 0 only, then broadcast)
    if CALIBRATE_T0:
        if rank == 0:
            # Ensure CPU-side arrays for calibration (function operates on CPU)
            _fast_eval = None
            if FAST_T0_CALIBRATION and gpu_enabled and _fast is not None:
                _fast_eval = lambda k, pe: float(_fast.move(k, pe, contribs_gpu[k], d_syn_gpu)[0])
            elif FAST_T0_CALIBRATION and not gpu_enabled and _fastc is not None:
                _fast_eval = lambda k, pe: float(_fastc.move(k, pe, contribs[k], d_syn)[0])
            if _fast_eval is not None:
                contribs_for_cal = d_syn_for_cal = None
                print('[T0 calibrate] trial moves evaluated through the fast move path')
            elif gpu_enabled:
                contribs_for_cal = compute_per_subfault_contribs(x, G_matrix, Gss_f_list, Gds_f_list, subfault_distances)
                d_syn_for_cal = np.sum(contribs_for_cal, axis=0)
            else:
                contribs_for_cal = contribs
                d_syn_for_cal = d_syn
            T_cal = calibrate_initial_temperature(
                x, bounds, G_matrix, contribs_for_cal, d_syn_for_cal, f_curr,
                d_obs_f, trace_rms, rng, subfault_distances,
                warmup_moves=WARMUP_MOVES,
                step_slip=step_slip, step_rake=step_rake,
                step_t1=step_t1, step_t2=step_t2, step_rup_vel=step_rup_vel,
                target_uphill_accept=TARGET_UPHILL_ACCEPT,
                Gss_f_list=Gss_f_list, Gds_f_list=Gds_f_list,
                static_gnss=static_gnss, fast_eval=_fast_eval
            )
            print(f"Using calibrated T0={T_cal:.3e} (was {T0:.3e})")
        else:
            T_cal = None

        # Broadcast calibrated T0 to all ranks
        if USE_REPLICA_EXCHANGE and HAS_MPI:
            T_cal = comm.bcast(T_cal, root=0)
        T0_global = T_cal
    else:
        T0_global = T0

    # ========================================
    # Generate Temperature Ladder for Replica Exchange
    # ========================================
    if USE_REPLICA_EXCHANGE and size > 1:
        if TEMPERATURE_LADDER_MODE == 'geometric':
            # Geometric ladder: T_i = T0 * COOLING^i
            # Rank 0 gets highest temp, rank (size-1) gets lowest
            T = T0_global * (COOLING ** rank)
        elif TEMPERATURE_LADDER_MODE == 'exponential_spacing':
            # Exponential spacing in log-space between T0 and T_MIN
            if size == 1:
                T = T0_global
            else:
                log_T0 = np.log(T0_global)
                log_Tmin = np.log(T_MIN)
                log_T = log_T0 + (log_Tmin - log_T0) * rank / (size - 1)
                T = np.exp(log_T)
        else:
            T = T0_global

        if rank == 0:
            print(f"[MPI] Temperature ladder ({TEMPERATURE_LADDER_MODE}):")
            for r in range(size):
                if TEMPERATURE_LADDER_MODE == 'geometric':
                    T_r = T0_global * (COOLING ** r)
                else:
                    if size == 1:
                        T_r = T0_global
                    else:
                        log_T0 = np.log(T0_global)
                        log_Tmin = np.log(T_MIN)
                        log_T_r = log_T0 + (log_Tmin - log_T0) * r / (size - 1)
                        T_r = np.exp(log_T_r)
                print(f"  Rank {r}: T = {T_r:.3e}")
    else:
        # Single process or USE_REPLICA_EXCHANGE=False: use standard cooling schedule
        T = T0_global

    outer = 0
    total_moves = 0
    ladder_cooling_active = COOL_REPLICA_LADDER

    # Optional one-shot wavelet or spectral band summaries
    if USE_WAVELET_MISFIT:
        _print_wavelet_group_summary(FS, WAVELET_LEVEL)
    elif USE_SPECTRAL_GROUP_MISFIT and SPECTRAL_BAND_SUMMARY:
        # Trigger spectral summary generation inside spectral misfit on first call
        # by forcing a no-op preview with dummy arrays would be heavy; instead, rely on
        # the first compute_spectral_group_misfit invocation to print. No action here.
        pass

    # Proposal diagnostics for rupture velocity -> time conversion
    v_span_kmps = (V_RUP_MAX - V_RUP_MIN)
    sigma_v_kmps = step_rup_vel * v_span_kmps
    v_ref_mps = 1000.0 * (0.5 * (V_RUP_MIN + V_RUP_MAX))
    sigma_v_mps = 1000.0 * sigma_v_kmps
    med_dist_m = float(np.median(subfault_distances))
    sigma_t_s = med_dist_m / (v_ref_mps * v_ref_mps + 1e-30) * sigma_v_mps

    print(f"Starting SA: T0={T:.3e}, Tmin={T_MIN:.3e}, cooling={COOLING}, outer={MAX_OUTER}, inner/Temp={INNER_PER_TEMP}")
    print(f"  Rupture velocity proposal: σ_v ≈ {sigma_v_kmps:.3f} km/s ({step_rup_vel:.2f} of span {v_span_kmps:.2f} km/s)")
    print(f"  Approx σ_t at median dist {med_dist_m/1000.0:.1f} km around v≈{v_ref_mps/1000.0:.2f} km/s: σ_t ≈ {sigma_t_s:.3f} s")

    if FAST_CPU_NATIVE:
        if _batch is not None:
            x = np.ascontiguousarray(x, dtype=np.float64)
            _native = _FastNative.create(_batch, x, rng, lambda k: bounds[4 * k], _rake_bounds, subfault_distances, static_gnss)
            if _native is None and int(FAST_GPU_BATCH) <= 1:
                _batch = None
        else:
            print("[CPU] FAST_CPU_NATIVE needs FAST_GPU_MOVE with FAST_GPU_LAZY and the heat-bath acceptance; not used")
    while T > T_MIN and outer < MAX_OUTER:
        # Diagnostics counters for this temperature
        accepted_this_temp = 0
        uphill_prop = 0
        uphill_acc = 0
        downhill_prop = 0
        downhill_acc = 0
        if MOVE_STEP_MODE == 'asa':
            globals()['_ASA_TAU'] = ASA_TAU0 * (T / T0_global) ** ASA_TAU_POWER
            if outer % 50 == 0:
                print(f"  [asa] step scale tau={_ASA_TAU:.3e} at T={T:.3e}")
        # FAST_GPU_BATCH: the next proposals of the chain, made from the current state, in one set of launches
        _bi = 0
        if _native is not None:
            # FAST_CPU_NATIVE: the same chain; Python launches the kernels, reads the misfits and commits
            _native.begin(x, d_static, f_static, reg if REGULARIZE else None, f_curr, f_best, T, _ASA_TAU, rng)
            while _bi < INNER_PER_TEMP:
                _kb = min(_batch.K, INNER_PER_TEMP - _bi)
                _native.gen(_kb)
                _tot = _batch.launch(d_syn_gpu)
                _native.terms(_kb)                # GNSS and regularisation terms while the device works
                _tot.get(out=_native.vals)
                _m = _native.decide(_kb)
                if _m < 0:                        # proposal -_m - 1 was accepted
                    _m = -_m
                    _batch.commit(_m - 1, contribs_gpu[_native.c_sf[_m - 1]], d_syn_gpu)
                _bi += _m
            (d_static, f_static, _nreg, f_curr, f_best, _xb, accepted_this_temp,
             uphill_prop, uphill_acc, downhill_prop, downhill_acc) = _native.end(rng)
            if REGULARIZE:
                reg = _nreg
            if _xb is not None:
                x_best = _xb
            total_moves += INNER_PER_TEMP
            d_syn_f = d_syn_gpu
        while _batch is not None and _bi < INNER_PER_TEMP:
            _kb = min(_batch.K, INNER_PER_TEMP - _bi)
            _cands = []
            for _j in range(_kb):
                # Pick random subfault and parameter index (0..4)
                sf = rng.integers(0, N_SUBFAULTS)
                _whichs = list(_ALLOWED_WHICH) if MOVE_ALL_PARAMS else [_ALLOWED_WHICH[rng.integers(0, len(_ALLOWED_WHICH))]]
                base = 4 * sf
                # Current params for this subfault (rupture velocity stored)
                params_k = [x[base+0], x[base+1], x[base+2], x[base+3], x[4*N_SUBFAULTS + sf]]
                # Propose
                for which in _whichs:
                    if which == 0:
                        params_k[0] = propose_param(rng, params_k[0], bounds[base], step_slip)  # per-patch bounds: (0, 0) on fixed-zero planes/subfaults
                    elif which == 1:
                        params_k[1] = propose_param(rng, params_k[1], _rake_bounds(sf), step_rake, wrap=(_rake_bounds(sf)[1] - _rake_bounds(sf)[0] >= 360.0))
                    elif which == 2:
                        params_k[2] = propose_param(rng, params_k[2], T1_BOUNDS, step_t1)
                    elif which == 3:
                        params_k[3] = propose_param(rng, params_k[3], T2_BOUNDS, step_t2)
                    elif which == 4:
                        # Propose directly in rupture velocity space (m/s)
                        vmin = V_RUP_MIN * 1000.0
                        vmax = V_RUP_MAX * 1000.0
                        v_curr = max(float(params_k[4]), 1e-6)
                        v_prop = propose_param(rng, v_curr, (vmin, vmax), step_rup_vel)
                        params_k[4] = v_prop  # store velocity
                which = min(_whichs)  # 0 when slip changed (static GNSS update)

                # Convert stored velocity to rupture time for forward model
                dist = float(subfault_distances[sf])
                t_eval = dist / max(params_k[4], 1e-6)
                params_eval = (
                    params_k[0], params_k[1], *_rise_pair(params_k[0], params_k[2], params_k[3]), t_eval, params_k[4]
                )

                _u = rng.random()            # this proposal's acceptance draw, in the chain's order
                _cands.append((sf, base, params_eval, params_k, which, _u,
                               rng.bit_generator.state if _j + 1 < _kb else None))
            _tot = _batch.run(_cands, d_syn_gpu)
            _pre = []                        # CPU terms while the device works
            for _j in range(min(_batch_ncpu, _kb)):
                sf, base, params_eval, params_k, which, _u, _rst = _cands[_j]
                f_prop_wave = 0.0
                # Static GNSS: only slip (which=0) and rake (which=1) change the static prediction
                if static_gnss is not None and which <= 1:
                    d_static_prop = d_static + static_gnss_delta(sf, x[base+0], x[base+1], params_k[0], params_k[1], static_gnss)
                    f_prop_static = compute_static_gnss_misfit(d_static_prop, static_gnss)
                else:
                    d_static_prop = d_static
                    f_prop_static = f_static
                # Regularization on proposed x (apply params_k into a shallow copy)
                if REGULARIZE:
                    x_prop = x.copy()
                    x_prop[base+0] = params_k[0]
                    x_prop[base+1] = params_k[1]
                    x_prop[base+2] = params_k[2]
                    x_prop[base+3] = params_k[3]
                    x_prop[4*N_SUBFAULTS + sf] = params_k[4]
                    reg_prop = compute_regularization_terms(x_prop)
                    f_prop = float(f_prop_wave) + f_prop_static + reg_prop['total']
                else:
                    f_prop = float(f_prop_wave) + f_prop_static
                _pre.append((d_static_prop, f_prop_static, reg_prop if REGULARIZE else None))
            _vals = _tot.get()               # the one read of the batch
            for _j in range(_kb):
                sf, base, params_eval, params_k, which, _u, _rst = _cands[_j]
                total_moves += 1
                f_prop_wave = _vals[_j]
                if _j < len(_pre):
                    d_static_prop, f_prop_static, reg_prop = _pre[_j]
                    if REGULARIZE:
                        f_prop = float(f_prop_wave) + f_prop_static + reg_prop['total']
                    else:
                        f_prop = float(f_prop_wave) + f_prop_static
                else:
                    # Static GNSS: only slip (which=0) and rake (which=1) change the static prediction
                    if static_gnss is not None and which <= 1:
                        d_static_prop = d_static + static_gnss_delta(sf, x[base+0], x[base+1], params_k[0], params_k[1], static_gnss)
                        f_prop_static = compute_static_gnss_misfit(d_static_prop, static_gnss)
                    else:
                        d_static_prop = d_static
                        f_prop_static = f_static
                    # Regularization on proposed x (apply params_k into a shallow copy)
                    if REGULARIZE:
                        x_prop = x.copy()
                        x_prop[base+0] = params_k[0]
                        x_prop[base+1] = params_k[1]
                        x_prop[base+2] = params_k[2]
                        x_prop[base+3] = params_k[3]
                        x_prop[4*N_SUBFAULTS + sf] = params_k[4]
                        reg_prop = compute_regularization_terms(x_prop)
                        f_prop = float(f_prop_wave) + f_prop_static + reg_prop['total']
                    else:
                        f_prop = float(f_prop_wave) + f_prop_static
                dE = f_prop - f_curr

                # Acceptance
                accept = False
                if ACCEPTANCE_MODE == 'metropolis':
                    if dE <= 0:
                        accept = True
                    else:
                        accept = (rng.random() < math.exp(-dE / T))
                else:  # heatbath-like (logistic), compute stably
                    z = dE / max(T, 1e-300)
                    p = _logistic01(z)
                    accept = (_u < p)

                if dE > 0:
                    uphill_prop += 1
                else:
                    downhill_prop += 1

                if accept:
                    # Commit update
                    x[base+0] = params_k[0]
                    x[base+1] = params_k[1]
                    x[base+2] = params_k[2]
                    x[base+3] = params_k[3]
                    x[4*N_SUBFAULTS + sf] = params_k[4]
                    if gpu_enabled:
                        _batch.commit(_j, contribs_gpu[sf], d_syn_gpu)     # in place
                        d_syn_f = d_syn_gpu
                    else:
                        contribs[sf] = contrib_new
                        d_syn = d_syn_prop
                        d_syn_f = d_syn_prop_f
                    d_static = d_static_prop
                    f_static = f_prop_static
                    # Update current reg if enabled
                    if REGULARIZE:
                        reg = reg_prop
                    f_curr = f_prop
                    # Track best
                    if f_curr < f_best:
                        f_best = f_curr
                        x_best = x.copy()
                    # Count accepted moves for diagnostics
                    accepted_this_temp += 1
                    if dE > 0:
                        uphill_acc += 1
                    else:
                        downhill_acc += 1
                if accept:
                    # the later proposals of this batch were made for the old state: drop them and their draws
                    if _rst is not None:
                        rng.bit_generator.state = _rst
                    break
            _bi += _j + 1
        for inner in range(INNER_PER_TEMP if _batch is None else 0):
            total_moves += 1
            # Pick random subfault and parameter index (0..4)
            sf = rng.integers(0, N_SUBFAULTS)
            _whichs = list(_ALLOWED_WHICH) if MOVE_ALL_PARAMS else [_ALLOWED_WHICH[rng.integers(0, len(_ALLOWED_WHICH))]]
            base = 4 * sf
            # Current params for this subfault (rupture velocity stored)
            params_k = [x[base+0], x[base+1], x[base+2], x[base+3], x[4*N_SUBFAULTS + sf]]
            # Propose
            for which in _whichs:
                if which == 0:
                    params_k[0] = propose_param(rng, params_k[0], bounds[base], step_slip)  # per-patch bounds: (0, 0) on fixed-zero planes/subfaults
                elif which == 1:
                    params_k[1] = propose_param(rng, params_k[1], _rake_bounds(sf), step_rake, wrap=(_rake_bounds(sf)[1] - _rake_bounds(sf)[0] >= 360.0))
                elif which == 2:
                    params_k[2] = propose_param(rng, params_k[2], T1_BOUNDS, step_t1)
                elif which == 3:
                    params_k[3] = propose_param(rng, params_k[3], T2_BOUNDS, step_t2)
                elif which == 4:
                    # Propose directly in rupture velocity space (m/s)
                    vmin = V_RUP_MIN * 1000.0
                    vmax = V_RUP_MAX * 1000.0
                    v_curr = max(float(params_k[4]), 1e-6)
                    v_prop = propose_param(rng, v_curr, (vmin, vmax), step_rup_vel)
                    params_k[4] = v_prop  # store velocity
            which = min(_whichs)  # 0 when slip changed (static GNSS update)

            # Convert stored velocity to rupture time for forward model
            dist = float(subfault_distances[sf])
            t_eval = dist / max(params_k[4], 1e-6)
            params_eval = (
                params_k[0], params_k[1], *_rise_pair(params_k[0], params_k[2], params_k[3]), t_eval, params_k[4]
            )

            # Compute delta contribution for this subfault
            if gpu_enabled and _fast is not None:
                f_prop_wave, contrib_new_gpu, d_syn_prop_gpu = _fast.move(sf, params_eval, contribs_gpu[sf], d_syn_gpu)
            elif gpu_enabled:
                contrib_new_gpu = subfault_forward_contrib_from_fft_gpu(params_eval, Gss_f_list_gpu[sf], Gds_f_list_gpu[sf], cp)
                contrib_old_gpu = contribs_gpu[sf]
                delta_gpu = contrib_new_gpu - contrib_old_gpu
                d_syn_prop_gpu = d_syn_gpu + delta_gpu
                # Misfit on GPU when possible
                if USE_WAVELET_MISFIT and isinstance(WAVELET_TYPE, str) and WAVELET_TYPE.lower() in ("myw", "meyer-yamada", "meyer_yamada") and USE_GPU_MYW_ACCEL:
                    obs_block = d_obs_gpu.reshape(n_tr, N_POINTS)[:, :N_POINTS_USED]
                    syn_block = d_syn_prop_gpu.reshape(n_tr, N_POINTS)[:, :N_POINTS_USED]
                    if NORMALIZE_TRACES:
                        obs_block = obs_block / tr_rms_gpu[:, None]
                        syn_block = syn_block / tr_rms_gpu[:, None]
                    obs_flat_gpu[:] = obs_block.ravel()
                    syn_flat_gpu[:] = syn_block.ravel()
                    total = compute_myw_wavelet_misfit_gpu(
                        obs_flat_gpu, syn_flat_gpu, n_tr, N_POINTS_USED,
                        WAVELET_LEVEL, WAVELET_L1_WEIGHT, WAVELET_L2_WEIGHT,
                        WAVELET_HIGHFREQ_START, return_breakdown=False
                    )
                    f_prop_wave = float(total)
                elif USE_SPECTRAL_GROUP_MISFIT:
                    obs_block = d_obs_gpu.reshape(n_tr, N_POINTS)[:, :N_POINTS_USED]
                    syn_block = d_syn_prop_gpu.reshape(n_tr, N_POINTS)[:, :N_POINTS_USED]
                    if NORMALIZE_TRACES:
                        obs_block = obs_block / tr_rms_gpu[:, None]
                        syn_block = syn_block / tr_rms_gpu[:, None]
                    obs_flat_gpu[:] = obs_block.ravel()
                    syn_flat_gpu[:] = syn_block.ravel()
                    f_prop_wave = compute_spectral_group_misfit_gpu(
                        obs_flat_gpu, syn_flat_gpu, n_tr, N_POINTS_USED,
                        l1_weight=WAVELET_L1_WEIGHT, l2_weight=WAVELET_L2_WEIGHT,
                        band_normalize_low=WAVELET_BAND_NORMALIZE_LOW,
                        low_weight=WAVELET_LOW_GROUP_WEIGHT, high_weight=WAVELET_HIGH_GROUP_WEIGHT,
                        return_details=False, cp=cp
                    )
                elif USE_L1L2_CORR_TIME_MISFIT:
                    obs_block = d_obs_gpu.reshape(n_tr, N_POINTS)[:, :N_POINTS_USED]
                    syn_block = d_syn_prop_gpu.reshape(n_tr, N_POINTS)[:, :N_POINTS_USED]
                    if NORMALIZE_TRACES:
                        obs_block = obs_block / tr_rms_gpu[:, None]
                        syn_block = syn_block / tr_rms_gpu[:, None]
                    obs_flat_gpu[:] = obs_block.ravel()
                    syn_flat_gpu[:] = syn_block.ravel()
                    f_prop_wave = compute_time_combined_misfit_gpu(
                        obs_flat_gpu, syn_flat_gpu, n_tr, N_POINTS_USED,
                        l1_weight=WAVELET_L1_WEIGHT, l2_weight=WAVELET_L2_WEIGHT,
                        low_weight=WAVELET_LOW_GROUP_WEIGHT, high_weight=WAVELET_HIGH_GROUP_WEIGHT,
                        return_details=False, cp=cp
                    )
                elif (not USE_WAVELET_MISFIT) and (not USE_SPECTRAL_GROUP_MISFIT) and (not USE_L1L2_CORR_TIME_MISFIT):
                    obs_block = d_obs_gpu.reshape(n_tr, N_POINTS)[:, :N_POINTS_USED]
                    syn_block = d_syn_prop_gpu.reshape(n_tr, N_POINTS)[:, :N_POINTS_USED]
                    if NORMALIZE_TRACES:
                        obs_block = obs_block / tr_rms_gpu[:, None]
                        syn_block = syn_block / tr_rms_gpu[:, None]
                    obs_flat_gpu[:] = obs_block.ravel()
                    syn_flat_gpu[:] = syn_block.ravel()
                    diff = obs_flat_gpu - syn_flat_gpu
                    f_prop_wave = float(cp.dot(diff, diff).get())
                else:
                    # Fallback to CPU for misfit modes without GPU path
                    d_syn_prop = cp.asnumpy(d_syn_prop_gpu)
                    f_prop_wave = compute_waveform_misfit(d_obs_f, d_syn_prop, trace_rms)
            elif _fastc is not None:
                f_prop_wave, contrib_new, d_syn_prop = _fastc.move(sf, params_eval, contribs[sf], d_syn)
                d_syn_prop_f = d_syn_prop
            else:
                if Gss_f_list is not None and Gds_f_list is not None and Gss_f_list[sf] is not None:
                    contrib_new = subfault_forward_contrib_from_fft(params_eval, Gss_f_list[sf], Gds_f_list[sf])
                else:
                    G_ss_k = G_matrix[:, 2*sf].reshape((n_traces, N_POINTS))
                    G_ds_k = G_matrix[:, 2*sf + 1].reshape((n_traces, N_POINTS))
                    contrib_new = subfault_forward_contrib(sf, params_eval, G_ss_k, G_ds_k)
                contrib_old = contribs[sf]
                delta = contrib_new - contrib_old
                d_syn_prop = d_syn + delta
                d_syn_prop_f = apply_filter_if_needed(d_syn_prop)
                f_prop_wave = compute_waveform_misfit(d_obs_f, d_syn_prop_f, trace_rms)
            # Static GNSS: only slip (which=0) and rake (which=1) change the static prediction
            if static_gnss is not None and which <= 1:
                d_static_prop = d_static + static_gnss_delta(sf, x[base+0], x[base+1], params_k[0], params_k[1], static_gnss)
                f_prop_static = compute_static_gnss_misfit(d_static_prop, static_gnss)
            else:
                d_static_prop = d_static
                f_prop_static = f_static
            # Regularization on proposed x (apply params_k into a shallow copy)
            if REGULARIZE:
                x_prop = x.copy()
                x_prop[base+0] = params_k[0]
                x_prop[base+1] = params_k[1]
                x_prop[base+2] = params_k[2]
                x_prop[base+3] = params_k[3]
                x_prop[4*N_SUBFAULTS + sf] = params_k[4]
                reg_prop = compute_regularization_terms(x_prop)
                f_prop = float(f_prop_wave) + f_prop_static + reg_prop['total']
            else:
                f_prop = float(f_prop_wave) + f_prop_static
            dE = f_prop - f_curr

            # Acceptance
            accept = False
            if ACCEPTANCE_MODE == 'metropolis':
                if dE <= 0:
                    accept = True
                else:
                    accept = (rng.random() < math.exp(-dE / T))
            else:  # heatbath-like (logistic), compute stably
                z = dE / max(T, 1e-300)
                p = _logistic01(z)
                accept = (rng.random() < p)

            if dE > 0:
                uphill_prop += 1
            else:
                downhill_prop += 1

            if accept:
                # Commit update
                x[base+0] = params_k[0]
                x[base+1] = params_k[1]
                x[base+2] = params_k[2]
                x[base+3] = params_k[3]
                x[4*N_SUBFAULTS + sf] = params_k[4]
                if gpu_enabled:
                    if _fast is not None and contrib_new_gpu is None:
                        _fast.commit(contribs_gpu[sf], d_syn_gpu)     # in place
                    else:
                        contribs_gpu[sf] = contrib_new_gpu
                        d_syn_gpu = d_syn_prop_gpu
                    d_syn_f = d_syn_gpu
                else:
                    contribs[sf] = contrib_new
                    d_syn = d_syn_prop
                    d_syn_f = d_syn_prop_f
                d_static = d_static_prop
                f_static = f_prop_static
                # Update current reg if enabled
                if REGULARIZE:
                    reg = reg_prop
                f_curr = f_prop
                # Track best
                if f_curr < f_best:
                    f_best = f_curr
                    x_best = x.copy()
                # Count accepted moves for diagnostics
                accepted_this_temp += 1
                if dE > 0:
                    uphill_acc += 1
                else:
                    downhill_acc += 1
            # else reject, keep current

        outer += 1
        history.append((outer, total_moves, f_curr))
        acc_rate = accepted_this_temp / float(INNER_PER_TEMP)
        rank_tag = f"[rank {rank:02d}] "
        if SHOW_ACCEPTANCE_BREAKDOWN:
            up_rate = (uphill_acc / uphill_prop) if uphill_prop > 0 else 0.0
            down_rate = (downhill_acc / downhill_prop) if downhill_prop > 0 else 0.0
            print(
                f"{rank_tag}Temp step {outer:4d}: T={T:.4e} | misfit={f_curr:.6e} | best={f_best:.6e} | "
                f"accept_rate={acc_rate:.3f} | uphill: {uphill_acc}/{uphill_prop} ({up_rate:.3f}) | "
                f"downhill: {downhill_acc}/{downhill_prop} ({down_rate:.3f})"
            )
        else:
            print(f"{rank_tag}Temp step {outer:4d}: T={T:.4e} | misfit={f_curr:.6e} | best={f_best:.6e} | accept_rate={acc_rate:.3f}")

        # Detailed diagnostics: waveform breakdown and regularization components
        try:
            if gpu_enabled and _fast is not None:
                # the same breakdown on the device (obs_flat_gpu holds the normalised observations)
                syn_flat_gpu[:] = (d_syn_gpu.reshape(n_tr, N_POINTS) / tr_rms_gpu[:, None]).ravel()
                f_wave_curr, det = compute_time_combined_misfit_gpu(
                    obs_flat_gpu, syn_flat_gpu, n_tr, N_POINTS_USED,
                    l1_weight=WAVELET_L1_WEIGHT, l2_weight=WAVELET_L2_WEIGHT,
                    low_weight=WAVELET_LOW_GROUP_WEIGHT, high_weight=WAVELET_HIGH_GROUP_WEIGHT,
                    return_details=True, cp=cp)
            elif gpu_enabled:
                f_wave_curr, det = compute_waveform_misfit(d_obs_f, cp.asnumpy(d_syn_f), trace_rms, return_details=True)
            else:
                f_wave_curr, det = compute_waveform_misfit(d_obs_f, d_syn_f, trace_rms, return_details=True)
            # Weighted contributions
            # All misfit modes now return 'l1l2_sum' and 'corr_sum' for consistency
            if USE_WAVELET_MISFIT or USE_SPECTRAL_GROUP_MISFIT or USE_L1L2_CORR_TIME_MISFIT:
                l1l2_c = det.get('l1l2_sum', 0.0) * det.get('W_low', 0.0)
                corr_c = det.get('corr_sum', 0.0) * det.get('W_high', 0.0)
                band_str = f"L1L2={l1l2_c:.3e} Corr={corr_c:.3e} Amp={det.get('amp_sum', 0.0) * det.get('W_amp', 0.0):.3e}"
            else:
                low_c = det.get('low_sum', 0.0) * det.get('W_low', 0.0)
                high_c = det.get('high_sum', 0.0) * det.get('W_high', 0.0)
                band_str = f"low={low_c:.3e} high={high_c:.3e}"
            if static_gnss is not None:
                vr = static_gnss_variance_reduction(d_static, static_gnss)
                band_str += f" | static={f_static:.3e} (VR={100.0 * vr:.1f}%)"

            if REGULARIZE:
                reg_now = compute_regularization_terms(x)
                slip_c = reg_now['slip']
                rup_c = reg_now['rup']
                mom_c = reg_now['moment']
                # Ratios to waveform misfit (avoid div by zero)
                denom = f_wave_curr if f_wave_curr != 0 else 1.0
                print(
                    f"  {rank_tag}components: wave={f_wave_curr:.6e} | {band_str} | "
                    f"reg(slip={slip_c:.3e}, rup={rup_c:.3e}, moment={mom_c:.3e}) | "
                    f"ratios s/w={slip_c/denom:.3f} r/w={rup_c/denom:.3f} m/w={mom_c/denom:.3f}"
                )
            else:
                print(f"  {rank_tag}components: wave={f_wave_curr:.6e} | {band_str}")
        except Exception:
            # Keep logging robust; skip breakdown errors
            pass

        # Checkpointing: save the globally best model once per cadence (rank 0 only)
        if CHECKPOINT_EVERY_SWEEPS and outer % int(max(1, CHECKPOINT_EVERY_SWEEPS)) == 0:
            try:
                if USE_REPLICA_EXCHANGE and HAS_MPI and size > 1:
                    # Gather all f_best and pick global best
                    f_list = comm.allgather(f_best)
                    best_rank = int(np.argmin(f_list))
                    x_list = comm.gather(x_best, root=0)
                    if rank == 0:
                        x_global_best = x_list[best_rank]
                        base = CHECKPOINT_BASENAME
                        fname_ckpt = f"{base}_global_ckpt_{outer:04d}.txt"
                        save_model_to_file(x_global_best, fault_geom, strike, dip, fname_ckpt, subfault_distances)
                else:
                    # Single-rank case
                    base = CHECKPOINT_BASENAME
                    fname_ckpt = f"{base}_ckpt_{outer:04d}.txt"
                    save_model_to_file(x_best, fault_geom, strike, dip, fname_ckpt, subfault_distances)
            except Exception as _e:
                print(f"WARNING: checkpoint save failed at step {outer}: {_e}")

        # ========================================
        # Replica Exchange: Attempt swaps between adjacent temperature replicas
        # ========================================
        if USE_REPLICA_EXCHANGE and HAS_MPI and size > 1 and outer % EXCHANGE_INTERVAL == 0:
            # Decide which pairs to attempt swaps: even or odd pairs
            # Even pairs: (0,1), (2,3), (4,5), ...
            # Odd pairs:  (1,2), (3,4), (5,6), ...
            if EXCHANGE_EVEN_ODD:
                # Alternate: even outer steps try even pairs, odd steps try odd pairs
                offset = outer % 2
            else:
                # Always try even pairs
                offset = 0

            # Determine if this rank participates in a swap
            partner = -1
            if rank % 2 == offset:
                # This rank is the lower index of a pair
                if rank + 1 < size:
                    partner = rank + 1
            elif rank % 2 == (1 - offset):
                # This rank is the higher index of a pair
                if rank - 1 >= 0:
                    partner = rank - 1

            if partner >= 0:
                # Swap proposal between rank and partner
                # Metropolis criterion: P(swap) = min(1, exp((β_i - β_j)(E_j - E_i)))
                # where β = 1/T, lower rank has higher T (lower β)

                beta_i = 1.0 / T
                # Get partner's temperature using simple send/recv (lower rank sends first)
                if rank < partner:
                    comm.send(T, dest=partner, tag=10)
                    T_partner = comm.recv(source=partner, tag=10)
                else:
                    T_partner = comm.recv(source=partner, tag=10)
                    comm.send(T, dest=partner, tag=10)
                beta_j = 1.0 / T_partner

                # Exchange current energies (lower rank sends first)
                E_i = f_curr
                if rank < partner:
                    comm.send(E_i, dest=partner, tag=11)
                    E_j = comm.recv(source=partner, tag=11)
                else:
                    E_j = comm.recv(source=partner, tag=11)
                    comm.send(E_i, dest=partner, tag=11)

                # Compute swap acceptance probability
                delta_beta = beta_j - beta_i
                delta_E = E_j - E_i

                # Swap criterion: exp(Δβ * ΔE)
                log_prob_swap = delta_beta * delta_E

                # Both ranks must agree on swap outcome (use rank of lower index to decide)
                if rank < partner:
                    # Lower rank decides
                    accept_swap = (log_prob_swap >= 0.0) or (rng.uniform(0, 1) < math.exp(log_prob_swap))
                    # Send decision to partner
                    comm.send(accept_swap, dest=partner, tag=12)
                else:
                    # Higher rank receives decision
                    accept_swap = comm.recv(source=partner, tag=12)

                # Log exchange attempt (only from lower rank to avoid duplicates)
                if rank < partner:
                    if accept_swap:
                        print(f"[MPI] Replica exchange: rank {rank} ↔ {partner} ACCEPTED (T={T:.3e}↔{T_partner:.3e}, ΔE={E_j-E_i:.3e}, prob={min(1.0, math.exp(log_prob_swap)):.3f})")
                    else:
                        print(f"[MPI] Replica exchange: rank {rank} ↔ {partner} REJECTED (T={T:.3e}↔{T_partner:.3e}, ΔE={E_j-E_i:.3e}, prob={min(1.0, math.exp(log_prob_swap)):.3f})")

                if accept_swap:
                    # Exchange states using simple send/recv (lower rank sends first)
                    if rank < partner:
                        comm.send(x.copy(), dest=partner, tag=13)
                        x_recv = comm.recv(source=partner, tag=13)
                        comm.send(x_best.copy(), dest=partner, tag=14)
                        x_best_recv = comm.recv(source=partner, tag=14)
                        comm.send(f_curr, dest=partner, tag=15)
                        f_curr = comm.recv(source=partner, tag=15)
                        comm.send(f_best, dest=partner, tag=16)
                        f_best = comm.recv(source=partner, tag=16)
                    else:
                        x_recv = comm.recv(source=partner, tag=13)
                        comm.send(x.copy(), dest=partner, tag=13)
                        x_best_recv = comm.recv(source=partner, tag=14)
                        comm.send(x_best.copy(), dest=partner, tag=14)
                        f_curr = comm.recv(source=partner, tag=15)
                        comm.send(f_curr, dest=partner, tag=15)
                        f_best = comm.recv(source=partner, tag=16)
                        comm.send(f_best, dest=partner, tag=16)

                    x[:] = x_recv
                    x_best[:] = x_best_recv

                    # Update synthetic waveform and contributions after swap
                    if gpu_enabled:
                        # Recompute all contributions for new state
                        contribs_gpu = []
                        for k in range(N_SUBFAULTS):
                            # Convert stored rupture velocity to rupture time, as everywhere else
                            t_k = float(subfault_distances[k]) / max(x[4*N_SUBFAULTS + k], 1e-6)
                            params_k = (
                                x[4*k + 0], x[4*k + 1], *_rise_pair(x[4*k + 0], x[4*k + 2], x[4*k + 3]), t_k, x[4*N_SUBFAULTS + k]
                            )
                            ck = (_fast.contrib(k, params_k) if Gss_f_list_gpu is None else
                                  subfault_forward_contrib_from_fft_gpu(params_k, Gss_f_list_gpu[k], Gds_f_list_gpu[k], cp))
                            contribs_gpu.append(ck)
                        d_syn_gpu = cp.sum(cp.stack(contribs_gpu, axis=0), axis=0, dtype=cp.float64)
                        if _fast is not None:
                            contribs_gpu = [cp.ascontiguousarray(c, dtype=_fast.rt).reshape(-1) for c in contribs_gpu]
                            if _batch is not None:
                                contribs_gpu = _batch.adopt(contribs_gpu)
                            d_syn_gpu = cp.array(d_syn_gpu, dtype=_fast.rt, order='C').reshape(-1)
                        d_syn_f = d_syn_gpu
                    else:
                        contribs = compute_per_subfault_contribs(x, G_matrix, Gss_f_list, Gds_f_list, subfault_distances)
                        d_syn = np.sum(contribs, axis=0)
                    if static_gnss is not None:
                        d_static = static_gnss_forward(x, static_gnss)
                        f_static = compute_static_gnss_misfit(d_static, static_gnss)

            # Barrier to ensure all ranks finish exchanges before proceeding
            comm.Barrier()

        # Temperature update:
        # In replica exchange: optionally keep ladder fixed for most of run, then enable cooling late
        # Other ranks stay at ladder temperature to preserve exchange spacing
        # In standard SA: single temperature cools each step
        ladder_cooling_now = ladder_cooling_active
        if USE_REPLICA_EXCHANGE and size > 1:
            # Check if we should enable cooling mid-run
            if not ladder_cooling_active:
                trigger = False
                if COOL_REPLICA_LADDER_AFTER_STEP is not None and outer >= COOL_REPLICA_LADDER_AFTER_STEP:
                    trigger = True
                elif COOL_REPLICA_LADDER_AFTER_FRAC is not None:
                    trigger_step = int(MAX_OUTER * COOL_REPLICA_LADDER_AFTER_FRAC)
                    if outer >= trigger_step:
                        trigger = True
                if trigger:
                    ladder_cooling_active = True
                    ladder_cooling_now = True
                    if rank == 0:
                        print(f"[MPI] Enabling ladder cooling at outer {outer} (COOL_REPLICA_LADDER_AFTER_*)")

            if ladder_cooling_now and rank == 0:
                T *= COOLING
        else:
            T *= COOLING

    # ========================================
    # Final Model Collection and Best Model Selection
    # ========================================

    # Save rank-specific final model
    try:
        if USE_REPLICA_EXCHANGE and HAS_MPI and size > 1:
            fname_rank = f"{CHECKPOINT_BASENAME}_rank{rank:02d}.txt"
            save_model_to_file(x_best, fault_geom, strike, dip, fname_rank, subfault_distances)
            if rank == 0:
                print(f"Rank {rank}: Saved final best model to {fname_rank} (E={f_best:.6e})")
        else:
            fname_final = f"{CHECKPOINT_BASENAME}.txt"
            save_model_to_file(x_best, fault_geom, strike, dip, fname_final, subfault_distances)
            print(f"Saved final best model to {fname_final}")
            if static_gnss is not None:
                save_static_gnss_fit(x_best, static_gnss, f"{CHECKPOINT_BASENAME}_static_gnss_fit.txt")
    except Exception as _e:
        print(f"WARNING: failed to save final model: {_e}")

    # Gather all best energies to rank 0 and identify global best
    if USE_REPLICA_EXCHANGE and HAS_MPI and size > 1:
        all_f_best = comm.gather(f_best, root=0)
        all_x_best = comm.gather(x_best.copy(), root=0)

        if rank == 0:
            # Find globally best model
            idx_global_best = int(np.argmin(all_f_best))
            x_global_best = all_x_best[idx_global_best]
            f_global_best = all_f_best[idx_global_best]

            print(f"\n[MPI] Global best model found at rank {idx_global_best}: E = {f_global_best:.6e}")

            # Save global best model
            try:
                fname_global = f"{CHECKPOINT_BASENAME}_best.txt"
                save_model_to_file(x_global_best, fault_geom, strike, dip, fname_global, subfault_distances)
                print(f"Saved global best model to {fname_global}")
                if static_gnss is not None:
                    save_static_gnss_fit(x_global_best, static_gnss, f"{CHECKPOINT_BASENAME}_best_static_gnss_fit.txt")
            except Exception as _e:
                print(f"WARNING: failed to save global best model: {_e}")

            # Print per-rank summary
            print("\nPer-rank best energies:")
            for r in range(size):
                print(f"  Rank {r}: E = {all_f_best[r]:.6e}")

    return SAResult(x_best=x_best, f_best=f_best, history=history)


# -------------
# IO helpers
# -------------

def get_fault_params(fault_file):
    params = {}
    try:
        with open(fault_file, 'r') as f:
            for line in f:
                if line.startswith('# strike_deg:'):
                    params['strike'] = float(line.split(':')[1].strip())
                if line.startswith('# dip_deg:'):
                    params['dip'] = float(line.split(':')[1].strip())
                if 'strike' in params and 'dip' in params:
                    return params
    except Exception:
        pass
    return None


def save_model_to_file(params_flat, fault_geom, strike, dip, output_filename, subfault_distances=None):
    try:
        slip_params = params_flat[0:N_SUBFAULTS * 4].reshape((N_SUBFAULTS, 4))
        rupture_velocities = params_flat[N_SUBFAULTS * 4:]
        slips_m = slip_params[:, 0]
        rakes = slip_params[:, 1]
        t1s = np.array([_rise_pair(sl, a, b)[0] for sl, a, b in zip(slip_params[:, 0], slip_params[:, 2], slip_params[:, 3])])
        t2s = np.array([_rise_pair(sl, a, b)[1] for sl, a, b in zip(slip_params[:, 0], slip_params[:, 2], slip_params[:, 3])])
        slips_cm = slips_m * 100.0
        with open(output_filename, 'w') as f:
            f.write("# Inverted Finite-Fault Model (SA Heat-bath)\n")
            f.write(f"# Generated by sa_inversion_heatbath.py\n")
            f.write("#\n")
            f.write(
                "#     Lat.       Lon.            depth(km)   slip(cm)          rake     strike            dip    rupture_initial_time(s)  rise_time_starting(s)  rise_time_ending(s)\n"
            )
            for k in range(N_SUBFAULTS):
                lat = fault_geom[k, 1] if fault_geom is not None else 0.0
                lon = fault_geom[k, 0] if fault_geom is not None else 0.0
                depth = fault_geom[k, 2] if fault_geom is not None else 0.0
                dist_k = float(subfault_distances[k]) if subfault_distances is not None else 1.0
                rup_time = dist_k / max(rupture_velocities[k], 1e-6)
                f.write(
                    f"{lat:10.5f} {lon:13.5f} {depth:15.5f} "
                    f"{slips_cm[k]:10.5f} {_wrap180(rakes[k]):13.5f} "
                    f"{(_PATCH_STRIKE[k] if _PATCH_STRIKE is not None else strike):13.5f} {(_PATCH_DIP[k] if _PATCH_DIP is not None else dip):13.5f} "
                    f"{rup_time:13.5f} {t1s[k]:13.5f} {t2s[k]:13.5f}\n"
                )
        print(f"Saved {output_filename}")
    except Exception as e:
        print(f"Failed to save model {output_filename}: {e}")


# -------------
# Regularization helpers
# -------------

# Cached/inferred grid shape for smoothness regularization
_reg_grid_shape = None  # (nrows, ncols) or None for 1D chain
_slip_smooth0 = None     # baseline mean smoothness (slip)
_rup_smooth0 = None      # baseline mean smoothness (rupture time/velocity)

def _infer_grid_shape_from_geom(fault_geom):
    """Infer (nrows, ncols) from fault geometry by grouping unique depths.
    If inference fails, return None.
    """
    try:
        # Prefer explicit grid config (GRID_NY rows, GRID_NX cols)
        if GRID_NX and GRID_NY and (GRID_NX * GRID_NY == N_SUBFAULTS):
            return (int(GRID_NY), int(GRID_NX))
        if fault_geom is None or len(fault_geom) != N_SUBFAULTS:
            return None
        depths = np.asarray(fault_geom[:, 2], dtype=float)
        # Round depth to mitigate tiny numeric differences
        uniq = np.unique(np.round(depths, 3))
        nrows = int(len(uniq))
        if nrows <= 0:
            return None
        if N_SUBFAULTS % nrows != 0:
            return None
        ncols = int(N_SUBFAULTS // nrows)
        if ncols <= 0:
            return None
        return (nrows, ncols)
    except Exception:
        return None


def _smoothness_penalty_graph(vec, penalize_type='slip'):
    """Neighbour-graph version (multi-plane): first-order differences over the pairs of NEIGHBOURS_FILE; slip adds
    the missing grid neighbours as zero-slip neighbours (same boundary condition as the padded grid); rupture velocity
    adds the second-order differences along the grid lines when SECOND_ORDER_RUPTURE_SMOOTHING. Returns (sum_sq, num)."""
    v = np.asarray(vec, dtype=float)
    g = _GRAPH
    d = v[g['i']] - v[g['j']]
    sum_sq = float(np.dot(d, d))
    num = int(d.size)
    if penalize_type == 'slip':
        sum_sq += float(np.sum(g['missing'] * v * v))
        num += int(g['missing'].sum())
    elif 'SECOND_ORDER_RUPTURE_SMOOTHING' in globals() and SECOND_ORDER_RUPTURE_SMOOTHING and g['ta'].size:
        dd = v[g['ta']] - 2.0 * v[g['tb']] + v[g['tc']]
        sum_sq += float(np.dot(dd, dd))
        num += int(dd.size)
    return sum_sq, num


def _smoothness_penalty(vec, grid_shape, penalize_type='slip'):
    """Compute smoothness penalty with appropriate boundary conditions.

    Args:
        vec: parameter vector (slips or rupture velocities)
        grid_shape: (nrows, ncols) or None for 1D
        penalize_type: 'slip' (zero-padding) or 'rup' (no padding, interior only)

    For slip (penalize_type='slip'):
    - Pad grid with zeros on all sides (boundary condition: zero slip at edges)
    - Edge subfaults penalized for deviating from zero through padded neighbors

    For rupture velocity (penalize_type='rup'):
    - No padding; compute differences only between interior neighbors on velocity field
    - Optional second-order differences can be added for stricter smoothness

    Returns (sum_sq, num_diffs).
    """
    if _GRAPH is not None:
        return _smoothness_penalty_graph(vec, penalize_type)
    v = np.asarray(vec, dtype=float)
    if grid_shape is None:
        # 1D chain: differences between consecutive elements
        if v.size <= 1:
            return 0.0, 0
        diff = np.diff(v)
        return float(np.sum(diff * diff)), int(len(diff))

    nrows, ncols = grid_shape
    if nrows * ncols != v.size or nrows <= 0 or ncols <= 0:
        # Fallback to 1D if mismatch
        if v.size <= 1:
            return 0.0, 0
        diff = np.diff(v)
        return float(np.sum(diff * diff)), int(len(diff))

    mat = v.reshape((nrows, ncols))

    if penalize_type == 'slip':
        # Pad with zeros on all sides (boundary condition: zero slip at edges)
        padded = np.pad(mat, pad_width=1, mode='constant', constant_values=0.0)

        sum_sq = 0.0
        num = 0

        # Horizontal differences (between adjacent columns in padded grid)
        d_h = padded[:, 1:] - padded[:, :-1]
        sum_sq += float(np.sum(d_h * d_h))
        num += int(d_h.size)  # (nrows+2) * (ncols+1)

        # Vertical differences (between adjacent rows in padded grid)
        d_v = padded[1:, :] - padded[:-1, :]
        sum_sq += float(np.sum(d_v * d_v))
        num += int(d_v.size)  # (nrows+1) * (ncols+2)

        return sum_sq, num
    else:
        # For rupture time: no padding. First-order (gradient) smoothness, optionally plus second-order.
        sum_sq = 0.0
        num = 0

        # First-order horizontal differences
        if ncols > 1:
            d_h = mat[:, 1:] - mat[:, :-1]
            sum_sq += float(np.sum(d_h * d_h))
            num += int(d_h.size)

        # First-order vertical differences
        if nrows > 1:
            d_v = mat[1:, :] - mat[:-1, :]
            sum_sq += float(np.sum(d_v * d_v))
            num += int(d_v.size)

        # Optional second-order (curvature) smoothness for stricter enforcement
        if 'SECOND_ORDER_RUPTURE_SMOOTHING' in globals() and SECOND_ORDER_RUPTURE_SMOOTHING:
            # Horizontal second differences
            if ncols > 2:
                dd_h = mat[:, :-2] - 2.0 * mat[:, 1:-1] + mat[:, 2:]
                sum_sq += float(np.sum(dd_h * dd_h))
                num += int(dd_h.size)
            # Vertical second differences
            if nrows > 2:
                dd_v = mat[:-2, :] - 2.0 * mat[1:-1, :] + mat[2:, :]
                sum_sq += float(np.sum(dd_v * dd_v))
                num += int(dd_v.size)

        return sum_sq, num

def _compute_moment_from_slip(slips_m):
    """Compute scalar seismic moment M0 = mu * area * sum(slip) if geometry is provided.
    Returns (M0, area_m2). If area not defined, returns (None, None).
    """
    if SUBFAULT_LENGTH_KM is None or SUBFAULT_WIDTH_KM is None:
        return None, None
    try:
        area_m2 = float(SUBFAULT_LENGTH_KM) * 1e3 * float(SUBFAULT_WIDTH_KM) * 1e3
        if _MU_AREA is not None:
            return float(np.dot(_MU_AREA, np.asarray(slips_m, dtype=np.float64))), area_m2
        M0 = float(RIGIDITY_PA) * area_m2 * float(np.sum(slips_m))
        return M0, area_m2
    except Exception:
        return None, None


def compute_regularization_terms(x):
    """Compute regularization terms for current parameter vector x.
    Returns dict with keys: slip, rup, moment, total.
    Normalization:
            - If NORMALIZE_PENALTIES: divide slip and rup smoothness by number of differences
                and normalize by the baseline smoothness of the initial model (dimensionless)
      - Moment term: if MOMENT_TARGET provided, use ((M0 - MOMENT_TARGET)/MOMENT_TARGET)^2
                     else 0.
    """
    if not REGULARIZE:
        return {'slip': 0.0, 'rup': 0.0, 'moment': 0.0, 'total': 0.0}

    slips = x[0:4 * N_SUBFAULTS:4]
    rups = x[4 * N_SUBFAULTS:4 * N_SUBFAULTS + N_SUBFAULTS]

    # Smoothness-based penalties when NORMALIZE_PENALTIES=True (and normalized by number of diffs)
    # Magnitude-based L2 penalties when NORMALIZE_PENALTIES=False
    global _reg_grid_shape
    if NORMALIZE_PENALTIES:
        s_sum, s_num = _smoothness_penalty(slips, _reg_grid_shape, penalize_type='slip')
        r_sum, r_num = _smoothness_penalty(rups, _reg_grid_shape, penalize_type='rup')
        slip_mean = (s_sum / float(max(1, s_num))) if s_num > 0 else 0.0
        rup_mean = (r_sum / float(max(1, r_num))) if r_num > 0 else 0.0
        # Normalize by initial-model smoothness baselines if available
        slip_ref = _slip_smooth0 if _slip_smooth0 is not None else 1.0
        rup_ref = _rup_smooth0 if _rup_smooth0 is not None else 1.0
        slip_term = slip_mean / float(max(SMOOTH_BASELINE_EPS, slip_ref))
        rup_term = rup_mean / float(max(SMOOTH_BASELINE_EPS, rup_ref))
    else:
        slip_term = float(np.sum(slips * slips))
        rup_term = float(np.sum(rups * rups))

    slip_pen = LAMBDA_SLIP * slip_term
    rup_pen = LAMBDA_RUP * rup_term

    # Moment constraint
    moment_pen = 0.0
    if USE_MOMENT_CONSTRAINT and MOMENT_TARGET is not None:
        M0, _ = _compute_moment_from_slip(slips)
        if M0 is not None and MOMENT_TARGET not in (0, 0.0):
            rel = (M0 - float(MOMENT_TARGET)) / float(MOMENT_TARGET)
            moment_pen = LAMBDA_MOMENT * float(rel * rel)

    total = slip_pen + rup_pen + moment_pen
    return {'slip': slip_pen, 'rup': rup_pen, 'moment': moment_pen, 'total': total}


# -------------
# Static GNSS helpers
# -------------

@dataclass
class StaticGNSS:
    names: list          # station name per observation row
    comps: list          # 'E' | 'N' | 'U' per observation row
    lons: np.ndarray     # (n_obs,) station longitude per row (bookkeeping only)
    lats: np.ndarray     # (n_obs,) station latitude per row (bookkeeping only)
    d_obs: np.ndarray    # (n_obs,) observed offsets (m)
    sigma: np.ndarray    # (n_obs,) 1-sigma uncertainties (m)
    G_ss: np.ndarray     # (n_obs, N_SUBFAULTS) offsets for 1 m of strike-slip (rake 0)
    G_ds: np.ndarray     # (n_obs, N_SUBFAULTS) offsets for 1 m of dip-slip (rake 90)
    w: np.ndarray        # (n_obs,) 1/sigma^2
    norm: float          # sum(w * d_obs^2), the weighted misfit of the zero-slip model


def load_static_gnss(data_file, gf_file):
    """Load coseismic GNSS offsets and their static Green's functions.

    data_file: whitespace text, '#' comments, one station per line:
        name  lon  lat  dE  dN  dU  sE  sN  sU      (offsets and 1-sigma in m)
    gf_file: .npy of shape (3*n_stations, 2*N_SUBFAULTS). Rows follow the station order of
        data_file with components [E, N, U]; columns follow the waveform G (2k = strike-slip,
        2k+1 = dip-slip for subfault k), for 1 m of slip. Compute them with the same 1D
        velocity model and subfault geometry as the waveform Green's functions.
    """
    names, coords, offsets, sigmas = [], [], [], []
    with open(data_file, 'r') as f:
        for line in f:
            line = line.split('#', 1)[0].strip()
            if not line:
                continue
            cols = line.split()
            if len(cols) != 9:
                raise ValueError(f"{data_file}: expected 9 columns (name lon lat dE dN dU sE sN sU), got: {line}")
            names.append(cols[0])
            coords.append([float(v) for v in cols[1:3]])
            offsets.append([float(v) for v in cols[3:6]])
            sigmas.append([float(v) for v in cols[6:9]])
    n_sta = len(names)
    if n_sta == 0:
        raise ValueError(f"{data_file}: no stations found")
    G = np.load(gf_file)
    if G.shape != (3 * n_sta, 2 * N_SUBFAULTS):
        raise ValueError(f"{gf_file}: shape {G.shape}, expected {(3 * n_sta, 2 * N_SUBFAULTS)} for {n_sta} stations")

    keep = np.ones(3 * n_sta, dtype=bool)
    if not STATIC_GNSS_USE_VERTICAL:
        keep[2::3] = False
    coords = np.repeat(np.asarray(coords, dtype=np.float64), 3, axis=0)[keep]
    d_obs = np.asarray(offsets, dtype=np.float64).reshape(-1)[keep]
    sigma = np.maximum(np.asarray(sigmas, dtype=np.float64).reshape(-1)[keep], STATIC_GNSS_MIN_SIGMA)
    w = 1.0 / (sigma * sigma)
    norm = float(np.sum(w * d_obs * d_obs))
    if norm <= 0.0:
        raise ValueError(f"{data_file}: all offsets are zero")
    rows = np.flatnonzero(keep)
    return StaticGNSS(
        names=[names[i // 3] for i in rows],
        comps=['ENU'[i % 3] for i in rows],
        lons=coords[:, 0],
        lats=coords[:, 1],
        d_obs=d_obs,
        sigma=sigma,
        G_ss=np.ascontiguousarray(G[keep, 0::2], dtype=np.float64),
        G_ds=np.ascontiguousarray(G[keep, 1::2], dtype=np.float64),
        w=w,
        norm=norm,
    )


def static_gnss_forward(x, sg):
    """Predicted offsets (n_obs,) for parameter vector x, with the same rake mixing as the waveforms."""
    slips = x[0:4 * N_SUBFAULTS:4]
    rakes = np.deg2rad(x[1:4 * N_SUBFAULTS:4])
    return sg.G_ss @ (slips * np.cos(rakes)) + sg.G_ds @ (slips * np.sin(rakes))


def static_gnss_delta(sf, slip_old, rake_old, slip_new, rake_new, sg):
    """Change in predicted offsets when subfault sf goes from (slip_old, rake_old) to (slip_new, rake_new)."""
    r_old = math.radians(rake_old)
    r_new = math.radians(rake_new)
    d_ss = slip_new * math.cos(r_new) - slip_old * math.cos(r_old)
    d_ds = slip_new * math.sin(r_new) - slip_old * math.sin(r_old)
    return d_ss * sg.G_ss[:, sf] + d_ds * sg.G_ds[:, sf]


def static_gnss_variance_reduction(d_syn_static, sg):
    """Weighted variance reduction 1 - sum(w r^2)/sum(w d^2); 1 = perfect fit, 0 = zero-slip model."""
    r = sg.d_obs - d_syn_static
    return 1.0 - float(np.sum(sg.w * r * r)) / sg.norm


def compute_static_gnss_misfit(d_syn_static, sg):
    """Static misfit, scaled so the zero-slip model scores STATIC_GNSS_WEIGHT."""
    return STATIC_GNSS_WEIGHT * (1.0 - static_gnss_variance_reduction(d_syn_static, sg))


def save_static_gnss_fit(x, sg, output_filename):
    try:
        d_syn = static_gnss_forward(x, sg)
        vr = static_gnss_variance_reduction(d_syn, sg)
        with open(output_filename, 'w') as f:
            f.write("# Static GNSS fit (offsets in m)\n")
            f.write(f"# weighted variance reduction: {100.0 * vr:.2f}%\n")
            f.write("#  station comp        lon       lat          obs          syn        sigma\n")
            for i in range(len(sg.d_obs)):
                f.write(
                    f"{sg.names[i]:>10s} {sg.comps[i]:>4s} {sg.lons[i]:10.5f} {sg.lats[i]:9.5f} "
                    f"{sg.d_obs[i]:12.5f} {d_syn[i]:12.5f} {sg.sigma[i]:12.5f}\n"
                )
        print(f"Saved {output_filename}")
    except Exception as e:
        print(f"Failed to save static GNSS fit {output_filename}: {e}")


# -------------
# Main
# -------------

_MU_AREA = None


def _apply_station_selection(G, d, rank=0):
    """Drop the stations listed in EXCLUDED_STATIONS_FILE from G (rows) and d_obs; shrink N_STATIONS."""
    global N_STATIONS
    if not (os.path.exists(EXCLUDED_STATIONS_FILE) and os.path.exists(STATION_ORDER_FILE)):
        return G, d
    import json
    with open(STATION_ORDER_FILE) as fh:
        order = json.load(fh)['station_order']
    with open(EXCLUDED_STATIONS_FILE) as fh:
        excl = {ln.strip() for ln in fh if ln.strip()}
    if len(order) != N_STATIONS:
        raise SystemExit(f'{STATION_ORDER_FILE}: {len(order)} stations but N_STATIONS = {N_STATIONS}')
    if G.shape[0] != N_STATIONS * N_COMPONENTS * N_POINTS or d.shape[0] != G.shape[0]:
        raise SystemExit(f'G rows {G.shape[0]} / d_obs {d.shape[0]} do not match {N_STATIONS}x{N_COMPONENTS}x{N_POINTS}')
    keep = [i for i, name in enumerate(order) if name not in excl]
    unknown = sorted(excl - set(order))
    if unknown and rank == 0:
        print(f'WARNING: excluded stations not in {STATION_ORDER_FILE}: {unknown}')
    if len(keep) == len(order):
        return G, d
    rows = np.concatenate([np.arange(i * N_COMPONENTS * N_POINTS, (i + 1) * N_COMPONENTS * N_POINTS) for i in keep])
    G = np.ascontiguousarray(G[rows])
    d = np.ascontiguousarray(d[rows])
    N_STATIONS = len(keep)
    if rank == 0:
        print(f'Station selection: {len(keep)} of {len(order)} stations kept; excluded '
              f'{sorted(excl & set(order))}')
        print(f'  kept: {[order[i] for i in keep]}')
    return G, d


def _load_mu_area(rank=0):
    global _MU_AREA
    if os.path.exists(MU_AREA_FILE):
        mu_area = np.load(MU_AREA_FILE).astype(np.float64).reshape(-1)
        if mu_area.size != N_SUBFAULTS:
            raise SystemExit(f'{MU_AREA_FILE}: {mu_area.size} values, expected {N_SUBFAULTS}')
        _MU_AREA = mu_area
        if rank == 0 and SUBFAULT_LENGTH_KM and SUBFAULT_WIDTH_KM:
            print(f'Moment constraint uses per-patch mu*area from {MU_AREA_FILE} '
                  f'(mu {mu_area.min() / (SUBFAULT_LENGTH_KM * SUBFAULT_WIDTH_KM * 1e6):.3g}-'
                  f'{mu_area.max() / (SUBFAULT_LENGTH_KM * SUBFAULT_WIDTH_KM * 1e6):.3g} Pa)')


def main():
    # Get MPI rank for conditional output
    rank = 0
    if USE_REPLICA_EXCHANGE and HAS_MPI:
        try:
            comm = MPI.COMM_WORLD
            rank = comm.Get_rank()
        except Exception:
            pass

    # Only rank 0 prints startup info
    if rank == 0:
        if USE_REPLICA_EXCHANGE and HAS_MPI:
            print("\n[MPI] Starting Replica Exchange Parallel Tempering SA")
        else:
            print("\nStarting Standard Simulated Annealing")

    # Load inputs (all ranks load independently)
    if rank == 0:
        print("Loading Green's function matrix...")
    G_matrix = np.load(GREEN_FUNCTIONS_FILE)
    if rank == 0:
        print("Loading observed data...")
    d_obs = np.loadtxt(OBSERVED_VELOCITY_FILE)
    if rank == 0:
        print("Loading subfault distances...")
    subfault_distances = np.loadtxt(SUBFAULT_DISTANCES_FILE, skiprows=2)
    if subfault_distances.ndim > 1:
        subfault_distances = subfault_distances.flatten()
    if subfault_distances.size != N_SUBFAULTS:
        raise SystemExit(f'{SUBFAULT_DISTANCES_FILE}: {subfault_distances.size} distances, expected {N_SUBFAULTS}')
    G_matrix, d_obs = _apply_station_selection(G_matrix, d_obs, rank)
    _load_mu_area(rank)
    if rank == 0:
        planes = sorted(set(_PATCH_PLANE))
        print('Fault planes: ' + ', '.join(f'{p}: {sum(1 for q in _PATCH_PLANE if q == p)} patches, rake bounds '
              f'{_rake_bounds(_PATCH_PLANE.index(p))}' + (' (slip fixed 0)' if p in PLANES_FIXED_ZERO else '') for p in planes)
              + (f'; smoothing graph {len(_GRAPH["i"])} pairs, {int(_GRAPH["missing"].sum())} zero-padding terms, {len(_GRAPH["ta"])} triplets'
                 if _GRAPH is not None else '; rectangular-grid smoothing')
              + f'; distances {SUBFAULT_DISTANCES_FILE}')
    static_gnss = None
    if USE_STATIC_GNSS:
        if rank == 0:
            print("Loading static GNSS offsets and Green's functions...")
        static_gnss = load_static_gnss(STATIC_GNSS_DATA_FILE, STATIC_GNSS_GF_FILE)
        if rank == 0:
            print(f"  {len(set(static_gnss.names))} stations, {len(static_gnss.d_obs)} offsets "
                  f"(vertical {'used' if STATIC_GNSS_USE_VERTICAL else 'dropped'})")

    # Pre-filter Green's functions and observed data if USE_FILTER=True
    # This enables GPU acceleration with filtered waveforms
    if USE_FILTER:
        G_matrix = prefilter_green_functions(G_matrix)
        # Also filter observed data once
        sos = _design_filter()
        n_traces = N_STATIONS * N_COMPONENTS
        d_obs_filt = np.zeros_like(d_obs)
        for i in range(n_traces):
            s = i * N_POINTS
            e = (i + 1) * N_POINTS
            d_obs_filt[s:e] = sosfiltfilt(sos, d_obs[s:e])
        d_obs = d_obs_filt
        if rank == 0:
            print("Green's functions and observed data pre-filtered.")
        if USE_GPU_FORWARD:
            if rank == 0:
                print("GPU acceleration enabled with pre-filtered data.")

    # Optional geometry for saving
    fault_geom = None
    strike = 0.0
    dip = 0.0
    try:
        fault_geom = np.loadtxt(FAULT_GEOMETRY_FILE, skiprows=14, usecols=(1, 2, 3))
        params = get_fault_params(FAULT_GEOMETRY_FILE)
        if params:
            strike = params['strike']
            dip = params['dip']
    except Exception as e:
        if rank == 0:
            print(f"WARNING: could not load {FAULT_GEOMETRY_FILE}: {e}")

    # Run SA (replica exchange if enabled, standard otherwise)
    result = run_sa(G_matrix, d_obs, subfault_distances, fault_geom=fault_geom, strike=strike, dip=dip,
                    static_gnss=static_gnss)

    if rank == 0:
        print("\n--- SA Complete ---")
        print(f"Best SSR from rank 0: {result.f_best:.6e}")


if __name__ == '__main__':
    main()


