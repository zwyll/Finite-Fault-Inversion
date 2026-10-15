# Finite-Fault-Inversion

Simulated annealing for prescribed finite-fault sources, with CPU and CuPy GPU
forward calculations. The original entry point is
`sa_inversion_heatbath_GPU_MPI_v2.py`.

## Reciprocal velocity kernels

`run_reciprocity_inversion.py` adapts the existing annealer to finite-ramp,
time-step-weighted reciprocal velocity kernels. It reads a JSON case file
instead of changing the legacy script's embedded case settings. The adapter
is intended for linear wave propagation. An inversion result does not itself
validate the propagation model or demonstrate a unique source solution.

The adapter preserves cached per-subfault updates and the existing heat-bath
annealing proposals. It supplies consistent CPU/GPU convolution, exact
interval-mean source rates, filtering after convolution, patch-dependent
moment normalization, and explicit case initialization/regularization.
The new runner uses independent chains and **does not enable replica exchange**.
Do not enable the legacy replica-exchange path through this runner.

### Requirements and launch

Python 3, NumPy, and SciPy are required. GPU execution also requires a CuPy
build compatible with the installed CUDA runtime and GPU. MPI is not required
for independent chains. The original script's MPI mode still requires mpi4py.

```bash
OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 python run_reciprocity_inversion.py \
  --config /path/to/case.json --output /path/to/new-chain-0 --chain-id 0
```

`--config` and `--output` are required. `--chain-id` defaults to `0`; it changes
the random seed and initialization. GPU execution is the default and requires
a working device. Use `--cpu` explicitly for CPU execution. The output
directory must not exist; the runner refuses to replace completed results.
Use different output directories and GPU assignments for concurrent chains.
All input paths in the JSON file resolve relative to the JSON file's directory.

### Kernel and source conventions

The matrix must be a float NumPy `.npy` array of shape
`(n_stations * n_components * n_points, 2 * n_patches)`. Rows are ordered by
station, then component, then time; time varies fastest. Columns are interleaved:
`2*p` is rake-zero strike slip; `2*p+1` is rake-90-degree dip slip. Rake mixtures
use `cos(rake)` and `sin(rake)` with angles in degrees.

The response is for a cumulative-slip ramp lasting exactly one output sample.
The matrix must already include that sample interval, the source-patch rigidity
and area, and division by reciprocal-force amplitude. It multiplies
**interval-mean slip rates in m/s**, not cumulative slip or unweighted slip
increments. Do not multiply by the time step a second time.

For slip `S`, rise durations `T1,T2`, and onset `tr`, the adapter integrates the
asymmetric cosine source analytically over each output interval:

```math
R_k = \frac{S}{\Delta t}
\left[C((k+1)\Delta t-t_r)-C(k\Delta t-t_r)\right].
```

Here `C` is a unit cumulative history. This conserves slip and preserves
fractional-sample rupture onsets. Linear FFT convolution is zero-padded to at
least `2*n_points-1`; there is no circular shift or wraparound. The parameters
optimized per patch are slip, rake, T1, T2, and rupture velocity. Onset is the
specified hypocentral distance divided by rupture velocity. A zero-distance
patch has onset zero; it does not have an independently adjustable delay.

The adapter applies zero-phase Butterworth filtering **after** convolution.
Filtering each subfault contribution after convolution and then summing is
equivalent, by linearity, to filtering the complete prediction. Prefiltering
finite kernel records has different endpoint behavior and is not used.

Observed velocities are supplied already processed. They must have compatible
SI units, time zero, sampling, station/component order and bandwidth. No station
lag, gain, polarity, baseline, or observation filter is fitted by this runner.
`synthetic_highpass_hz` may reproduce a high-pass already present in the
observations; it does not silently high-pass the observations again. Set it to
JSON `null` when no synthetic high-pass is appropriate.

### Case JSON

This illustrates the validated Izmir layout. Scientific priors and bounds are
explicit case choices, not general defaults. Kernel and observed data files
are not distributed with this repository.

```json
{
  "schema": 1,
  "kernel_matrix": "kernels/velocity_ENU_interval_rate_dt.npy",
  "kernel_metadata": "reference/kernel-metadata.json",
  "observations": "inputs/observed_velocity_ENU_1hz.npy",
  "valid_mask": "inputs/observed_valid.npy",
  "initial_model": "inputs/initial_parameters.npy",
  "distances": "inputs/distances_m.npy",
  "mu_area": "inputs/mu_area.npy",
  "geometry": "inputs/fault_geometry.npy",
  "n_patches": 160,
  "n_stations": 6,
  "n_components": 3,
  "n_points": 6667,
  "dt_s": 0.015,
  "fit_end_s": 75.0,
  "normalize_traces": true,
  "unnormalized_velocity_unit": "m/s",
  "grid_nx": 16,
  "grid_ny": 10,
  "strike_deg": 93.0,
  "dip_deg": 53.0,
  "station_order": ["TK3513", "TK3514", "TK3518", "TK3520", "TK3522", "TK3526"],
  "component_order": ["E", "N", "U"],
  "source_ramp_s": 0.015,
  "dt_in_kernel": true,
  "synthetic_highpass_hz": 0.1,
  "synthetic_highpass_order": 2,
  "lowpass_hz": 1.0,
  "lowpass_order": 4,
  "bounds": {
    "slip_m": [0.0, 8.0],
    "rake_deg": [-180.0, 180.0],
    "t1_s": [0.1, 5.0],
    "t2_s": [0.1, 5.0],
    "rupture_velocity_kmps": [1.25, 3.75]
  },
  "regularization": {
    "slip_weight": 0.05,
    "rupture_weight": 0.05,
    "moment_weight": 0.1,
    "moment_target_nm": 3.6722493048e19,
    "slip_scale_m": 2.0,
    "rupture_velocity_scale_mps": 1000.0
  },
  "annealing": {
    "outer": 120,
    "inner": 1600,
    "cooling": 0.95,
    "warmup": 120,
    "checkpoint_every": 5,
    "seed": 20261015
  }
}
```

All fields shown are required except `schema` (currently informational),
`normalize_traces` (default `true`), `unnormalized_velocity_unit` (default
`"m/s"`), `misfit` (default `"time"`), `wavelet` (optional settings for
`misfit="wavelet"`), and
`synthetic_highpass_hz` (omission also disables the high-pass). Frequencies are
in Hz and must be between zero and Nyquist; orders are positive integers. Rise
duration bounds must be positive; slip and rupture velocity must be nonnegative
and positive, respectively. The current source-ramp adapter requires
`source_ramp_s == dt_s` and `dt_in_kernel == true`. The regular fault grid must
contain exactly `n_patches` entries, with along-strike position varying fastest.
The currently supported initialization and component normalization assume
three components per station and one planar fault with common strike/dip.

Input arrays:

- Observations: `(n_stations*3, n_points)`, velocity in m/s. Valid mask: same
  shape, boolean. Every sample from zero through `fit_end_s` must be valid;
  missing tails outside this window may be zero-filled but are not fitted.
- Initial parameters: length `5*n_patches`. First `4*n_patches` entries are
  interleaved slip [m], rake [degrees], T1 [s], T2 [s]; the final `n_patches`
  entries are rupture velocities [m/s]. The initialization is clipped to bounds.
- Distances: length `n_patches`, metres from the specified hypocenter.
- `mu_area`: length `n_patches`, shear modulus [Pa] times patch area [m²].
  Moment is `sum(mu_area * slip)`, in N·m, rather than one universal rigidity.
- Geometry: `(n_patches,3)`, longitude [degrees], latitude [degrees], depth [km].
- Kernel metadata JSON: must provide `station_order`, `trace_order_export`,
  and `output_dt_s` matching the configuration. Keep the full provenance and
  checksum manifest from kernel assembly alongside it.

The fitting window includes the sample at `fit_end_s`, starting at zero.
`normalize_traces` must be a JSON boolean. Its default `true` uses the largest
component RMS at each station, evaluated only within this window, and applies
the same factor to all three components. This retains vertical/horizontal
amplitude ratios within each station while changing relative station weights.
`false` disables all data-dependent station/component normalization: stronger
absolute motions carry more weight in the amplitude residual terms.

With normalization off, `unnormalized_velocity_unit` selects `"m/s"` (default)
or `"cm/s"` for evaluating amplitude residuals. It is a fixed unit conversion,
identical for every station, not RMS or peak normalization. The `"cm/s"` option
requires `normalize_traces=false`; combining it with normalization is rejected.
All input/kernel/forward/saved waveform arrays remain in SI units (m/s).

For the default `misfit="time"`, each trace's waveform objective is `0.5*mean(abs(e)) +
0.5*mean(e**2) + 0.1*(1-correlation)`, summed over all traces. Here `e` is
the residual divided by the station RMS when normalization is on, or the
physical residual expressed in the selected velocity unit when it is off.
On SI arrays the L1/L2 coefficients are 0.5/0.5 for unnormalized m/s and
50/5000 for unnormalized cm/s. CPU, GPU, temperature calibration and final
saved-objective verification use the same settings. Correlation is unweighted
by amplitude and is unchanged by this common unit conversion.

Units matter when combining L1, squared L2, correlation and source priors:
turning off normalization in m/s without checking the term magnitudes can
make the amplitude terms negligible. Choose and document the velocity unit
and prior weights together. Objectives with different normalization/units
are not directly comparable; compare predictions using common physical
waveform metrics. Spectral-group misfit is not enabled by this adapter.

### Optional wavelet objective

Set `"misfit": "wavelet"` to use the Meyer–Yamada transform on the same
fitting window. NumPy and CuPy use the same Fortran-style FFT coefficient
construction; PyWavelets is not required. Example:

```json
{
  "misfit": "wavelet",
  "normalize_traces": false,
  "unnormalized_velocity_unit": "cm/s",
  "wavelet": {
    "level": 9,
    "frequency_min_hz": 0.1,
    "frequency_max_hz": 1.0,
    "correlation_start_hz": null
  }
}
```

This is an addition to the complete case configuration above. Optional fields:

- `level`: integer, default 9, from 1 through `log2(nfft)-2`, where `nfft` is
  the next power of two at least as large as the fitted sample count. Invalid
  levels are rejected, not silently truncated. Higher levels add higher
  frequency coefficient bands in this particular transform.
- `frequency_min_hz`: positive, default `synthetic_highpass_hz`, or 0.1 Hz if
  that filter is absent. `frequency_max_hz`: default `lowpass_hz`. Require
  `0 < min < max <= Nyquist`.
- `correlation_start_hz`: default `null`, meaning amplitude residuals at every
  selected scale. A finite value strictly inside the frequency interval selects
  correlation instead of amplitude for bands whose geometric center is at or
  above that frequency. Both groups must contain a selected band.

Each amplitude band contributes `0.5*mean(abs(e)) + 0.5*mean(e**2)` per trace,
where `e` is the coefficient residual in the same normalized or physical units
as the time objective. Correlation bands contribute `1-correlation` per trace,
with penalty 1 when either coefficient vector has standard deviation no larger
than `1e-8`. Sum over traces, then average over bands **within each group**.
The total waveform objective is amplitude-group mean plus 0.1 times the
correlation-group mean (zero if no correlation bands). There is no per-band
RMS or peak normalization. Thus amplitude-only mode penalizes wrong amplitudes
at every selected scale; the hybrid mode does not constrain amplitude in its
correlation bands. Station normalization still follows `normalize_traces`.

The input fitting window is zero-padded to `nfft`, with periodic FFT extension;
no extra taper is applied. Window-edge effects remain a limitation. Band B0
contains only Fourier bins 1 and 2, not DC. For B1 and higher, let
`k=2**(band_index+1)` and `df=fs/nfft`; frequency support is
`[k*df/3, 4*k*df/3]`. Selection uses overlap with the requested interval,
not a brick-wall cutoff. At 0.015 s sampling and 5001 fitted samples,
0.1–1 Hz selects B3–B7, with overlapping supports approximately
0.0434–0.1736, 0.0868–0.3472, 0.1736–0.6944, 0.3472–1.3889, and
0.6944–2.7778 Hz. The existing input/forward filters still apply.
With `correlation_start_hz=0.5`, B3–B5 use amplitude and B6–B7 correlation.

Actual band supports, groups, reduction, normalization and units are recorded
in `started.json` and `completed.json`. The adapter hooks avoid two problems
in the standalone legacy wavelet path: DWT-style frequency labels do not map
to its Fortran-style FFT bands, and its GPU expression counts invalid
correlation traces twice. Standalone legacy behavior is otherwise unchanged.
The final best-model objective is independently recomputed using NumPy.
Compare runs using common physical waveform metrics, not different objectives'
raw values; retaining prior weights does not guarantee identical prior strength
relative to a changed waveform objective.

Regularization uses squared neighboring slip differences (zero-padded fault
edges), squared neighboring rupture-velocity differences, and squared relative
deviation from the specified scalar moment. Slip and velocity terms use fixed
physical scales shared by all chains. The displayed example weights are
preliminary choices, not a resolution or uncertainty study.

Chain 0 starts from the supplied initial model. Chain 1 perturbs it. Chains 2
and higher start near uniform slip at the target moment with rakes around
−90 degrees, rise durations 0.8–2.5 s and rupture velocities 1.5–3 km/s, before
clipping to configured bounds. These alternative starts are designed for the
Izmir normal-fault case; adapt this initialization for other mechanisms.
The base seed plus chain ID makes each run reproducible.

### Outputs and validation

Each new output directory receives `started.json` (configuration, seed,
software hashes, device, job identity and objective settings), periodic `model_ckpt_*.txt`, the
legacy final `model.txt`, `best_parameters.npy`, `history.npy`, and
`best_velocity_ENU.npy`. The final velocity is recomputed from the saved best
parameters. `completed.json` is written only after that waveform is finite and
its CPU objective agrees with the annealer's stored best objective. It records
waveform/regularization contributions, scalar moment and elapsed time. A
checkpoint is a saved model, not a complete resumable random-generator/cache
state. A run that reaches its iteration budget is not automatically converged.

Before a new dataset, verify source integration, units, axes, ordering, source
normalization, filtering, and CPU/GPU forward agreement against a known direct
simulation. The Izmir local validation reconstructs a complete 160-patch direct
Hercules source with a maximum velocity relative L2 error of about 0.028% at
1 Hz. That is a forward consistency test, not validation of an inverted source
against independent observations. Investigation data, local validation helpers
and Horizon submission scripts remain outside this public source repository.
