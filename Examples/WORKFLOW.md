# Generic workflow: low-frequency finite-fault inversion → broadband (high-frequency) source models

> Written at the end of the 2024 Hualien study. Script paths below are those of that workspace (`hercules_gf/`,
> `inversion/`, `inversion/broadband/`, …); in this repository they are `Examples/Hualien2024/hercules_gf/`,
> `Examples/Hualien2024/inversion/`, `Examples/Hualien2024/broadband/`, `Examples/Hualien2024/aftershocks/`,
> `Examples/Hualien2024/backprojection/`. See `Examples/Hualien2024/README.md`. The inversion itself is run with the
> engine at the root of the repository and a `run_config.json`; no event-specific copy of the engine is needed.

This document distils the Hualien 2024 (Mw 7.4) work into a procedure that does not depend on the region or the event.
Every step names the generic rule first and the Hualien value only as an example. Script names refer to this repository
(`hercules_gf/`, `inversion/`, `inversion/broadband/`, `inversion/aftershocks/`, `inversion/backprojection/`); the inversion
engine itself is the upstream `Finite-Fault-Inversion/sa_inversion_heatbath_GPU_MPI_v2.py`.

The idea in one paragraph: a kinematic slip model is inverted in the band where a 3-D velocity model is deterministic
(here 0.05–0.25 Hz), using 3-D reciprocity Green's functions from the same simulator that will later run the broadband
case. The inverted model is then refined to a fine grid of point sources whose low-frequency radiation is provably the
same as the inverted model's (checked through the same kernels), and whose high-frequency radiation is set by a small
number of physical rules (k⁻² slip roughness, Liu slip-rate pulse, rise-time scaling, sub-source spacing). The rules are
calibrated with a handful of forward simulations against the data in the bands above the inversion band, and the source
is separated from path/site effects with aftershock point-source runs and a data-derived apparent HF source time function.

---

## Part A — Low-frequency inversion

### A1. Simulation domain and velocity model (`hercules_gf/`)
* Box: all stations and the whole fault at least one CPML thickness plus a margin from every lateral face; the fault
  must not sit in the PML. Hualien: 240 × 150 × 97.5 km, origin at the SW corner, UTM frame.
* **CPML: 10 layers of the largest boundary element = one wavelength at fmax** (Hualien: 10 × 469 m at 1 Hz; 5 layers gave
  growing late motion). The same 10 layers held at 2 and 4 Hz because the element halves with fmax. Always run
  `broadband/check_late_motion.py` on a new frequency/mesh (growth of the last 10 s vs the previous 10 s; growing receivers
  = PML problem). `cpml_partition_weight 3.5` balances the PML ranks; the ocean (acoustic) ranks remain under-loaded.
  The CPML thickness scales as 1/fmax: with 0.5 Hz kernels (A3) it doubles (Hualien 4.7 km at 1 Hz → 9.4 km), so keep
  stations and fault about 10 km or more from the lateral faces (Ridgecrest used an 8 km station margin with 1 Hz kernels).
* Velocity model: 3-D tomography + DEM + ocean (acoustic) on the solver's node grid; Vs floor (400 m/s here) and the lack
  of site layers are the main known limitation above 1 Hz (vertical excess, see D1). Q: Hercules uses `qs.in/qp.in` in the
  material directory if present, else Qs = 0.1 Vs, Qp = 2 Qs; the profile-table Q is ignored for 3-D models.
* Station selection (`select_stations.py`): three components present, inside the box, ≥ margin from faces, not in water.

### A2. Fault parameterisation
* Plane(s) from the reference solution (USGS/GCMT), patches of size ≈ the shortest inversion wavelength / 2 or larger
  (Hualien: 15 × 15 patches of 7 km for 0.25 Hz; S wavelength at 3.5 km/s = 14 km). Patch centres are the kernel receivers.
* Hypocentre cell from the catalogue; check it against near-field P/S onsets before inverting (Hualien: a 3 s timing
  offset between data and kernels was found this way and fixed by re-aligning the data).

### A3. Reciprocity Green's functions (`make_reciprocity_cases.py`, `assemble_gf.py`)
* One force run per station and solver direction (3 per station, 84 stations → 252 runs), F0 = 1e12 N at the free surface,
  **ramp-step force (one output interval long)**; receivers = patch centres with strain output. The kernel for a unit slip on
  a patch is `(μA/F0) Σ v_ij ε_ij`, i.e. the response to a slip *ramp*; any slip history sampled at the output interval is
  reproduced exactly as a sum of shifted kernels (no deconvolution). Mesh generated once, imported by every case.
* Validation: one direct SRFH run (1 m slip on one patch, receivers = stations) must match the reciprocal reconstruction to
  ~1 % (Hualien: 0.7 %; the Izmir pipeline check: ≤ 0.3 % in velocity).
* Output: `green_functions_matrix_<fmax>.npy` (rows station × component × time, columns 2n strike-slip / 2n+1 dip-slip),
  `mu_area.npy` (ρVs² at the patch × area, for the moment constraint), station manifest.
* Cost scales with the number of stations, not patches: refining the fault grid later is free. Extra receiver points
  (aftershock hypocentres, D1) can be added to the same runs at no cost — do it from the start.
* **Kernel fmax = 2 × the top of the inversion band** (0.5 Hz for 0.05–0.25 Hz, i.e. 20 points per wavelength at 0.25 Hz;
  added 2026-11-12 after Ridgecrest). Hualien and Ridgecrest used 1 Hz kernels although the inversion never uses anything
  above 0.25 Hz (A5.1). At Ridgecrest the 1 Hz kernels (175 runs, 5.7 h on 128 nodes ≈ 730 node-hours) were the largest
  single compute item: more than both 4 Hz forward runs together (≈ 490) and about 20 × both 2 Hz runs (≈ 35). At 0.5 Hz
  the mesh has about 6 × fewer elements (6.3 × per octave measured at Ridgecrest, 1 → 2 Hz) and twice the time step, so
  roughly 1/10 of the cost (estimate, not run); the 1 Hz import cases were already communication-bound on 128 nodes, so run the
  0.5 Hz cases on fewer nodes (untested). The CPML doubles in thickness (A1).
  What 1 Hz kernels buy: local predictions to 1 Hz in seconds. Ridgecrest used them for the 0.05–0.5 Hz band tests (rejected
  for both events), the rise-time diagnosis and a fit prediction of the new rise rule before the 2 Hz run, aftershock
  point-source path tests, and a check of the random sub-source draw. With 0.5 Hz kernels each of these becomes a forward
  run (Part C; Ridgecrest 2 Hz ≈ 35 node-hours for both events). Above 0.5 Hz the 1 Hz kernels matched the 2 Hz run in
  amplitude but not in phase (zero-lag cc 0.12–0.21 at 0.5–1 Hz). Choose 1 Hz only if an inversion above 0.25 Hz or many
  local source comparisons at 0.5–1 Hz are planned.

### A4. Data (`process_tsmip.py`)
* Counts → acceleration (response constant) → pre-event mean removed → velocity → pre-event trend removed → anti-aliased
  resampling onto the kernel time axis with t = 0 at the catalogue origin. **No filtering here**; the inversion applies one
  zero-phase Butterworth band-pass (SOS form) identically to data and kernels (the transfer-function form is unstable at a
  0.05 Hz corner).
* Exclusion list from QC (truncated or gapped records, implausible amplitudes); keep a provenance file. Hualien: 74 of 84.
* Alignment check: cross-correlate the reference-model forward prediction with the data in the LF band (`forward_check.py`).
  A common shift means an origin-time/clock problem, not a source property.

### A5. Inversion (engine `sa_inversion_heatbath_GPU_MPI_v2.py` with a `run_config.json`)
Parameters per patch: slip, rake, rupture time (via rupture velocity), rise T1, fall T2. Simulated annealing (heat bath),
Laplacian smoothing of slip and rupture velocity, moment constraint with `mu_area`, per-station RMS normalisation.
Settings that mattered, in order of importance:
1. **Band**: 0.05–0.25 Hz for an M7+ event with 7 km patches. Inverting to 1 Hz with point patches fits noise and produces
   incoherent rise times; the HF belongs to the generator (Part B).
2. **Static GNSS term** (`gnss/`, Okada GFs with a 3-D-to-half-space correction factor, weight ≈ 150): fixes the moment and
   the asperity location that waveforms alone leave free.
3. **Amplitude-aware misfit** (`AMP_MISFIT_WEIGHT`, 3 sub-bands, log RMS ratio per station): plain L2 with imperfect phase
   returns synthetics whose amplitude equals the correlation (median 0.54 here). The amplitude term restores ~0.9 of the
   observed amplitude at no cost in phase fit. Without it every later HF calibration starts from a 2× LF deficit.
4. **Patch smear** (`PATCH_SMEAR_KM` = patch size): each patch's STF is multiplied by sinc(f·L/v_rup) so the point-patch
   kernel represents a patch over which the rupture propagates; without it the inversion "buys" the smear with long rise
   times and the fine-grid model later disagrees with the coarse one (cc 0.92 → 0.96).
5. **Seed ensemble** (8 seeds) for the final configuration: patch-wise spread = the only uncertainty estimate available.
Checks before trusting a model: zero-slip misfit vs final misfit, moment, GNSS fit, VR and cc per station, map of rise times
(coherent?), and the forward check of the reference model in the same band.

Deliverable of Part A: `fault_model.txt` + `<model>.txt` (per patch lat lon depth slip rake strike dip t_rup T1 T2 M0) and the
kernel library. Hualien: `inversion/runs_v2/run16_smear/d_smear7/`.

---

## Part B — Generating the high-frequency source (`broadband/gen_rupture.py`)

Input: the coarse inverted model. Output: Hercules SRFH point-source files (coords/strike/dip/rake/slip/area/slipfunction/
source.in) on a fine grid, plus a figure and a json of the settings. Every rule below preserves the coarse model exactly at
the patch scale, so the LF fit is inherited, not re-fitted.

### B1. Fine grid and slip
* Sub-source spacing **dx ≤ v_rup / (2 fmax)** (Hualien: 0.5 km for 2 Hz, 0.25 km for 4 Hz). Coarser spacing radiates spurious
  energy above v_rup/(2 dx) that looks like a "good fit" (the 1 km grid gave 2.0× at 1–2 Hz; 0.5 km → 0.7×). Two seeds at the
  converged spacing agree within a few per cent; finer spacing changes nothing.
* Slip = bilinear interpolation of the inverted slip + a k⁻² random field above the corner k = 1/(2 × patch size), spectrally
  matched at the crossover, clipped ≥ 0, then **each patch rescaled to its inverted mean slip** (moment and LF slip exact).
* Rake: inverted patch rake kept exactly where slip > `--rake-keep-slip` (0.1 m); smoothing it elsewhere. Smoothing the
  asperity rake changes the strike-slip/dip-slip split and breaks LF consistency (cc 0.87 vs 0.93).

### B2. Rupture time
Interpolated rupture-time field + slip-correlated advance (0.5 s per σ of slip) + k⁻² perturbation (0.4 s), patch means
restored, causality floor at the local S velocity. The intra-patch propagation (up to 3 s across a 7 km patch) is the
residual LF inconsistency and is physical.

### B3. Slip-rate function and rise time
* Liu et al. (2006) pulse. Its HF level scales as M0/τ²; the spectrum at 1.5 Hz drops 0.78/0.42/0.16 for τ = 0.4/1/3 s, so the
  rise time is *the* HF amplitude knob.
* Rise time: `--rise-from-model --rise-scale s` (coarse T1+T2 times s) or the Graves–Pitarka scaling √(slip/mean) with a
  depth factor. **Match every patch's moment centroid to the coarse model** (default): the Liu centroid is 0.26 τ, the
  inversion's symmetric pulse ≈ 0.5 (T1+T2); unmatched, the fine source is 0.7 s early and the LF fit collapses (cc 0.61).
* Calibrate s with forward runs (Part C) on the horizontal FAS in the first two bands above the inversion band
  (Hualien: s = 0.5 → 0.5–1 Hz 0.86, 1–2 Hz 0.67, inversion band unchanged). Calibrate on horizontals only (D1).

### B4. Low-frequency consistency check (`broadband/check_lf_consistency.py`)
Sum the sub-sources of each patch into effective strike-slip/dip-slip patch slip-rate functions, convolve with the coarse
kernels, compare with the coarse model's own synthetic in the inversion band. Accept when cc ≥ 0.93–0.95 and the RMS ratio
is ≈ 1 (Hualien: 0.95 / 1.10). Run it for every generated rupture; it costs seconds and catches centroid, rake and timing
mistakes before a simulation is spent.

### B5. Distributing the HF in space and time (optional rules, all renormalised to the same total HF weight Σ M0/τ²)
* Default: HF ∝ slip (rise ∝ √slip). It radiates HF from every slipping patch, including the smeared fault ends of the LF
  inversion, which lengthens the synthetic HF duration.
* `--rise-stressdrop`: HF ∝ local static stress drop (Andrews 1980 stiffness in k-space on the smooth slip; **extend the slip
  with its edge value one patch and cosine-taper two more before the FFT**, otherwise the plane truncation becomes the
  largest stress drop; Gaussian smoothing of one patch; floor 5 % of the moment-weighted mean). Physically preferable
  (Brune/Madariaga), moved 24 % instead of 45 % of the HF weight to late-rupturing patches; small duration gain, HF moves to
  the asperity's deep/far part — better 0.5–1 Hz amplitude, worse coda here.
* `--hf-time-weights <npz>`: HF weight ∝ q(t_rup), the apparent HF source time function derived from the data by
  back-projection (D2). Spatial distribution stays with the LF rupture-time field. Best durations and coda in Hualien
  (1–2 Hz duration ratio 1.70 → 1.59 at 2 Hz; 2–4 Hz 1.50 → 1.29 at 4 Hz). Use it when a dense local network exists.
* Rejected: confining HF to high-slip patches (`--hf-slip-min`): removes HF amplitude, does not change durations.

### B6. What to expect from the generator alone
The HF level is set by the rise scale, the HF distribution by B5; the generator cannot shorten station durations beyond what
the model's path response allows (D1, D3). Check durations against a point-source reference before blaming the source.

---

## Part C — Forward simulations and evaluation

### C1. Hercules settings per fmax (`broadband/cases_<f>hz/<case>/inputfiles/`)
| key | rule | 1 → 2 → 4 Hz here |
|---|---|---|
| `simulation_wave_max_freq_hz` | target | 1 / 2 / 4 |
| `simulation_delta_time_sec` | halve per doubling (keep ≈ 0.8 of critical) | 0.003 / 0.0015 / 0.00075 |
| `output_stations_print_rate` | keep the station sampling = kernel/data axis | 5 / 10 / 20 (0.015 s) |
| `maximum_octant_level` | +1 per doubling | 13 / 14 / 15 |
| `simulation_node_per_wavelength` | 10 (6–8 only if nodes are short; changes accuracy) | 10 |
| `cpml_layers` | 10 (= one wavelength at fmax) | 10 |
| source dx | ≤ v_rup/(2 fmax) | 1 / 0.5 / 0.25 km |
| mesh | generate once per fmax (`parameters_meshgen.in`), import afterwards | 121 GB / 730 GB / 4.9 TB |
Keep the first comment line of `parameters.in` short and ASCII (the config reader fails otherwise). Element count grows
≈ 6× per doubling here (ocean and topography layers do not all halve); 2 Hz fits 28 nodes, 4 Hz needs ~96 GPU nodes.

### C2. Metrics (`broadband/compare_bb.py`, `pga_compare.py`, `time_resolved_fit.py`, `check_late_motion.py`)
Per band (inversion band, then octaves up to fmax), medians over the used stations, split at 60 km:
* FAS H (geometric mean of E and N) and FAS Z separately — never average them: the vertical excess (D1) would mask a
  horizontal deficit (the 3-component "0.99" of an early run was H 0.86 / Z 1.04).
* PGV H / PGV V, PGA H / PGA V (derivative of the band-passed velocity; the full-band value is limited to fmax).
* Duration ratio (5–95 % Arias of the 3-component energy) and the **time-resolved envelope ratio** (synthetic/observed
  envelope at 40/60/80/100 s, cumulative-energy t5/t95) with a point-source reference case plotted alongside.
* Hercules vs kernel prediction in the inversion band (FAS ratio ≈ 1, cc ≈ 0.9): proves the forward run and the kernels agree.
* Late-motion growth and late/peak per station against the previous-fmax run of the same source (PML health).
Workflow per case: stage sourcefiles + parameters → submit (mesh import) → rsync `outputfiles/stations` → `eval_bb2.sh <case>`
(or the individual scripts) → one line in the README table.

---

## Part D — Separating source from path and site

### D1. Aftershock point-source protocol (`aftershocks/`)
Run 3–5 aftershocks (M5.5–6.5, well located, with catalogue mechanisms) as point sources in the same model: first from the
stored reciprocity strains if a receiver point is within ~2 km of the hypocentre (seconds), then as Hercules runs at the
exact hypocentres (one mesh import each). Compare with the same metrics. What it gives:
* **Z/H ratio** per band of the model vs the data: identical for aftershocks and mainshock → velocity-model/site property
  (Hualien: Z/H 1.7–2.0 at 1–2 Hz in all events), so calibrate the source on horizontals and apply a network-wide Z/H site
  term if vertical fits are needed (`site_terms.py`; station-wise terms did not transfer).
* **Duration** ratio of a point source: if < 1 while the mainshock's is > 1, the mainshock excess is source-generated at that
  depth; if ≈ 1 at the mainshock depth, it is path. Hualien: shallow (9–10 km) aftershocks 0.8–0.9, but single-patch point
  sources at the mainshock depth (20–45 km) through the kernels already last longer than the observed mainshock
  (43 s vs 39 s at 0.5–1 Hz) → the remaining excess is the model path for deep sources; a **deep aftershock** near the
  mainshock hypocentre is the decisive test (candidates: `aftershocks/deep_aftershock_candidates.csv`).
* Travel-time residuals (station corrections for D2) and LF amplitude (model not LF-deficient if ≈ 1–1.5 at Mw 6).

### D2. Apparent HF source time function from the local network (`backprojection/`)
* Travel times: S onsets (first exceedance of 20 % of the envelope peak) from the reciprocity kernels for every patch and
  station — robust; envelope peaks are not (surface waves). Station corrections only where consistent across aftershocks.
* Stack peak-normalised 1–2 Hz envelopes shifted by the travel times to a plane grid; the point response is ~25 s wide, so
  deconvolve it (non-negative least squares, time domain; frequency-domain water level wraps) to get q(t).
* Result that transfers: the plane-summed q(t) (Hualien: 95 % of the observed HF by 24 s vs 54–60 s for any LF-driven
  synthetic). Space is not resolved with a one-sided local array; do not read the maps as HF locations.
* Apply the same procedure to the synthetics: if the back-projected synthetic STF is much longer than the source that made
  it (16/59 s vs 24 s here), the model path stretches the HF, and no generator rule will fix it.

### D3. Decision order when the HF fit is off
1. Discretisation (dx rule, seed scatter) before any physics.
2. Q and Vs floor: change them only with a distance-trend argument (halving Q here damaged every band; the 2–4 Hz near/far
   split of the 4 Hz run — near stations too strong, far too weak — is the signature to act on).
3. Rise scale for the HF level (horizontals).
4. HF distribution rule (stress drop; data timing).
5. Aftershock point sources to attribute what remains to path/site; stop refining the source there.

---

## Checklist (order of operations)
1. Domain, model, CPML (10 layers), station list; mesh at the kernel fmax (2 × the top of the inversion band, A3).
2. Reciprocity runs (3 per station) + one SRFH validation run; assemble kernels; also store strains at candidate aftershock
   hypocentres.
3. Process data; exclusion list; alignment/forward check with the reference model.
4. Invert in the deterministic band with GNSS, amplitude misfit, patch smear; seed ensemble; final model.
5. Generate the fine rupture (dx rule, centroid matching, rake kept); LF consistency check ≥ 0.93.
6. Mesh at the target fmax (once); forward run; metrics split H/Z, near/far; late-motion check.
7. Calibrate the rise scale on horizontal FAS in the first bands above the inversion band.
8. Aftershock point sources: Z/H site property, duration attribution, station corrections.
9. Back-projection q(t) → `--hf-time-weights`; re-run; compare time-resolved envelopes.
10. Step up fmax (new mesh, finer dx), repeat 6–7 only for the new band.

## Pitfalls met once (so they are met once)
* Hercules source depth reference: `srfh_depth_reference = sea_level` for catalogue depths; receivers are surface-relative.
* Regenerate every case when `topography.in` changes.
* Parameter-file header lines: short, ASCII.
* Working-directory drift in automated shells: absolute paths everywhere.
* Mesh-import runs accept any rank count; mesh generation needs the CPU ranks (unified launcher).
* A "better" HF fit from a coarser grid is discretisation energy, not physics.
* Mixed-component metrics hide a horizontal deficit behind a vertical excess.
* A profile-table Q is silently ignored by Hercules for 3-D models.

## Script index
| step | script | notes |
|---|---|---|
| A1/A3 | `hercules_gf/make_reciprocity_cases.py`, `select_stations.py`, `model_build/build_model.py`, `runtime/submit_gf_batch.sh`, `assemble_gf.py` | kernel library |
| A4 | `inversion/process_tsmip.py`, `forward_check.py` | data, alignment |
| A5 | `sa_inversion_heatbath_GPU_MPI_v2.py` (repository root) with `inputs/run_config_d_smear7.json`, `gnss/`, `smoke_test.py`, `plot_model.py` | inversion |
| B | `inversion/broadband/gen_rupture.py`, `check_lf_consistency.py`, `plot_generator.py`, `plot_stressdrop_rule.py` | fine source |
| C | `cases_<f>hz/`, `submit_bb2.sh`/`submit_bb4*.sh` (Horizon), `eval_bb2.sh`, `compare_bb.py`, `pga_compare.py`, `time_resolved_fit.py`, `check_late_motion.py`, `spectral_ratio.py`, `summarize_bb2.py` | runs and metrics |
| D1 | `inversion/aftershocks/mseed_to_tspair.py`, `make_point_source.py`, `recip_point_source.py`, `compare_aftershock.py`, `eval_as2.sh`, `site_terms.py`, `summarize_as2.py` | path/site reference |
| D2 | `inversion/backprojection/kernel_traveltimes.py`, `backproject.py`, `deconv_maps.py` | apparent HF STF |
| D3 | `inversion/broadband/kernel_point_durations.py`, `kernel_group_envelopes.py`, `farfield_duration.py` | attribution |

Hualien 2024 end state (for reference): inversion `runs_v2/run16_smear/d_smear7` (0.05–0.25 Hz, 74 stations, GNSS w150,
amplitude misfit, 7 km smear); 2 Hz source `broadband/rupture_r16d_bp_dx05`, 4 Hz source `broadband/rupture_r16d_bp_dx025_s2`
(rise × 0.5 of the inverted T1+T2, data-timed HF); FAS H 0.84/0.94/0.88/0.72/0.68 and duration 1.02/1.17/1.50/1.56/1.29 in
0.05–0.25/0.25–0.5/0.5–1/1–2/2–4 Hz; vertical excess (Z/H ≈ 1.7–2) and the deep-source path duration remain model-side.
