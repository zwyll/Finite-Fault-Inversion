# 2024 Hualien, Taiwan, Mw 7.4

One fault plane, 15 x 15 patches of 7 km (the plane of the USGS finite-fault solution us7000m9g4), 84 kernel stations
of the Taiwan Strong Motion Instrumentation Program, of which 74 are inverted, and 92 GNSS sites. This directory holds
the code of that study, copied from the workspace in which it was done: the kernel library, the data processing and the
inversion inputs, and the later steps from the low-frequency model to broadband sources (`../WORKFLOW.md` describes the
procedure). Data, kernel libraries, meshes and solver outputs are not here.

## Inversion with the engine

The engine at the root of the repository runs this case without any change. `inputs/` has what defines it:

| file | what it is |
|---|---|
| `inputs/kernel_manifest.json` | the kernel library: 225 patches on a 15 x 15 grid of 7 km, 84 stations, 3 components, 8,000 samples at 0.015 s; the engine takes the data layout from it |
| `inputs/fault_model.txt` | the patch table |
| `inputs/excluded_stations.txt` | the 10 stations that are not inverted |
| `inputs/run_config_d_smear7.json` | settings of the reference inversion (0.05-0.25 Hz, zero start, amplitude term, rise time tied to slip, rupture filter within a patch, static GNSS) |
| `inputs/run_config_benchmark.json` | settings of the timed run: the same problem with the fast move path, WISP-style moves, batches of 6 proposals and the compiled host path |
| `inputs/d_smear7_model.txt` | the resulting model |

```bash
mkdir run && cd run
cp ../Examples/Hualien2024/inputs/{kernel_manifest.json,fault_model.txt,excluded_stations.txt} .
cp ../Examples/Hualien2024/inputs/run_config_d_smear7.json run_config.json
# add: green_functions_matrix_1hz.npy, mu_area.npy, subfault_distances.txt (hercules_gf/assemble_gf.py),
#      obs_velocity_raw.txt (inversion/process_tsmip.py),
#      static_gnss_offsets.txt, static_gnss_green_functions.npy (inversion/gnss/prepare_gnss.py)
python ../sa_inversion_heatbath_GPU_MPI_v2.py
```

Checked: with these inputs and `run_config_benchmark.json` the engine gives the model of the timed run of the paper,
identical byte for byte (md5 `ac2169575750d292d46b8dc428372650`, with batches of 1 and of 6 proposals). With
`run_config_d_smear7.json` on the standard path it follows the log of the reference run exactly over the first three
temperature steps (starting temperature, objective and its terms, acceptance counts; 12,000 proposals).

## Directories

| directory | contents |
|---|---|
| `hercules_gf/` | reciprocity Green's-function library: case generator, station selection, velocity/topography model build, Slurm batch script, per-case check, kernel assembly + SRFH validation, Izmir pipeline check |
| `inversion/` | data processing (TSMIP counts → velocity, `process_tsmip.py`), inputs for another receiver plane (`make_plane_inputs.py`), forward check, smoke test, model plots, static-GNSS term (`gnss/`), timing and ringing diagnostics |
| `broadband/` | HF rupture generator `gen_rupture.py`, LF consistency check, Hercules submit scripts (2 Hz reservation, 4 Hz debug partition, mesh-count probe), evaluation (`compare_bb.py`, `pga_compare.py`, `time_resolved_fit.py`, `check_late_motion.py`, spectral ratios, summaries), explainer figures, kernel-based attribution tools; `hercules_parameters/` = the 1/2/4 Hz `parameters.in` templates (and the 2 Hz mesh-generation variant) |
| `aftershocks/` | aftershock point-source protocol: MiniSEED → TSPAIR, point-source files, reciprocity point sources from stored strains, comparison, site terms, summaries |
| `backprojection/` | kernel S-onset travel times, envelope back-projection, NNLS deconvolution of the point response → apparent HF source time function |
| `inputs/` | the files listed above, and the settings and low-frequency checks of the two recommended broadband sources (2 Hz `rupture_r16d_bp_dx05`, 4 Hz `rupture_r16d_bp_dx025_s2`) |

Paths inside the scripts are those of the Hualien workspace (`../runs_v2/...`, `../../hercules_gf/build_v2/stations.csv`,
the TACC Horizon scratch tree) and need adapting for a new event; the generator and evaluation scripts take their inputs
as command-line arguments. Python environment: numpy, scipy, matplotlib, cupy (inversion GPU path), obspy (aftershock
MiniSEED conversion).

Example: generate the recommended 4 Hz source from the coarse model:
```bash
python broadband/gen_rupture.py --model inputs/d_smear7_model.txt --fault inputs/fault_model.txt \
  --dx 0.25 --seed 2 --rise-from-model --rise-scale 0.5 --hf-time-weights <hf_stf_observed.npz> --out rupture_bp_dx025
python broadband/check_lf_consistency.py ...   # cc >= 0.93 against the coarse model's own low-frequency synthetic
```

Cluster paths: the Slurm and staging scripts use `$SCRATCH` (TACC's per-user scratch variable) and `<user>@staff.horizon…`;
`#SBATCH --chdir=/scratch/<group>/<user>/…` lines must be edited by hand because Slurm does not expand variables there.
