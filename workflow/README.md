# workflow/ — reusable code for the LF-inversion → broadband-source workflow

Read `WORKFLOW.md` first: it is the generic procedure (Parts A–D, checklist, pitfalls, script index) written at the end of
the 2024 Hualien Mw 7.4 study. This directory holds the code that procedure refers to, copied from the (local-only)
Hualien2024 workspace at that time. Data, Green's-function libraries, meshes, Hercules outputs and figures are not here;
only scripts, Slurm templates, Hercules parameter templates and a few small example inputs.

| directory | contents |
|---|---|
| `hercules_gf/` | reciprocity Green's-function library: case generator, station selection, velocity/topography model build, Slurm batch script, per-case check, kernel assembly + SRFH validation, Izmir pipeline check |
| `inversion/` | data processing (TSMIP counts → velocity), derivation script that turns the upstream `sa_inversion_heatbath_GPU_MPI_v2.py` into the event-specific inversion (`make_hualien_inversion.py`: edit the replacement table for a new event), forward check, smoke test, model plots, static-GNSS term (`gnss/`), timing/ringing diagnostics |
| `broadband/` | HF rupture generator `gen_rupture.py`, LF consistency check, Hercules submit scripts (2 Hz reservation, 4 Hz debug partition, mesh-count probe), evaluation (`compare_bb.py`, `pga_compare.py`, `time_resolved_fit.py`, `check_late_motion.py`, spectral ratios, summaries), explainer figures, kernel-based attribution tools; `hercules_parameters/` = the 1/2/4 Hz `parameters.in` templates (and the 2 Hz mesh-generation variant) |
| `aftershocks/` | aftershock point-source protocol: MiniSEED → TSPAIR, point-source files, reciprocity point sources from stored strains, comparison, site terms, summaries |
| `backprojection/` | kernel S-onset travel times, envelope back-projection, NNLS deconvolution of the point response → apparent HF source time function |
| `example_inputs/` | the final Hualien coarse model (`d_smear7_model.txt`, `fault_model.txt`, its `run_config`) and the settings/LF-check json of the two recommended HF sources (2 Hz `rupture_r16d_bp_dx05`, 4 Hz `rupture_r16d_bp_dx025_s2`) |

Paths inside the scripts are those of the Hualien workspace (`../runs_v2/...`, `../../hercules_gf/build_v2/stations.csv`,
the TACC Horizon scratch tree) and need adapting for a new event; the generator and evaluation scripts take their inputs
as command-line arguments. Python environment: numpy, scipy, matplotlib, cupy (inversion GPU path), obspy (aftershock
MiniSEED conversion).

Example — generate the recommended 4 Hz Hualien source from the coarse model:
```bash
python broadband/gen_rupture.py --model example_inputs/d_smear7_model.txt --fault example_inputs/fault_model.txt \
  --dx 0.25 --seed 2 --rise-from-model --rise-scale 0.5 --hf-time-weights <hf_stf_observed.npz> --out rupture_bp_dx025
python broadband/check_lf_consistency.py ...   # cc >= 0.93 against the coarse model's own LF synthetic
```

Cluster paths: the Slurm and staging scripts use `$SCRATCH` (TACC's per-user scratch variable) and `<user>@staff.horizon…`;
`#SBATCH --chdir=/scratch/<group>/<user>/…` lines must be edited by hand because Slurm does not expand variables there.

## Faults with several planes (2019 Ridgecrest)

The engine at the root of the repository smooths slip and rupture velocity on one rectangular grid. The inversions of
the 2019 Ridgecrest Mw 6.4 and Mw 7.1 earthquakes use three planes (two planes of the mainshock fault that join end to
end, and a cross plane), and the code for that is in two scripts of `inversion/`, copied from the (local-only)
Ridgecrest2019 workspace:

| file | what it does |
|---|---|
| `inversion/assemble_multiplane.py` | joins the per-plane kernel libraries (`hercules_gf/assemble_gf.py --plane <name>`) into one library with one patch list; writes the patch table with plane id, strike and dip per patch (`fault_model.txt`), the straight-line distance from the hypocentre of each event to every patch (`subfault_distances_<event>.txt`), and the smoothing graph `neighbours.json` |
| `inversion/make_ridgecrest_inversion.py` | derives the multi-plane engine variant: `make_hualien_inversion.py` first, then per-patch strike and dip, rake bounds per plane (rake prior of the plane ± `RAKE_HALF_WIDTH_DEG`, or `RAKE_BOUNDS_BY_PLANE`), planes held at zero slip (`PLANES_FIXED_ZERO`), and smoothing on the graph instead of the grid |
| `example_inputs/planes_ridgecrest.json` | the three planes and the two hypocentres |
| `example_inputs/neighbours_ridgecrest.json` | the graph of the 204 patches: 362 neighbour pairs (356 inside the planes, 6 across the junction of `ellf_nw` and `ellf_se`), the number of missing neighbours per patch (92 in total) and 316 triplets |
| `example_inputs/run_config_m71_run02.json`, `run_config_m64_run04.json` | settings of the two reference inversions (the Mw 6.4 holds plane 0, `ellf_nw`, at zero slip) |

Smoothing on the graph: the slip term is the mean squared slip difference over the neighbour pairs, plus one squared
slip per missing neighbour (a side at the edge of a plane is compared with zero slip); the rupture-velocity term is the
mean of the squared pair differences and of the squared second differences over the triplets, with no edge condition.
Planes named with `--junctions a:b` are linked row by row at their nearest ends: the pairs enter the graph, the triplets
continue across the junction, and those sides carry no zero-slip condition. A plane that is not named in a junction
keeps the zero-slip condition on all four sides.

Engine version: the two derivation scripts replace exact text of the engine and apply to the engine of commits
`2df23a2` to `5e12627`. With the engine of `2df23a2` the output of `make_ridgecrest_inversion.py` is identical, byte for
byte, to the engine file that ran the Ridgecrest inversions:

```bash
git show 2df23a2:sa_inversion_heatbath_GPU_MPI_v2.py > engine_2df23a2.py
python inversion/make_ridgecrest_inversion.py --src engine_2df23a2.py --dst sa_inversion_ridgecrest2019.py
```

They do not yet apply to the current engine: the commits after that (from `50ad2af` on) changed the Green's-function
prefilter loop and added a proposal site, which two replacements of `make_hualien_inversion.py` no longer match. The
compiled host path of the current engine (`FAST_CPU_NATIVE`) already reads the same graph (`_GRAPH`).

Not in this directory: the Ridgecrest versions of the kernel scripts (`make_reciprocity_cases.py` for a rotated domain
with planes read from a JSON file, `assemble_gf.py` with a hypocentre cell outside the plane) and the record processing
for the networks CI, NP and CE.
