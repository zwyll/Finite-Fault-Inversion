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
