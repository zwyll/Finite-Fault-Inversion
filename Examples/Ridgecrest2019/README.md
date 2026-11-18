# 2019 Ridgecrest, California, Mw 6.4 and Mw 7.1

Three fault planes with 204 patches of 2.5 km, after the Community Fault Model: a north-west plane (`ellf_nw`, 9 x 6)
and a south-east plane (`ellf_se`, 15 x 6) of the mainshock fault, which join end to end at the mainshock hypocentre,
and a cross plane along the fault of the foreshock (`sllf`, 10 x 6). One kernel library with 58 stations serves both
events; 46 stations are inverted, with 105 (Mw 7.1) and 106 (Mw 6.4) GNSS sites. The Mw 7.1 inversion uses all three
planes, the Mw 6.4 inversion holds the north-west plane at zero slip.

## Inversion with the engine

The engine at the root of the repository runs both events without any change. `inputs/` has what defines them:

| file | what it is |
|---|---|
| `inputs/kernel_manifest.json` | the kernel library: 204 patches, 58 stations, 3 components, 8,000 samples at 0.015 s, the three planes with their patch offsets; the engine takes the data layout from it |
| `inputs/fault_model.txt` | the patch table with plane id, strike and dip per patch (columns 12 to 14) and the rake prior of each plane (column 8) |
| `inputs/neighbours.json` | the smoothing graph (below) |
| `inputs/planes_ridgecrest.json` | the definition of the three planes and the two hypocentres, input of the kernel scripts |
| `inputs/excluded_stations.txt` | the 12 stations that are not inverted |
| `inputs/run_config_m71_run02.json`, `run_config_m64_run04.json` | settings of the two reference inversions |
| `inputs/run_config_m71_benchmark.json`, `run_config_m64_benchmark.json` | settings of the timed runs: the same problems with the fast move path, WISP-style moves, batches of 6 proposals and the compiled host path |

```bash
mkdir run && cd run
cp ../Examples/Ridgecrest2019/inputs/{kernel_manifest.json,fault_model.txt,neighbours.json,excluded_stations.txt} .
cp ../Examples/Ridgecrest2019/inputs/run_config_m71_run02.json run_config.json
# add: green_functions_matrix_1hz.npy, mu_area.npy, subfault_distances_m71.txt, subfault_distances_m64.txt
#      (inversion/assemble_multiplane.py), obs_velocity_raw.txt (inversion/process_records.py),
#      static_gnss_offsets.txt, static_gnss_green_functions.npy (inversion/gnss/prepare_gnss_rc.py)
python ../sa_inversion_heatbath_GPU_MPI_v2.py
```

Checked: with these inputs and the benchmark settings the engine gives the models of the timed runs of the paper,
identical byte for byte, with batches of 1 and of 6 proposals (md5 `b813e220a806e15ea2c4f16ab1e3676a` for the Mw 7.1,
`8f3c4680211ff3587961d09bbbfb4522` for the Mw 6.4). With the reference settings on the standard path it follows
the logs of both reference runs exactly over the first three temperature steps (starting temperature, objective and
its terms, acceptance counts; 12,000 proposals each).

## What a fault with several planes needs

The settings are in the run configurations; the engine has no code that is specific to this fault.

- **One patch list.** `inversion/assemble_multiplane.py` joins the kernel libraries of the planes
  (`hercules_gf/assemble_gf.py --plane <name>`) into one library. `fault_model.txt` then carries the plane id, strike and
  dip of every patch, and `kernel_manifest.json` has no single patch grid.
- **Rupture distances.** `subfault_distances_<event>.txt` holds the straight-line distance from the hypocentre of the
  event to every patch, also on planes that do not contain the hypocentre (`SUBFAULT_DISTANCES_FILE` selects the event).
- **Rake bounds per plane.** `RAKE_PER_PATCH` bounds the rake of a patch to the rake prior of its plane
  ± `RAKE_HALF_WIDTH_DEG`; `RAKE_BOUNDS_BY_PLANE` overrides single planes. Here: right-lateral ± 45° on the mainshock
  fault, left-lateral ± 45° on the cross plane.
- **Planes held at zero slip.** `PLANES_FIXED_ZERO` lists plane ids whose patches keep zero slip (plane 0 for the Mw 6.4).
- **Smoothing on a graph.** `neighbours.json` lists the neighbour pairs, the number of missing neighbours of every
  patch and the triplets of three consecutive patches. The slip term is the mean squared slip difference over the
  pairs, plus one squared slip per missing neighbour (a side at the edge of a plane is compared with zero slip). The
  rupture-velocity term is the mean of the squared pair differences and of the squared second differences over the
  triplets, with no edge condition. Planes named with `--junctions a:b` in `assemble_multiplane.py` are linked row by
  row at their nearest ends: the pairs enter the graph, the triplets continue across the junction, and those sides
  carry no zero-slip condition. A plane that is not named in a junction keeps the zero-slip condition on all sides.
  Here the graph has 362 pairs (356 inside the planes, 6 across the junction of `ellf_nw` and `ellf_se`), 92 missing
  neighbours and 316 triplets. Without `neighbours.json` the engine smooths on the rectangular grid of a single plane.

## Directories

| directory | contents |
|---|---|
| `hercules_gf/` | kernel library with the solver Hercules GPU: domain design (`design_domain.py`), station selection, reciprocity cases for a rotated domain with planes read from a JSON file (`make_reciprocity_cases.py`), kernel assembly per plane with validation (`assemble_gf.py`), a check plot of the planes |
| `inversion/` | records of the networks CI, NP and CE to velocity (`process_records.py`), joining the planes (`assemble_multiplane.py`), smoke test, forward check, onset check, model plot |
| `inversion/gnss/` | coseismic offsets from the 5-minute solutions of the Nevada Geodetic Laboratory, static Green's functions of a rectangular dislocation, their check against the static limit of the kernels |
| `inputs/` | the files listed above |

Paths inside the scripts are those of the workspace in which the study was done and need adapting. Not in this
directory: the download of the records, the velocity-model build, the Slurm scripts of the kernel simulations and the
forward simulations at higher frequency.
