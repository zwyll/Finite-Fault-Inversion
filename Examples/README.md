# Examples

Everything that is specific to an earthquake is here. The engine at the root of the repository is the same for all of
them; a case is defined by its run directory (see the root `README.md` for the files of a run directory).

| directory | case | fault | what is here |
|---|---|---|---|
| `Synthetic/` | synthetic test case with a known rupture | one plane, 6 x 3 patches of 6 km | a script that writes a complete run directory (kernels of a homogeneous whole space, records and static offsets of a known rupture), and a script that checks the result of the inversion against that rupture. Runs from the repository alone in under a minute |
| `Hualien2024/` | 2024 Hualien, Taiwan, Mw 7.4 | one plane, 15 x 15 patches of 7 km | the whole workflow of that study: kernel library with the solver Hercules GPU, data processing, inversion inputs, checks, and the later steps towards broadband sources |
| `Ridgecrest2019/` | 2019 Ridgecrest, California, Mw 6.4 and Mw 7.1 | three planes, 204 patches of 2.5 km | kernel set-up for a rotated domain and planes from a JSON file, record and GNSS processing, the scripts that join the planes and build the smoothing graph, inversion inputs and checks |
| `Hualien2018/` | first test case of the engine | one plane, 19 x 10 patches | observed records, distances and the settings that used to be the defaults of the engine; the kernel matrix is not in the repository |
| `WORKFLOW.md` | | | the procedure from a low-frequency inversion to broadband source models, written at the end of the Hualien study |

The synthetic case is run as its `README.md` says. To run one of the other cases, make a run directory with the kernels and the data, copy the small inputs of the example into it, copy
one of its `run_config_*.json` files to `run_config.json`, and start the engine there:

```bash
mkdir run && cd run
cp ../Examples/Ridgecrest2019/inputs/{kernel_manifest.json,fault_model.txt,neighbours.json,excluded_stations.txt} .
cp ../Examples/Ridgecrest2019/inputs/run_config_m71_run02.json run_config.json
# add: green_functions_matrix_1hz.npy, mu_area.npy, obs_velocity_raw.txt, subfault_distances_m71.txt,
#      static_gnss_offsets.txt, static_gnss_green_functions.npy  (made by the scripts of the example)
python ../sa_inversion_heatbath_GPU_MPI_v2.py
```

The kernel libraries (4.5 to 7 GB), the records and the GNSS files of the earthquakes are not in the repository. The scripts of each
example produce them; their paths are those of the workspace in which the study was done and need adapting.

The helper scripts that import the engine (`smoke_test.py`, `forward_check*.py`, `check_lf_consistency.py`) look for
it next to themselves, then in the directory named by `FFI_ENGINE_DIR`, then at the root of the repository.
