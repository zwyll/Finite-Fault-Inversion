# Finite-Fault-Inversion

Simulated annealing for kinematic finite-fault inversion on a GPU, with Green's functions of any origin (the examples
use three-dimensional reciprocity kernels at the sampling of the wave-propagation solver).

The repository has two parts:

| path | contents |
|---|---|
| `sa_inversion_heatbath_GPU_MPI_v2.py` | the engine. One file, the same for every earthquake: nothing in it is specific to an event |
| `Examples/` | a synthetic test case that runs from the repository alone (`Examples/Synthetic`), and everything that is specific to an event: the scripts, run configurations and small inputs of the 2019 Ridgecrest (Mw 6.4 and Mw 7.1, three fault planes) and 2024 Hualien (Mw 7.4, one plane) inversions, the workflow document, and the inputs of the first test case |

## Installation

The engine is one Python file and needs no installation of its own. It needs Python 3 with NumPy and SciPy, and
CuPy for the GPU path:

```bash
git clone https://github.com/zwyll/Finite-Fault-Inversion.git
cd Finite-Fault-Inversion
python -m venv venv
source venv/bin/activate
pip install numpy scipy
pip install cupy-cuda12x    # the CuPy package of your CUDA version, see https://docs.cupy.dev/en/stable/install.html
pip install mpi4py          # optional: replica exchange with MPI
```

Without CuPy, or with `"USE_GPU_FORWARD": false`, the engine runs on the CPU. That is enough for the test case
below; the inversions of the paper need a GPU to finish in seconds to minutes.

## Quick test

`Examples/Synthetic` holds a small inversion with a known answer. It needs no external data and takes about
15 s on a GPU and 30 s on a CPU:

```bash
cd Examples/Synthetic
python make_synthetic_case.py          # writes the run directory run/ (kernels, records, settings)
cd run
python ../../../sa_inversion_heatbath_GPU_MPI_v2.py
python ../check_result.py              # compares the result with the true rupture; ends with SYNTHETIC TEST: PASS
```

`Examples/Synthetic/README.md` describes the case, the expected output and what the check measures.

## Running an inversion

The engine is started in a run directory and reads everything from it:

```bash
cd <run directory>
python /path/to/sa_inversion_heatbath_GPU_MPI_v2.py                 # one chain
mpirun -np 8 python /path/to/sa_inversion_heatbath_GPU_MPI_v2.py    # eight temperatures with replica exchange
```

| file in the run directory | what it is |
|---|---|
| `run_config.json` | settings of the run, `{"NAME": value}`. Any upper-case setting of the engine can be given; names that start with `_` are comments. Optional |
| `kernel_manifest.json` | description of the Green's-function library: `n_subfaults`, `n_stations`, `n_components`, `n_points`, `dt_s`, the patch grid (`subfault_grid`), the patch size, the station order and the patches without kernels. The engine takes the data layout from it. Without this file the layout is given in `run_config.json` (`N_SUBFAULTS`, `N_STATIONS`, `N_COMPONENTS`, `DT`, `N_POINTS`, `GRID_NX`, `GRID_NY`) |
| `green_functions_matrix_1hz.npy` | kernels, shape `(n_traces * N_POINTS, 2 * N_SUBFAULTS)`: a strike-slip and a dip-slip column per patch |
| `obs_velocity_raw.txt` | observed velocity, shape `(n_traces * N_POINTS,)`, in the row order of the kernels |
| `subfault_distances.txt` | distance in metres from the hypocentre to every patch, after two header lines |
| `fault_model.txt` | patch table after 14 header lines: `index lon lat depth ix iy slip rake t_rup t_rise t_fall`, and for a fault with several planes `plane_id strike dip` |
| `excluded_stations.txt` | optional: stations that are dropped at load time |
| `mu_area.npy` | optional: rigidity times area per patch, for the moment term |
| `neighbours.json` | optional: smoothing graph of a fault with several planes (see `Examples/Ridgecrest2019`) |
| `static_gnss_offsets.txt`, `static_gnss_green_functions.npy` | optional: static GNSS offsets and their Green's functions (`USE_STATIC_GNSS`) |

The file names are settings as well (`GREEN_FUNCTIONS_FILE`, `OBSERVED_VELOCITY_FILE`, …). The result is written to
`<CHECKPOINT_BASENAME>.txt`, with checkpoints during the run.

## Settings

All settings are the upper-case names at the top of the engine, each with a comment. The groups are:

| group | settings |
|---|---|
| search | `MAX_OUTER`, `INNER_PER_TEMP`, `ACCEPTANCE_MODE`, `RNG_SEED`, `MOVE_ALL_PARAMS`, `MOVE_STEP_MODE`, `FROZEN_PARAMS`, `INITIAL_MODEL` |
| bounds | `SLIP_BOUNDS`, `RAKE_BOUNDS`, `T1_BOUNDS`, `T2_BOUNDS`, `V_RUP_MIN`, `V_RUP_MAX`, `RISE_TIME_MODE` |
| data and misfit | `HIGHPASS_CUTOFF_HZ`, `LOWPASS_CUTOFF_HZ`, `FILTER_ORDER`, `AMP_MISFIT_WEIGHT`, `AMP_MISFIT_BANDS_HZ`, `PATCH_SMEAR_KM`, `USE_STATIC_GNSS`, `STATIC_GNSS_WEIGHT` |
| regularization | `LAMBDA_SLIP`, `LAMBDA_RUP`, `LAMBDA_MOMENT`, `MOMENT_TARGET`, `SMOOTH_BASELINE_MODE`, `SLIP_SMOOTH_REF`, `RUP_SMOOTH_REF` |
| several fault planes | `NEIGHBOURS_FILE`, `RAKE_PER_PATCH`, `RAKE_HALF_WIDTH_DEG`, `RAKE_BOUNDS_BY_PLANE`, `PLANES_FIXED_ZERO` |
| speed | `FAST_GPU_MOVE`, `FAST_GPU_DTYPE`, `FAST_GPU_LAZY`, `FAST_GPU_BATCH`, `FAST_GPU_BATCH_CPU`, `FAST_CPU_NATIVE`, `PREFILTER_THREADS` |

A name in `run_config.json` that the engine does not know stops the run. The moment term needs `MOMENT_TARGET`; it is
off when no target is given.

The speed settings do not change the result: batches of proposals (`FAST_GPU_BATCH`) and the compiled host path
(`FAST_CPU_NATIVE`) reproduce the sequential chain exactly, so the final model is identical byte for byte for every
batch size and on every machine tested. `FAST_CPU_NATIVE` builds a small C library at start (it tries `$CC`, then
`gcc`, then `cc`) and falls back to Python, with the reason printed, when that fails.

## Requirements

Python 3 with NumPy, SciPy and CuPy; an NVIDIA GPU with CUDA. Optional: a C compiler (`FAST_CPU_NATIVE`) and mpi4py
(replica exchange). Tested with Python 3.12, NumPy 2.5, SciPy 1.18, CuPy 14.2 and gcc 14.3. The engine also runs on
the CPU, without CuPy (`FAST_CPU_MOVE`); see Installation.

Memory: the kernel matrix is held in host memory, and a copy of it on the device on the GPU path. The matrix has
4.5 to 7 GB for the examples of the paper and 17 MB for the synthetic test case.

## Examples

`Examples/README.md` lists the cases. `Examples/Synthetic` is the test case of the section Quick test. Each of the
other examples gives the run configuration of its reference inversion and of the
timed run, the small input files that define the fault, and the scripts that prepare the kernels and the data.

## License

MIT, see `LICENSE`.
